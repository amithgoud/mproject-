"""Physical-Context Style-Conditioned Mixed-Type beta-VAE + ECOD + Latent Mahalanobis OOD Detector.

Conditioned strictly on physical fabric/seam descriptors (NEVER discrete style_id)
so unseen styles generalize cleanly under LOGO/LOFO splits while separating:
  - Unfamiliar Normal Style (unfamiliar physical fabric/seam context, normal process alignment)
  - Process Fault Anomaly (abnormal machine settings for a familiar fabric)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyod.models.ecod import ECOD
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

from src.tabular.preprocessing import CATEGORICAL_COLS, NUMERIC_COLS

PHYSICAL_COND_CATS: tuple[str, ...] = ("garment_type", "seam_type", "stitch_type", "fabric_weave")
PHYSICAL_COND_NUMS: tuple[str, ...] = ("fabric_gsm", "fabric_stretch_pct", "ply_count", "thread_tex")


class MixedConditionalBetaVAE(nn.Module):
    """Mixed Gaussian continuous + Categorical Cross-Entropy Conditional beta-VAE."""

    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        cond_dim: int,
        latent_dim: int = 16,
        enc_dims: tuple[int, ...] = (128, 64),
        dec_dims: tuple[int, ...] = (64, 128),
    ) -> None:
        super().__init__()
        self.n_num = n_num
        self.cat_cardinalities = cat_cardinalities
        self.cat_total_onehot = sum(cat_cardinalities)
        in_x_dim = n_num + self.cat_total_onehot

        enc_layers: list[nn.Module] = []
        prev = in_x_dim + cond_dim
        for h in enc_dims:
            enc_layers.extend([nn.Linear(prev, h), nn.SiLU()])
            prev = h
        self.encoder = nn.Sequential(*enc_layers)
        self.mu_z = nn.Linear(prev, latent_dim)
        self.logvar_z = nn.Linear(prev, latent_dim)

        dec_layers: list[nn.Module] = []
        prev_d = latent_dim + cond_dim
        for h in dec_dims:
            dec_layers.extend([nn.Linear(prev_d, h), nn.SiLU()])
            prev_d = h
        self.decoder = nn.Sequential(*dec_layers)
        self.num_mu_head = nn.Linear(prev_d, n_num)
        self.num_logvar_head = nn.Linear(prev_d, n_num)
        self.cat_heads = nn.ModuleList([nn.Linear(prev_d, card) for card in cat_cardinalities])

    def _onehot_cats(self, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [F.one_hot(x_cat[:, i], num_classes=c).float() for i, c in enumerate(self.cat_cardinalities)]
        return torch.cat(parts, dim=1)

    def encode(self, x_num: torch.Tensor, x_cat: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_in = torch.cat([x_num, self._onehot_cats(x_cat), c], dim=1)
        h = self.encoder(x_in)
        return self.mu_z(h), self.logvar_z(h).clamp(-8.0, 4.0)

    def decode(self, z: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        h = self.decoder(torch.cat([z, c], dim=1))
        return self.num_mu_head(h), self.num_logvar_head(h).clamp(-6.0, 3.0), [head(h) for head in self.cat_heads]

    def forward(
        self, x_num: torch.Tensor, x_cat: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x_num, x_cat, c)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std if self.training else mu
        num_mu, num_logvar, cat_logits = self.decode(z, c)
        return num_mu, num_logvar, cat_logits, mu, logvar

    def compute_loss_per_sample(
        self,
        x_num: torch.Tensor,
        x_cat: torch.Tensor,
        c: torch.Tensor,
        beta: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_mu, num_logvar, cat_logits, mu, logvar = self.forward(x_num, x_cat, c)
        # Gaussian NLL per numeric feature
        inv_var = torch.exp(-num_logvar)
        num_recon = 0.5 * ((x_num - num_mu) ** 2 * inv_var + num_logvar).sum(dim=1)
        # Categorical CE per categorical feature
        cat_recon = torch.zeros_like(num_recon)
        for i, logits_i in enumerate(cat_logits):
            cat_recon = cat_recon + F.cross_entropy(logits_i, x_cat[:, i], reduction="none")
        recon = num_recon + cat_recon
        kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)
        total = recon + beta * kl
        return total, recon, kl


@dataclass
class PhysicalConditionOODSuite:
    """Fuses MixedConditionalBetaVAE + Latent Mahalanobis + ECOD into Conformal OOD p-values."""

    cat_cardinalities: list[int]
    n_num: int
    device: str = "cuda"
    latent_dim: int = 16
    w_recon: float = 0.45
    w_mahal: float = 0.35
    w_ecod: float = 0.20
    cond_num_scaler: StandardScaler = field(default_factory=StandardScaler)
    cond_cat_maps: dict[str, dict[str, int]] = field(default_factory=dict)
    vae: MixedConditionalBetaVAE | None = None
    ecod: ECOD = field(default_factory=ECOD)
    lw_latent: LedoitWolf = field(default_factory=LedoitWolf)
    lw_context: LedoitWolf = field(default_factory=LedoitWolf)
    latent_mean: np.ndarray | None = None
    latent_prec: np.ndarray | None = None
    ctx_mean: np.ndarray | None = None
    ctx_prec: np.ndarray | None = None
    cal_scores: np.ndarray | None = None
    cal_ctx_scores: np.ndarray | None = None
    score_scales: dict[str, tuple[float, float]] = field(default_factory=dict)

    def _build_cond_vectors(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        c_num = df[list(PHYSICAL_COND_NUMS)].astype(np.float32).to_numpy()
        if fit:
            c_num = self.cond_num_scaler.fit_transform(c_num)
            self.cond_cat_maps = {}
            for col in PHYSICAL_COND_CATS:
                vals = sorted(df[col].astype(str).unique().tolist())
                self.cond_cat_maps[col] = {v: i + 1 for i, v in enumerate(vals)}
        else:
            c_num = self.cond_num_scaler.transform(c_num)

        cat_onehots = []
        for col in PHYSICAL_COND_CATS:
            m = self.cond_cat_maps[col]
            width = len(m) + 1
            oh = np.zeros((len(df), width), dtype=np.float32)
            idx = df[col].astype(str).map(lambda v: m.get(v, 0)).to_numpy()
            oh[np.arange(len(df)), idx] = 1.0
            cat_onehots.append(oh)
        return np.hstack([c_num] + cat_onehots).astype(np.float32)

    def fit(
        self,
        train_normal_df: pd.DataFrame,
        x_num_tr: np.ndarray,
        x_cat_tr: np.ndarray,
        cal_normal_df: pd.DataFrame,
        x_num_cal: np.ndarray,
        x_cat_cal: np.ndarray,
        epochs: int = 80,
        batch_size: int = 256,
        beta_max: float = 2.0,
        ledger=None,
    ) -> "PhysicalConditionOODSuite":
        c_tr = self._build_cond_vectors(train_normal_df, fit=True)
        c_cal = self._build_cond_vectors(cal_normal_df, fit=False)

        self.vae = MixedConditionalBetaVAE(
            n_num=self.n_num,
            cat_cardinalities=self.cat_cardinalities,
            cond_dim=c_tr.shape[1],
            latent_dim=self.latent_dim,
        ).to(self.device)
        opt = torch.optim.AdamW(self.vae.parameters(), lr=1e-3, weight_decay=1e-4)

        xt_num = torch.tensor(x_num_tr, dtype=torch.float32)
        xt_cat = torch.tensor(x_cat_tr, dtype=torch.long)
        ct_t = torch.tensor(c_tr, dtype=torch.float32)
        n_tr = len(xt_num)

        for ep in range(1, epochs + 1):
            self.vae.train()
            # Cyclical beta annealing over 4 cycles
            cycle_pos = ((ep - 1) % max(1, epochs // 4)) / max(1, (epochs // 4))
            beta = float(min(beta_max, beta_max * 2.0 * cycle_pos))
            perm = torch.randperm(n_tr)
            tot_l, rec_l, kl_l, steps = 0.0, 0.0, 0.0, 0
            for start in range(0, n_tr, batch_size):
                idx = perm[start : start + batch_size]
                bx_n = xt_num[idx].to(self.device)
                bx_c = xt_cat[idx].to(self.device)
                bc = ct_t[idx].to(self.device)
                opt.zero_grad()
                tot, rec, kl = self.vae.compute_loss_per_sample(bx_n, bx_c, bc, beta=beta)
                loss = tot.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.vae.parameters(), 5.0)
                opt.step()
                tot_l += float(loss.item())
                rec_l += float(rec.mean().item())
                kl_l += float(kl.mean().item())
                steps += 1
            if ledger is not None and (ep % 5 == 0 or ep == epochs):
                ledger.log_epoch(
                    "Mixed_CVAE", ep, total_loss=tot_l / steps, recon_loss=rec_l / steps, kl_loss=kl_l / steps
                )

        # Fit ECOD + LedoitWolf Mahalanobis on normal train latents & physical context
        self.ecod.fit(x_num_tr)
        z_tr, _ = self._extract_latents_and_recon(x_num_tr, x_cat_tr, c_tr)
        self.lw_latent.fit(z_tr)
        self.latent_mean = self.lw_latent.location_
        self.latent_prec = self.lw_latent.precision_

        self.lw_context.fit(c_tr)
        self.ctx_mean = self.lw_context.location_
        self.ctx_prec = self.lw_context.precision_

        # Fit robust standardization scales on train and calibrate conformal p-values on cal_normal
        raw_tr = self._raw_components(x_num_tr, x_cat_tr, c_tr)
        for key, arr in raw_tr.items():
            med = float(np.median(arr))
            iqr = float(max(1e-4, np.quantile(arr, 0.75) - np.quantile(arr, 0.25)))
            self.score_scales[key] = (med, iqr)

        self.cal_scores, self.cal_ctx_scores = self.compute_scores(cal_normal_df, x_num_cal, x_cat_cal)
        return self

    @torch.no_grad()
    def _extract_latents_and_recon(
        self, x_num: np.ndarray, x_cat: np.ndarray, c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.vae is not None
        self.vae.eval()
        zs, recons = [], []
        for start in range(0, len(x_num), 512):
            bx_n = torch.tensor(x_num[start : start + 512], dtype=torch.float32, device=self.device)
            bx_c = torch.tensor(x_cat[start : start + 512], dtype=torch.long, device=self.device)
            bc = torch.tensor(c[start : start + 512], dtype=torch.float32, device=self.device)
            _, rec, _ = self.vae.compute_loss_per_sample(bx_n, bx_c, bc, beta=1.0)
            mu, _ = self.vae.encode(bx_n, bx_c, bc)
            zs.append(mu.cpu().numpy())
            recons.append(rec.cpu().numpy())
        return np.vstack(zs), np.concatenate(recons)

    def _raw_components(self, x_num: np.ndarray, x_cat: np.ndarray, c: np.ndarray) -> dict[str, np.ndarray]:
        z, recon = self._extract_latents_and_recon(x_num, x_cat, c)
        dz = z - self.latent_mean[None, :]
        mahal = np.sqrt(np.maximum(0.0, np.sum((dz @ self.latent_prec) * dz, axis=1)))
        ecod_s = self.ecod.decision_function(x_num)
        dc = c - self.ctx_mean[None, :]
        ctx_mahal = np.sqrt(np.maximum(0.0, np.sum((dc @ self.ctx_prec) * dc, axis=1)))
        return {"recon": recon, "mahal": mahal, "ecod": ecod_s, "ctx_mahal": ctx_mahal}

    def compute_scores(
        self, df: pd.DataFrame, x_num: np.ndarray, x_cat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        c = self._build_cond_vectors(df, fit=False)
        raw = self._raw_components(x_num, x_cat, c)
        z_recon = (raw["recon"] - self.score_scales["recon"][0]) / self.score_scales["recon"][1]
        z_mahal = (raw["mahal"] - self.score_scales["mahal"][0]) / self.score_scales["mahal"][1]
        z_ecod = (raw["ecod"] - self.score_scales["ecod"][0]) / self.score_scales["ecod"][1]
        fused = self.w_recon * z_recon + self.w_mahal * z_mahal + self.w_ecod * z_ecod
        return fused.astype(np.float32), raw["ctx_mahal"].astype(np.float32)

    def predict_ood(
        self, df: pd.DataFrame, x_num: np.ndarray, x_cat: np.ndarray, alpha_ood: float = 0.05
    ) -> dict[str, np.ndarray]:
        """Compute conformal OOD p-values and classify Unfamiliar Normal Style vs Process Fault."""
        assert self.cal_scores is not None and self.cal_ctx_scores is not None
        scores, ctx_scores = self.compute_scores(df, x_num, x_cat)
        # Empirical conformal p-value
        n_cal = len(self.cal_scores)
        p_vals = np.array(
            [(1.0 + np.sum(self.cal_scores >= s)) / (n_cal + 1.0) for s in scores], dtype=np.float32
        )
        p_ctx = np.array(
            [(1.0 + np.sum(self.cal_ctx_scores >= cs)) / (n_cal + 1.0) for cs in ctx_scores], dtype=np.float32
        )
        is_ood = p_vals < alpha_ood
        is_unfamiliar_style = (p_ctx < alpha_ood) & (~is_ood)
        is_process_fault = is_ood
        return {
            "ood_score": scores,
            "ood_pvalue": p_vals,
            "context_pvalue": p_ctx,
            "is_ood": is_ood,
            "is_unfamiliar_normal_style": is_unfamiliar_style,
            "is_process_fault_anomaly": is_process_fault,
        }
