"""Process-fault and unfamiliar-context detector (v2). API-compatible with the legacy PhysicalConditionOODSuite.predict_ood.

Fixes vs v1 (see docs/ML_CHANGELOG.md):
  * NO label oracle: trains on ALL training rows (the ~3.5% injected faults are treated as contamination, never filtered
    using `is_injected_fault`/`y_*`). Robust (median/IQR) scaling + rank-based conformal p-values.
  * The VAE models only the controllable SETTINGS given the physical CONTEXT (context no longer appears in x AND c),
    uses free-bits and a monotone beta ramp; posterior collapse is monitored (active units, mean KL).
  * Two detectors with distinct meaning: process-fault score (settings abnormal GIVEN context) and context-familiarity
    score (is the garment/fabric context unlike anything seen in training) - p-values calibrated on lot-disjoint rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pyod.models.ecod import ECOD
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SETTINGS = ("machine_speed_spm", "upper_tension_cn", "bobbin_tension_cn", "stitch_density_spi", "presser_foot_pressure_n",
            "needle_hours_used", "needle_size_nm")
CTX_NUM = ("fabric_gsm", "fabric_stretch_pct", "ply_count", "thread_tex")
CTX_CAT = ("fabric_weave", "seam_type", "stitch_type", "garment_type")


class _SettingsCVAE(nn.Module):
    def __init__(self, n_x: int, n_c: int, z: int = 4, h: int = 64) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_x + n_c, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.mu, self.lv = nn.Linear(h, z), nn.Linear(h, z)
        self.dec = nn.Sequential(nn.Linear(z + n_c, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.out_mu, self.out_lv = nn.Linear(h, n_x), nn.Linear(h, n_x)

    def forward(self, x, c):
        h = self.enc(torch.cat([x, c], 1))
        mu, lv = self.mu(h), self.lv(h).clamp(-8, 3)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        d = self.dec(torch.cat([z, c], 1))
        return self.out_mu(d), self.out_lv(d).clamp(-4, 3), mu, lv

    def per_sample(self, x, c, beta: float, free_bits: float):
        xm, xlv, mu, lv = self(x, c)
        rec = 0.5 * (((x - xm) ** 2) * torch.exp(-xlv) + xlv).sum(1)
        kl_dim = 0.5 * (mu ** 2 + lv.exp() - 1 - lv)  # [B, z]
        kl = torch.clamp(kl_dim.mean(0, keepdim=True), min=free_bits).sum() if self.training else kl_dim.sum(1).mean()
        return rec, kl, kl_dim


@dataclass
class ProcessContextOOD:
    device: str = "cuda"
    latent_dim: int = 4
    free_bits: float = 0.08
    epochs: int = 60
    seed: int = 0
    fitted: bool = False
    diagnostics: dict[str, Any] = field(default_factory=dict)

    # ---- feature builders ----
    def _ctx(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        num = df[list(CTX_NUM)].astype(float).to_numpy()
        if fit:
            self.ctx_scaler = StandardScaler().fit(num)
            self.cat_levels = {c: sorted(df[c].astype(str).unique().tolist()) for c in CTX_CAT}
        parts = [self.ctx_scaler.transform(num)]
        for c in CTX_CAT:
            lv = self.cat_levels[c]
            oh = np.zeros((len(df), len(lv) + 1))  # last col = UNKNOWN level
            idx = df[c].astype(str).map(lambda v: lv.index(v) if v in lv else len(lv)).to_numpy()
            oh[np.arange(len(df)), idx] = 1.0
            parts.append(oh)
        return np.hstack(parts).astype(np.float32)

    def _x(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        x = df[list(SETTINGS)].astype(float)
        if fit:
            self.x_med = x.median()
        x = x.fillna(self.x_med).to_numpy()
        if fit:
            self.x_scaler = StandardScaler().fit(x)
        return self.x_scaler.transform(x).astype(np.float32)

    # ---- fitting ----
    def fit(self, train_df: pd.DataFrame, cal_df: pd.DataFrame, ledger=None) -> "ProcessContextOOD":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        c_tr = self._ctx(train_df, fit=True)
        x_tr = self._x(train_df, fit=True)
        # (A) cross-fitted conditional regressors  x_j ~ context  -> honest residuals
        groups = train_df["lot_id"].to_numpy()
        res = np.zeros_like(x_tr)
        for a, b in GroupKFold(3).split(c_tr, groups=groups):
            for j in range(x_tr.shape[1]):
                m = HistGradientBoostingRegressor(max_depth=4, max_iter=120, learning_rate=0.08, random_state=self.seed).fit(c_tr[a], x_tr[a, j])
                res[b, j] = x_tr[b, j] - m.predict(c_tr[b])
        self.reg = [HistGradientBoostingRegressor(max_depth=4, max_iter=120, learning_rate=0.08, random_state=self.seed).fit(c_tr, x_tr[:, j]) for j in range(x_tr.shape[1])]
        self.lw_res = LedoitWolf().fit(res)
        self.ecod = ECOD().fit(res)
        # (B) CVAE on settings | context with free bits + monotone beta ramp
        self.vae = _SettingsCVAE(x_tr.shape[1], c_tr.shape[1], self.latent_dim).to(self.device)
        opt = torch.optim.AdamW(self.vae.parameters(), lr=2e-3, weight_decay=1e-4)
        Xt, Ct = torch.tensor(x_tr), torch.tensor(c_tr)
        for ep in range(self.epochs):
            self.vae.train()
            beta = min(1.0, (ep + 1) / (0.4 * self.epochs))
            perm = torch.randperm(len(Xt))
            tl = tk = 0.0
            nb = 0
            for s in range(0, len(Xt), 256):
                i = perm[s:s + 256]
                rec, kl, _ = self.vae.per_sample(Xt[i].to(self.device), Ct[i].to(self.device), beta, self.free_bits)
                loss = rec.mean() + beta * kl
                opt.zero_grad()
                loss.backward()
                opt.step()
                tl, tk, nb = tl + float(rec.mean()), tk + float(kl), nb + 1
            if ledger is not None and (ep % 5 == 0 or ep == self.epochs - 1):
                ledger.log_epoch("Process_CVAE", ep + 1, recon_loss=tl / nb, kl_loss=tk / nb, beta=beta)
        self.vae.eval()
        with torch.no_grad():
            _, _, mu, _ = self.vae(Xt.to(self.device), Ct.to(self.device))
            mu = mu.cpu().numpy()
            _, _, kl_dim = self.vae.per_sample(Xt[:2000].to(self.device), Ct[:2000].to(self.device), 1.0, 0.0)
        self.diagnostics = {"active_units": int((mu.var(0) > 0.01).sum()), "latent_dim": self.latent_dim, "mean_kl_nats": float(kl_dim.sum(1).mean()),
                            "per_dim_kl": [round(float(v), 4) for v in kl_dim.mean(0).cpu().numpy()], "free_bits": self.free_bits, "n_train": len(train_df),
                            "trained_with_labels": False}
        # (C) context detectors
        self.lw_ctx = LedoitWolf().fit(c_tr)
        self.knn = NearestNeighbors(n_neighbors=10).fit(c_tr)
        # robust scales from training scores
        raw = self._raw(train_df, in_train=True)
        self.scales = {k: (float(np.median(v)), float(max(1e-6, np.quantile(v, 0.75) - np.quantile(v, 0.25)))) for k, v in raw.items()}
        s_cal, c_cal = self._scores(self._raw(cal_df))
        self.cal_scores, self.cal_ctx = s_cal, c_cal
        self.fitted = True
        return self

    def _raw(self, df: pd.DataFrame, in_train: bool = False) -> dict[str, np.ndarray]:
        c = self._ctx(df)
        x = self._x(df)
        pred = np.column_stack([m.predict(c) for m in self.reg])
        r = x - pred
        d = r - self.lw_res.location_
        maha = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", d, self.lw_res.precision_, d)))
        ecod = self.ecod.decision_function(r)
        with torch.no_grad():
            xt, ct = torch.tensor(x).to(self.device), torch.tensor(c).to(self.device)
            rec, _, _ = self.vae.per_sample(xt, ct, 1.0, 0.0)
        dc = c - self.lw_ctx.location_
        ctx_m = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", dc, self.lw_ctx.precision_, dc)))
        dist, _ = self.knn.kneighbors(c, n_neighbors=11 if in_train else 10)
        knn = dist[:, 1:].mean(1) if in_train else dist.mean(1)
        return {"res_maha": maha, "ecod": ecod, "vae_recon": rec.detach().cpu().numpy(), "ctx_maha": ctx_m, "ctx_knn": knn}

    def _scores(self, raw: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        z = lambda k: (raw[k] - self.scales[k][0]) / self.scales[k][1]  # noqa: E731
        proc = (z("res_maha") + z("ecod") + z("vae_recon")) / 3.0
        ctx = (z("ctx_maha") + z("ctx_knn")) / 2.0
        return proc.astype(np.float32), ctx.astype(np.float32)

    def component_scores(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        return self._raw(df)

    # ---- inference (legacy-compatible signature) ----
    def predict_ood(self, df: pd.DataFrame, x_num: Any = None, x_cat: Any = None, alpha_ood: float = 0.05) -> dict[str, np.ndarray]:
        s, cs = self._scores(self._raw(df))
        cal, calc = np.sort(self.cal_scores), np.sort(self.cal_ctx)
        n = len(cal)
        p = (1.0 + (n - np.searchsorted(cal, s, side="left"))) / (n + 1.0)
        pc = (1.0 + (n - np.searchsorted(calc, cs, side="left"))) / (n + 1.0)
        is_ood = p < alpha_ood
        unfamiliar = (pc < alpha_ood) & (~is_ood)
        return {"ood_score": s, "ood_pvalue": p.astype(np.float32), "context_pvalue": pc.astype(np.float32), "context_score": cs, "is_ood": is_ood,
                "is_unfamiliar_normal_style": unfamiliar, "is_process_fault_anomaly": is_ood}
