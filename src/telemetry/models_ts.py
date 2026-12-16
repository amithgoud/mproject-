"""In-stitch telemetry anomaly models: Causal Multi-Scale Dilated TCN, Light PatchTST, and Paper 8 1D-CNN."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _CausalDilatedBlock(nn.Module):
    """Strictly causal 1D dilated residual block (left-padded only; zero future stitch leakage)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.15) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        h = F.pad(x, (self.pad, 0))
        h = self.drop(F.gelu(self.conv1(h)))
        h = F.pad(h, (self.pad, 0))
        h = self.drop(F.gelu(self.conv2(h)))
        return h + self.proj(x)


class CausalMultiScaleDilatedTCN(nn.Module):
    """Primary short-seam (L~86) detector fusing 4 channels causally for next-stitch & seam anomaly."""

    def __init__(
        self,
        in_channels: int = 4,
        channels: tuple[int, ...] = (32, 64, 64, 64),
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        prev = in_channels
        for ch, dil in zip(channels, dilations):
            blocks.append(_CausalDilatedBlock(prev, ch, kernel_size=kernel_size, dilation=dil, dropout=dropout))
            prev = ch
        self.net = nn.Sequential(*blocks)
        self.next_head = nn.Conv1d(prev, in_channels, 1)  # predicts x_{t+1} from h_{0:t}
        self.anom_head = nn.Linear(prev, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, L, C]
        xc = x.transpose(1, 2)  # [B, C, L]
        h = self.net(xc)        # [B, D, L]
        pred_next = self.next_head(h[:, :, :-1]).transpose(1, 2)  # [B, L-1, C]
        pooled = h.mean(dim=-1)  # [B, D]
        seam_logit = self.anom_head(pooled).squeeze(-1)  # [B]
        return pred_next, seam_logit, pooled


class LightPatchTST(nn.Module):
    """Lightweight PatchTST for longer continuous telemetry streams (L >= 64..256+)."""

    def __init__(
        self,
        in_channels: int = 4,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.patch_proj = nn.Linear(patch_len * in_channels, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.recon_head = nn.Linear(d_model, patch_len * in_channels)
        self.seam_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [B, L, C] -> unfold along L
        bsz, seq_len, n_ch = x.shape
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)  # [B, N_p, C, patch_len]
        patches_flat = patches.contiguous().view(bsz, patches.shape[1], n_ch * self.patch_len)
        tok = self.patch_proj(patches_flat)
        h = self.encoder(tok)
        recon = self.recon_head(h)
        pooled = h.mean(dim=1)
        logit = self.seam_head(pooled).squeeze(-1)
        return recon, logit, pooled, patches_flat


class Paper8CNN1DBaseline(nn.Module):
    """Exact Paper 8 (Vranjes & Niggemann 2022) univariate 1D-CNN sliding-window predictor."""

    def __init__(self, window_size: int = 50, out_channels: int = 5, kernel_size: int = 3) -> None:
        super().__init__()
        self.window_size = window_size
        flat_dim = out_channels * (window_size - kernel_size + 1)
        self.conv = nn.Conv1d(1, out_channels, kernel_size=kernel_size, stride=1, padding=0)
        self.fc = nn.Sequential(
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(flat_dim, 40),
            nn.ReLU(),
            nn.Linear(40, 20),
            nn.ReLU(),
            nn.Linear(20, 1),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: [B, 1, w] -> scalar next-stitch prediction
        return self.fc(self.conv(u)).squeeze(-1)


def calibrate_threshold_for_prevalence(
    scores_val: np.ndarray,
    y_val: np.ndarray,
    target_prevalence: float = 0.06,
    beta: float = 1.5,
) -> tuple[float, dict[str, float]]:
    """Select anomaly threshold strictly on D_val calibrated to realistic factory prevalence (never X_test)."""
    qs = np.linspace(0.05, 0.99, 95)
    cands = np.quantile(scores_val, qs)
    best_tau = float(cands[0])
    best_f = -1.0
    best_stats: dict[str, float] = {}
    pos_mask = y_val == 1
    neg_mask = y_val == 0

    for tau in cands:
        pred = scores_val >= tau
        tpr = float(pred[pos_mask].mean()) if pos_mask.any() else 0.0
        fpr = float(pred[neg_mask].mean()) if neg_mask.any() else 0.0
        # Prevalence-adjusted precision at factory prevalence pi
        denom = tpr * target_prevalence + fpr * (1.0 - target_prevalence)
        prec_adj = (tpr * target_prevalence / denom) if denom > 1e-8 else 0.0
        f_beta = ((1 + beta**2) * prec_adj * tpr / (beta**2 * prec_adj + tpr)) if (prec_adj + tpr) > 1e-8 else 0.0
        if f_beta > best_f:
            best_f = f_beta
            best_tau = float(tau)
            best_stats = {
                "val_tau": best_tau,
                "val_tpr": round(tpr, 4),
                "val_fpr": round(fpr, 4),
                "val_prec_at_6pct": round(prec_adj, 4),
                "val_f_beta": round(f_beta, 4),
            }
    return best_tau, best_stats
