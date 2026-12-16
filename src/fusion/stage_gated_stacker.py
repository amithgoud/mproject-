"""Stage-gated late fusion (v2).

Primary: `OffsetLogitFusion` - transparent product-of-experts stacker.
    logit_fused[k] = z1[k] + m2 * f2_k(tel features) + m3 * f3_k(vision features)
Each f_m is a ridge-penalised logistic GLM fitted WITH z1 as a fixed offset on the records that really have modality m, using
cross-fitted (out-of-fold) stage-1 and modality scores. Missing modality => m=0 => output is EXACTLY the stage-1 logit.
Secondary: `StageGatedStackerTrainer` (neural residual gate) - fixed vs v1: availability masks are honoured at inference and the
modality-dropout mask is resampled per mini-batch; it trains only on rows that have the modality.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


@dataclass
class OffsetLogitFusion:
    l2: float = 1.0
    coef2: list[np.ndarray] = field(default_factory=list)  # per head: [1 + d2]
    coef3: list[np.ndarray] = field(default_factory=list)
    mu2: np.ndarray | None = None
    sd2: np.ndarray | None = None
    mu3: np.ndarray | None = None
    sd3: np.ndarray | None = None

    @staticmethod
    def _fit_offset_glm(X: np.ndarray, y: np.ndarray, offset: np.ndarray, l2: float, n_iter: int = 60) -> np.ndarray:
        """Ridge logistic regression with fixed offset via Newton-Raphson. X includes no intercept column; one is added."""
        A = np.column_stack([np.ones(len(X)), X])
        w = np.zeros(A.shape[1])
        pen = np.eye(A.shape[1]) * l2
        pen[0, 0] = 1e-6
        for _ in range(n_iter):
            eta = A @ w + offset
            p = _sigmoid(eta)
            g = A.T @ (p - y) + pen @ w
            H = (A * (p * (1 - p))[:, None]).T @ A + pen
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-7:
                break
        return w

    def fit(self, z1: np.ndarray, y: np.ndarray, f2: np.ndarray | None, a2: np.ndarray | None, f3: np.ndarray | None, a3: np.ndarray | None) -> "OffsetLogitFusion":
        K = z1.shape[1]
        self.coef2, self.coef3 = [], []
        if f2 is not None:
            m = a2.astype(bool)
            self.mu2, self.sd2 = f2[m].mean(0), f2[m].std(0) + 1e-6
            Z = (f2[m] - self.mu2) / self.sd2
            self.coef2 = [self._fit_offset_glm(Z, y[m, k], z1[m, k], self.l2) for k in range(K)]
        if f3 is not None:
            m = a3.astype(bool)
            self.mu3, self.sd3 = f3[m].mean(0), f3[m].std(0) + 1e-6
            Z = (f3[m] - self.mu3) / self.sd3
            self.coef3 = [self._fit_offset_glm(Z, y[m, k], z1[m, k], self.l2) for k in range(K)]
        return self

    def predict_logit(self, z1: np.ndarray, f2: np.ndarray | None = None, a2: np.ndarray | None = None, f3: np.ndarray | None = None,
                      a3: np.ndarray | None = None, use2: bool = True, use3: bool = True) -> np.ndarray:
        out = z1.copy()
        if use2 and f2 is not None and self.coef2:
            Z = (f2 - self.mu2) / self.sd2
            for k, w in enumerate(self.coef2):
                out[:, k] += a2 * (w[0] + Z @ w[1:])
        if use3 and f3 is not None and self.coef3:
            Z = (f3 - self.mu3) / self.sd3
            for k, w in enumerate(self.coef3):
                out[:, k] += a3 * (w[0] + Z @ w[1:])
        return out

    def predict_probs(self, *a, **kw) -> np.ndarray:
        return _sigmoid(self.predict_logit(*a, **kw))


class StageGatedFusionNet(nn.Module):
    """Neural residual gate over (z1, f2, f3, masks). Output == z1 exactly when both masks are 0."""

    def __init__(self, n_defect_tasks: int = 4, s2_dim: int = 5, s3_dim: int = 5) -> None:
        super().__init__()
        self.n_defect_tasks = n_defect_tasks
        in_dim = n_defect_tasks + s2_dim + s3_dim + 2
        self.delta_net = nn.Sequential(nn.Linear(in_dim, 32), nn.SiLU(), nn.Dropout(0.15), nn.Linear(32, n_defect_tasks))

    def forward(self, z1, f2, f3, m2, m3):
        x = torch.cat([z1, f2 * m2, f3 * m3, m2, m3], dim=1)
        any_extra = torch.clamp(m2 + m3, 0.0, 1.0)
        return z1 + any_extra * self.delta_net(x)


@dataclass
class StageGatedStackerTrainer:
    n_defect_tasks: int = 4
    device: str = "cuda"
    model: StageGatedFusionNet | None = None
    history: list[dict[str, float]] = field(default_factory=list)

    def fit(self, logit_s1, feat_s2, feat_s3, avail_s2, avail_s3, y_bin, epochs: int = 120, lr: float = 3e-3, batch_size: int = 256, seed: int = 42):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        keep = (avail_s2 + avail_s3) > 0  # train only where an extra modality really exists
        self.model = StageGatedFusionNet(self.n_defect_tasks, feat_s2.shape[1], feat_s3.shape[1]).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        T = lambda a: torch.tensor(np.asarray(a)[keep], dtype=torch.float32, device=self.device)  # noqa: E731
        l1, f2, f3, y = T(logit_s1), T(feat_s2), T(feat_s3), T(y_bin)
        a2, a3 = T(avail_s2).reshape(-1, 1), T(avail_s3).reshape(-1, 1)
        n = len(l1)
        for ep in range(epochs):
            self.model.train()
            perm = torch.randperm(n, device=self.device)
            tot = 0.0
            for s in range(0, n, batch_size):
                i = perm[s:s + batch_size]
                drop = torch.tensor(rng.random((len(i), 1)) < 0.25, device=self.device, dtype=torch.float32)  # per-batch resampled modality dropout
                m2, m3 = a2[i] * (1 - drop), a3[i] * (1 - drop)
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(self.model(l1[i], f2[i], f3[i], m2, m3), y[i])
                loss.backward()
                opt.step()
                tot += float(loss.item()) * len(i)
            self.history.append({"epoch": ep + 1, "fusion_bce": tot / n})
        return self

    @torch.no_grad()
    def predict_probs(self, logit_s1, feat_s2, feat_s3, avail_s2, avail_s3) -> np.ndarray:
        """Masks are REQUIRED (v1 bug: it implicitly set mask=1 for every row)."""
        assert self.model is not None
        self.model.eval()
        T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=self.device)  # noqa: E731
        out = self.model(T(logit_s1), T(feat_s2), T(feat_s3), T(avail_s2).reshape(-1, 1), T(avail_s3).reshape(-1, 1))
        return torch.sigmoid(out).cpu().numpy()
