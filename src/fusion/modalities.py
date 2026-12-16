"""Cross-fitted modality models for fusion: telemetry multi-head TCN and image classifier. Outputs are OUT-OF-FOLD (lot-grouped)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

from src.telemetry.models_ts import CausalMultiScaleDilatedTCN
from src.telemetry.preprocessing import CausalTelemetryNormalizer


class TelemetryMultiHead(nn.Module):
    """Causal TCN trunk -> 4 defect logits + 1 anomaly logit (5 outputs)."""

    def __init__(self, channels=(32, 64, 64, 64), dilations=(1, 2, 4, 8)) -> None:
        super().__init__()
        self.tcn = CausalMultiScaleDilatedTCN(4, channels, 3, dilations)
        self.head = nn.Linear(channels[-1], 5)

    def forward(self, x):
        pn, _, pooled = self.tcn(x)
        return self.head(pooled), pn


def fit_tel(X: np.ndarray, Y5: np.ndarray, device: str, epochs: int = 25, seed: int = 0) -> TelemetryMultiHead:
    torch.manual_seed(seed)
    m = TelemetryMultiHead().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
    Xt, Yt = torch.tensor(X, dtype=torch.float32), torch.tensor(Y5, dtype=torch.float32)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 64):
            i = perm[s:s + 64]
            bx = Xt[i].to(device)
            opt.zero_grad()
            lg, pn = m(bx)
            loss = F.binary_cross_entropy_with_logits(lg, Yt[i].to(device)) + 0.3 * F.huber_loss(pn, bx[:, 1:, :])
            loss.backward()
            opt.step()
    return m.eval()


@torch.no_grad()
def tel_logits(m: TelemetryMultiHead, X: np.ndarray, device: str) -> np.ndarray:
    out = []
    for s in range(0, len(X), 256):
        out.append(m(torch.tensor(X[s:s + 256], dtype=torch.float32, device=device))[0].cpu().numpy())
    return np.vstack(out)


def telemetry_oof(X_raw: np.ndarray, Y5: np.ndarray, lots: np.ndarray, dev_mask: np.ndarray, device: str, n_folds: int = 4, seed: int = 0) -> tuple[np.ndarray, Any, Any]:
    """Returns (logits [N,5] OOF on dev seams and final-model predictions on non-dev seams, final model, normalizer)."""
    N = len(X_raw)
    out = np.zeros((N, 5), dtype=np.float32)
    dev_idx = np.where(dev_mask)[0]
    for f, (a, b) in enumerate(GroupKFold(n_folds).split(dev_idx, groups=lots[dev_idx])):
        ia, ib = dev_idx[a], dev_idx[b]
        norm = CausalTelemetryNormalizer(10).fit(X_raw[ia])
        m = fit_tel(norm.transform(X_raw[ia]), Y5[ia], device, seed=seed + f)
        out[ib] = tel_logits(m, norm.transform(X_raw[ib]), device)
    norm = CausalTelemetryNormalizer(10).fit(X_raw[dev_idx])
    m = fit_tel(norm.transform(X_raw[dev_idx]), Y5[dev_idx], device, seed=seed + 99)
    te = np.where(~dev_mask)[0]
    out[te] = tel_logits(m, norm.transform(X_raw[te]), device)
    return out, m, norm


def vision_oof(manifest: pd.DataFrame, dev_mask: np.ndarray, device: str, n_folds: int = 4, epochs: int = 5, seed: int = 0) -> tuple[np.ndarray, Any]:
    """MobileNetV3 5-class image model; returns log-probs [N,5] OOF on dev images, final-model predictions on the rest."""
    from torch.utils.data import DataLoader

    from src.vision.detectors import StitchingNetClassifier, VisionManifestDataset
    from src.vision.preprocessing import build_vision_eval_transform, build_vision_train_transform

    N = len(manifest)
    out = np.zeros((N, 5), dtype=np.float32)
    lots = manifest["lot_id"].to_numpy()
    y = manifest["class_id"].to_numpy()
    tr_tf, ev_tf = build_vision_train_transform(224), build_vision_eval_transform(224)

    def train(idx: np.ndarray, sd: int) -> nn.Module:
        torch.manual_seed(sd)
        net = StitchingNetClassifier(num_classes=5).to(device)
        cnt = np.bincount(y[idx], minlength=5).astype(float) + 1
        w = torch.tensor((cnt.sum() / (5 * cnt)) ** 0.5, dtype=torch.float32, device=device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-3)
        dl = DataLoader(VisionManifestDataset(manifest, idx, tr_tf), batch_size=48, shuffle=True, num_workers=0)
        for _ in range(epochs):
            net.train()
            for xb, yb, _ in dl:
                opt.zero_grad()
                F.cross_entropy(net(xb.to(device)), yb.to(device), weight=w).backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def pred(net: nn.Module, idx: np.ndarray) -> np.ndarray:
        res = []
        for xb, _, _ in DataLoader(VisionManifestDataset(manifest, idx, ev_tf), batch_size=96, shuffle=False, num_workers=0):
            res.append(torch.log_softmax(net(xb.to(device)), 1).cpu().numpy())
        return np.vstack(res)

    dev_idx = np.where(dev_mask)[0]
    for f, (a, b) in enumerate(GroupKFold(n_folds).split(dev_idx, groups=lots[dev_idx])):
        net = train(dev_idx[a], seed + f)
        out[dev_idx[b]] = pred(net, dev_idx[b])
    net = train(dev_idx, seed + 99)
    te = np.where(~dev_mask)[0]
    out[te] = pred(net, te)
    return out, net
