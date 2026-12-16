"""Neural trainers with log-loss early stopping (TabM and MLP), used by the benchmark zoo and the production bundle."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tabular.losses import MultiTaskTabMLoss
from src.tabular.models_baselines import MultiTaskMLP
from src.tabular.models_tabm import MultiTaskTabM
from src.tabular.preprocessing import TabularStage1Preprocessor
from src.utils.metrics import log_loss_np


def _macro_ll(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([log_loss_np(y[:, k], p[:, k]) for k in range(y.shape[1])]))


def train_tabm(prep: TabularStage1Preprocessor, tr: pd.DataFrame, va: pd.DataFrame, t_cfg: dict[str, Any], device: str,
               seed: int = 0, max_epochs: int | None = None, ledger=None, label: str = "TabM") -> tuple[MultiTaskTabM, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    xn, xc = prep.transform_features(tr)
    yb, yc = prep.transform_targets(tr)
    vn, vc = prep.transform_features(va)
    vb, _ = prep.transform_targets(va)
    model = MultiTaskTabM(
        bin_edges=prep.bin_edges, cat_cardinalities=prep.cat_cardinalities, n_defect_tasks=yb.shape[1], n_cont_targets=yc.shape[1],
        n_quantiles=len(t_cfg["quantiles"]), k_ensemble=int(t_cfg["k_ensemble"]), plr_d_embedding=int(t_cfg["plr_d_embedding"]),
        plr_sigma=float(t_cfg["plr_sigma"]), cat_d_embedding=int(t_cfg["cat_d_embedding"]), hidden_dims=tuple(t_cfg["hidden_dims"]),
        dropout=float(t_cfg["dropout"]),
    ).to(device)
    crit = MultiTaskTabMLoss(n_defect_tasks=yb.shape[1], quantiles=tuple(t_cfg["quantiles"]), focal_gamma=float(t_cfg.get("focal_gamma", 0.0)),
                             cont_weight=float(t_cfg.get("cont_weight", 0.2))).to(device)
    epochs = max_epochs or int(t_cfg["max_epochs"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(t_cfg["lr"]), weight_decay=float(t_cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xn, Xc, Yb, Yc = (torch.tensor(a, dtype=d) for a, d in ((xn, torch.float32), (xc, torch.long), (yb, torch.float32), (yc, torch.float32)))
    vn_t, vc_t = torch.tensor(vn, dtype=torch.float32, device=device), torch.tensor(vc, dtype=torch.long, device=device)
    bs = int(t_cfg["batch_size"])
    best, best_state, bad, best_ep = 1e9, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xn))
        for s in range(0, len(Xn), bs):
            idx = perm[s:s + bs]
            opt.zero_grad()
            lg, q, _ = model(Xn[idx].to(device), Xc[idx].to(device))
            loss, _ = crit(lg, q, Yb[idx].to(device), Yc[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()
        with torch.no_grad():
            out = model.predict_with_uncertainty(vn_t, vc_t)
        ll = _macro_ll(vb, out["probs_mean"].cpu().numpy())
        if ledger is not None:
            ledger.log_epoch(label, ep, val_macro_logloss=ll, train_loss=float(loss.item()))
        if ll < best - 1e-5:
            best, best_ep, bad = ll, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(t_cfg["early_stopping_patience"]):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), {"best_epoch": best_ep, "val_logloss": best}


@torch.no_grad()
def predict_tabm(model: MultiTaskTabM, prep: TabularStage1Preprocessor, df: pd.DataFrame, device: str) -> dict[str, np.ndarray]:
    xn, xc = prep.transform_features(df)
    out = model.predict_with_uncertainty(torch.tensor(xn, dtype=torch.float32, device=device), torch.tensor(xc, dtype=torch.long, device=device))
    return {k: v.cpu().numpy() for k, v in out.items()}


def train_mlp(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray, device: str, seed: int = 0, epochs: int = 80,
              patience: int = 12) -> nn.Module:
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    net = MultiTaskMLP(Xtr.shape[1], n_tasks=ytr.shape[1], n_cont=1).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    Xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    Yt = torch.tensor(ytr, dtype=torch.float32)
    Xv = torch.tensor((Xva - mu) / sd, dtype=torch.float32, device=device)
    best, bst, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for s in range(0, len(Xt), 256):
            idx = perm[s:s + 256]
            opt.zero_grad()
            lc, _ = net(Xt[idx].to(device))
            F.binary_cross_entropy_with_logits(lc, Yt[idx].to(device)).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(net(Xv)[0]).cpu().numpy()
        ll = _macro_ll(yva, pv)
        if ll < best - 1e-5:
            best, bad, bst = ll, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(bst)
    net.eval()
    net._mu, net._sd = mu, sd  # type: ignore[attr-defined]
    return net


@torch.no_grad()
def predict_mlp(net: nn.Module, X: np.ndarray, device: str) -> np.ndarray:
    Xt = torch.tensor((X - net._mu) / net._sd, dtype=torch.float32, device=device)  # type: ignore[attr-defined]
    return torch.sigmoid(net(Xt)[0]).cpu().numpy()
