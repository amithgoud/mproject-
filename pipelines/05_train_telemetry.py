"""Phase 4B Pipeline: Causal Sewing Telemetry Anomaly Detection (Dilated TCN & PatchTST vs Paper 8 1D-CNN)."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.telemetry.models_ts import (
    CausalMultiScaleDilatedTCN,
    LightPatchTST,
    Paper8CNN1DBaseline,
    calibrate_threshold_for_prevalence,
)
from src.telemetry.preprocessing import CausalTelemetryNormalizer, extract_seam_tensors
from src.tracking.ledger import ExperimentLedger
from src.utils.config import ROOT_DIR, get_device, load_all_configs, set_global_seed


def _eval_ts_metrics(
    scores_te: np.ndarray, y_te: np.ndarray, tau_val: float, target_prev: float = 0.06
) -> dict[str, float]:
    pr_auc = float(average_precision_score(y_te, scores_te))
    roc = float(roc_auc_score(y_te, scores_te))
    neg = scores_te[y_te == 0]
    pos = scores_te[y_te == 1]
    thr90 = float(np.quantile(pos, 0.10)) if len(pos) else 0.0
    fpr_at_90 = float((neg >= thr90).mean()) if len(neg) else 0.0

    pred = scores_te >= tau_val
    tpr = float(pred[y_te == 1].mean()) if (y_te == 1).any() else 0.0
    fpr = float(pred[y_te == 0].mean()) if (y_te == 0).any() else 0.0
    denom = tpr * target_prev + fpr * (1.0 - target_prev)
    prec_6pct = (tpr * target_prev / denom) if denom > 1e-8 else 0.0
    return {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc, 4),
        "fpr_at_90rec": round(fpr_at_90, 4),
        "test_tpr_at_val_tau": round(tpr, 4),
        "test_fpr_at_val_tau": round(fpr, 4),
        "precision_at_6pct_prev": round(prec_6pct, 4),
    }


def main() -> None:
    cfgs = load_all_configs()
    set_global_seed(int(cfgs["base"]["project"]["seed"]))
    device = get_device(True)
    t_cfg = cfgs["telemetry_tcn"]["telemetry"]

    tel_df = pd.read_parquet(ROOT_DIR / "data" / "synthetic" / "stage2_telemetry.parquet")
    X_raw, y_seam, y_stitch, seam_ids, lot_ids = extract_seam_tensors(
        tel_df, seam_len=int(t_cfg["short_seam_len"])
    )

    # Lot-safe split (65% train, 15% val, 20% test)
    uniq_lots = list(dict.fromkeys(lot_ids))
    n_l = len(uniq_lots)
    tr_lots = set(uniq_lots[: int(0.65 * n_l)])
    val_lots = set(uniq_lots[int(0.65 * n_l) : int(0.80 * n_l)])
    te_lots = set(uniq_lots[int(0.80 * n_l) :])

    lot_arr = np.array(lot_ids)
    tr_mask = np.isin(lot_arr, list(tr_lots))
    val_mask = np.isin(lot_arr, list(val_lots))
    te_mask = np.isin(lot_arr, list(te_lots))

    # Strictly causal baseline normalization (k=10 initial stitches + frozen train-fold global IQR)
    norm = CausalTelemetryNormalizer(baseline_k=int(t_cfg["causal_baseline_k"])).fit(X_raw[tr_mask])
    X_tr = norm.transform(X_raw[tr_mask])
    X_val = norm.transform(X_raw[val_mask])
    X_te = norm.transform(X_raw[te_mask])
    y_tr, y_val, y_te = y_seam[tr_mask], y_seam[val_mask], y_seam[te_mask]

    ledger = ExperimentLedger("phase4_telemetry", "06_vision_telemetry")
    tel_rows: list[dict[str, Any]] = []

    # 1. Primary: Causal Multi-Scale Dilated TCN
    tcn = CausalMultiScaleDilatedTCN(
        in_channels=4,
        channels=tuple(t_cfg["tcn"]["channels"]),
        kernel_size=int(t_cfg["tcn"]["kernel_size"]),
        dilations=tuple(t_cfg["tcn"]["dilations"]),
        dropout=float(t_cfg["tcn"]["dropout"]),
    ).to(device)
    opt_tcn = torch.optim.AdamW(tcn.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_w = torch.tensor([float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))], device=device)

    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    xv = torch.tensor(X_val, dtype=torch.float32, device=device)
    xte = torch.tensor(X_te, dtype=torch.float32, device=device)

    for ep in range(1, 36):
        tcn.train()
        perm = torch.randperm(len(xt))
        tot_l, steps = 0.0, 0
        for s in range(0, len(xt), 64):
            idx = perm[s : s + 64]
            bx = xt[idx].to(device)
            by = yt[idx].to(device)
            opt_tcn.zero_grad()
            pred_next, logit, _ = tcn(bx)
            l_next = F.huber_loss(pred_next, bx[:, 1:, :])
            l_sup = F.binary_cross_entropy_with_logits(logit, by, pos_weight=pos_w)
            loss = l_next + 0.8 * l_sup
            loss.backward()
            opt_tcn.step()
            tot_l += float(loss.item())
            steps += 1
        ledger.log_epoch("Causal_Dilated_TCN", ep, total_loss=tot_l / max(1, steps))

    tcn.eval()
    with torch.no_grad():
        pn_v, lg_v, _ = tcn(xv)
        err_v = ((pn_v - xv[:, 1:, :]) ** 2).mean(dim=(1, 2)).cpu().numpy()
        prob_v = torch.sigmoid(lg_v).cpu().numpy()
        score_v_tcn = 0.5 * prob_v + 0.5 * (err_v / max(1e-4, np.quantile(err_v, 0.95)))

        pn_te, lg_te, _ = tcn(xte)
        stitch_err_te = ((pn_te - xte[:, 1:, :]) ** 2).mean(dim=2).cpu().numpy()  # [N, L-1]
        err_te = stitch_err_te.mean(axis=1)
        prob_te = torch.sigmoid(lg_te).cpu().numpy()
        score_te_tcn = 0.5 * prob_te + 0.5 * (err_te / max(1e-4, np.quantile(err_v, 0.95)))

    tau_tcn, _ = calibrate_threshold_for_prevalence(score_v_tcn, y_val, target_prevalence=0.06)
    tel_rows.append({"model": "Causal_Dilated_TCN", "is_synthetic": True, **_eval_ts_metrics(score_te_tcn, y_te, tau_tcn)})
    torch.save(tcn.state_dict(), ROOT_DIR / "artifacts" / "checkpoints" / "telemetry_tcn.pt")

    # 2. Light PatchTST
    ptst = LightPatchTST(in_channels=4, patch_len=16, stride=8, d_model=64, n_heads=4, n_layers=3).to(device)
    opt_p = torch.optim.AdamW(ptst.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(1, 31):
        ptst.train()
        perm = torch.randperm(len(xt))
        tot_l, steps = 0.0, 0
        for s in range(0, len(xt), 64):
            idx = perm[s : s + 64]
            bx = xt[idx].to(device)
            by = yt[idx].to(device)
            opt_p.zero_grad()
            rec, logit, _, target_p = ptst(bx)
            loss = F.mse_loss(rec, target_p) + 0.8 * F.binary_cross_entropy_with_logits(logit, by, pos_weight=pos_w)
            loss.backward()
            opt_p.step()
            tot_l += float(loss.item())
            steps += 1
        ledger.log_epoch("Light_PatchTST", ep, total_loss=tot_l / max(1, steps))

    ptst.eval()
    with torch.no_grad():
        _, lg_pv, _, _ = ptst(xv)
        _, lg_pte, _, _ = ptst(xte)
        s_pv = torch.sigmoid(lg_pv).cpu().numpy()
        s_pte = torch.sigmoid(lg_pte).cpu().numpy()
    tau_p, _ = calibrate_threshold_for_prevalence(s_pv, y_val, target_prevalence=0.06)
    tel_rows.append({"model": "Light_PatchTST", "is_synthetic": True, **_eval_ts_metrics(s_pte, y_te, tau_p)})

    # 3. Paper 8 Univariate Self-Supervised 1D-CNN (normal-only training, causal norm, D_val threshold)
    w = int(t_cfg["window_size"])
    cnn1d = Paper8CNN1DBaseline(window_size=w, out_channels=5, kernel_size=3).to(device)
    opt_c1 = torch.optim.Adam(cnn1d.parameters(), lr=1e-3)
    x_tr_norm_ch0 = X_tr[y_tr == 0, :, 0]  # bobbin_tension_raw channel on normal seams only

    def _make_windows(seq_mat: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        us, ys = [], []
        for s in range(len(seq_mat)):
            for t in range(w, seq_mat.shape[1]):
                us.append(seq_mat[s, t - w : t])
                ys.append(seq_mat[s, t])
        return torch.tensor(np.array(us), dtype=torch.float32).unsqueeze(1), torch.tensor(np.array(ys), dtype=torch.float32)

    u_tr, y_u_tr = _make_windows(x_tr_norm_ch0)
    for ep in range(1, 21):
        cnn1d.train()
        perm = torch.randperm(len(u_tr))
        tot_l, steps = 0.0, 0
        for s in range(0, len(u_tr), 512):
            idx = perm[s : s + 512]
            opt_c1.zero_grad()
            pred = cnn1d(u_tr[idx].to(device))
            loss = F.mse_loss(pred, y_u_tr[idx].to(device))
            loss.backward()
            opt_c1.step()
            tot_l += float(loss.item())
            steps += 1
        if ep % 2 == 0 or ep == 20:
            ledger.log_epoch("Paper8_CNN1D_Baseline", ep, total_loss=tot_l / max(1, steps))

    def _score_cnn1d(seq_mat: np.ndarray) -> np.ndarray:
        cnn1d.eval()
        scores = []
        with torch.no_grad():
            for s in range(len(seq_mat)):
                us = np.stack([seq_mat[s, t - w : t] for t in range(w, seq_mat.shape[1])], axis=0)
                yt_seq = seq_mat[s, w:]
                pred = cnn1d(torch.tensor(us, dtype=torch.float32, device=device).unsqueeze(1)).cpu().numpy()
                scores.append(float(np.mean((pred - yt_seq) ** 2)))
        return np.array(scores, dtype=np.float32)

    s_c1_val = _score_cnn1d(X_val[:, :, 0])
    s_c1_te = _score_cnn1d(X_te[:, :, 0])
    tau_c1, _ = calibrate_threshold_for_prevalence(s_c1_val, y_val, target_prevalence=0.06)
    tel_rows.append({"model": "Paper8_CNN1D_CausalNorm", "is_synthetic": True, **_eval_ts_metrics(s_c1_te, y_te, tau_c1)})

    # Save telemetry cache for Fusion (Phase 4C)
    with open(ROOT_DIR / "artifacts" / "checkpoints" / "telemetry_bundle.pkl", "wb") as f:
        pickle.dump(
            {
                "norm": norm,
                "tau_tcn": tau_tcn,
                "seam_ids": seam_ids,
                "lot_ids": lot_ids,
                "score_all_tcn": None,  # computed in fusion
            },
            f,
        )

    df_tel = pd.DataFrame(tel_rows)
    ledger.save_table(df_tel, "telemetry_benchmark.csv")
    ledger.save_loss_history("phase4_telemetry")

    # Qualitative stitch slip trace plot
    anom_idx = np.where(y_te == 1)[0]
    norm_idx = np.where(y_te == 0)[0]
    if len(anom_idx) > 0 and len(norm_idx) > 0:
        fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.2), sharex=True)
        ia, inorm = int(anom_idx[0]), int(norm_idx[0])
        axes[0].plot(X_te[inorm, :, 0], label="Bobbin Tension (Causal Norm)")
        axes[0].plot(stitch_err_te[inorm], "--", label="TCN Prediction Error")
        axes[0].set_title(f"Normal Seam Trace (TCN Score={score_te_tcn[inorm]:.3f} < tau={tau_tcn:.3f})")
        axes[0].legend(fontsize=8)
        axes[1].plot(X_te[ia, :, 0], color="crimson", label="Bobbin Tension (Causal Norm)")
        axes[1].plot(stitch_err_te[ia], "--", color="black", label="TCN Prediction Error")
        axes[1].set_title(f"Anomalous Seam Trace (TCN Score={score_te_tcn[ia]:.3f} >= tau={tau_tcn:.3f})")
        axes[1].set_xlabel("Stitch Index (0..85)")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(ledger.pres_dir / "telemetry_slip_trace.png", dpi=220)
        plt.close(fig)

    ledger.update_master_ledger("phase4_telemetry", {"telemetry_rows": tel_rows})
    print("[Phase 4B Complete] Telemetry benchmarks & slip trace exported.")


if __name__ == "__main__":
    main()
