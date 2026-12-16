"""Real Industrial Sewing Machine Telemetry Benchmark (Paper 8 Liersch 506 CNC ASM, is_synthetic=False).

Fixes ALL 4 Paper 8 intra-paper flaws:
  1. Strictly causal k=10 baseline normalization + frozen train-fold IQR (no future-stitch min-max leakage).
  2. Anomaly threshold tau calibrated strictly on D_val (never on X_test).
  3. Evaluated at realistic real-world dataset prevalence (206 / 3642 = 5.66%) alongside balanced metrics.
  4. Benchmarks Causal Multi-Scale Dilated TCN + Light PatchTST against Paper 8's 1D-CNN.
"""
from __future__ import annotations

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
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.telemetry.models_ts import (
    CausalMultiScaleDilatedTCN,
    LightPatchTST,
    Paper8CNN1DBaseline,
    calibrate_threshold_for_prevalence,
)
from src.telemetry.preprocessing import CausalTelemetryNormalizer
from src.tracking.ledger import ExperimentLedger
from src.utils.config import ROOT_DIR, get_device, load_all_configs, set_global_seed


def main() -> None:
    cfgs = load_all_configs()
    set_global_seed(int(cfgs["base"]["project"]["seed"]))
    device = get_device(True)

    asm_dir = ROOT_DIR / "data" / "raw" / "telemetry" / "asm_paper8" / "data"
    norm_arr = np.load(asm_dir / "normal-3436x86.npy").astype(np.float32)    # [3436, 86]
    anom_arr = np.load(asm_dir / "anomalous-206x86.npy").astype(np.float32)  # [206, 86]

    # Add channel dim C=1 -> [N, 86, 1]
    norm_3d = norm_arr[:, :, None]
    anom_3d = anom_arr[:, :, None]

    import os
    seed = int(os.environ.get("ASM_SEED", "42"))
    mode = os.environ.get("ASM_SPLIT", "random")  # random | block (contiguous file-order blocks; the npy files carry NO recording id)
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    if mode == "block":
        n_perm, a_perm = np.arange(len(norm_3d)), np.arange(len(anom_3d))
    else:
        n_perm = rng.permutation(len(norm_3d))
        a_perm = rng.permutation(len(anom_3d))

    # Realistic split preserving true anomalous samples across val/test while training SSL mostly on normal
    # Train: 2748 normal + 60 anomalous (for supervised TCN/PatchTST head) | Val: 344 normal + 46 anom | Test: 344 normal + 100 anom
    tr_norm = norm_3d[n_perm[:2748]]
    val_norm = norm_3d[n_perm[2748:3092]]
    te_norm = norm_3d[n_perm[3092:]]

    tr_anom = anom_3d[a_perm[:60]]
    val_anom = anom_3d[a_perm[60:106]]
    te_anom = anom_3d[a_perm[106:]]

    X_tr_raw = np.concatenate([tr_norm, tr_anom], axis=0)
    y_tr = np.concatenate([np.zeros(len(tr_norm), dtype=int), np.ones(len(tr_anom), dtype=int)])
    X_val_raw = np.concatenate([val_norm, val_anom], axis=0)
    y_val = np.concatenate([np.zeros(len(val_norm), dtype=int), np.ones(len(val_anom), dtype=int)])
    X_te_raw = np.concatenate([te_norm, te_anom], axis=0)
    y_te = np.concatenate([np.zeros(len(te_norm), dtype=int), np.ones(len(te_anom), dtype=int)])

    # Strictly causal normalization fit ONLY on training fold
    norm = CausalTelemetryNormalizer(baseline_k=10).fit(X_tr_raw)
    X_tr = norm.transform(X_tr_raw)
    X_val = norm.transform(X_val_raw)
    X_te = norm.transform(X_te_raw)

    real_prev = float(len(anom_arr) / (len(norm_arr) + len(anom_arr)))  # ~0.0566
    ledger = ExperimentLedger("phase4_real_asm_telemetry", "06_vision_telemetry")
    rows: list[dict[str, Any]] = []

    def _score_report(name: str, val_s: np.ndarray, te_s: np.ndarray) -> dict[str, Any]:
        tau, _ = calibrate_threshold_for_prevalence(val_s, y_val, target_prevalence=real_prev)
        pred = (te_s >= tau).astype(int)
        tpr = float(pred[y_te == 1].mean())
        fpr = float(pred[y_te == 0].mean())
        denom = tpr * real_prev + fpr * (1.0 - real_prev)
        prec_real = (tpr * real_prev / denom) if denom > 1e-8 else 0.0
        bs = np.random.default_rng(0)
        bsv = []
        for _ in range(300):
            ii = bs.integers(0, len(y_te), len(y_te))
            if y_te[ii].sum() > 0:
                bsv.append(average_precision_score(y_te[ii], te_s[ii]))
        return {
            "model": name, "split_mode": mode, "seed": seed, "n_test": int(len(y_te)), "n_test_anom": int(y_te.sum()),
            "pr_auc_ci_lo": round(float(np.percentile(bsv, 2.5)), 4), "pr_auc_ci_hi": round(float(np.percentile(bsv, 97.5)), 4),
            "dataset": "Paper8_Liersch506_ASM_Real",
            "is_synthetic": False,
            "pr_auc": round(float(average_precision_score(y_te, te_s)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, te_s)), 4),
            "f1_at_val_tau": round(float(f1_score(y_te, pred, zero_division=0)), 4),
            "mcc_at_val_tau": round(float(matthews_corrcoef(y_te, pred)), 4),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
            "precision_at_5_7pct_prev": round(prec_real, 4),
        }

    # 1. Causal Multi-Scale Dilated TCN (in_channels=1)
    tcn = CausalMultiScaleDilatedTCN(in_channels=1, channels=(32, 64, 64, 64), kernel_size=3, dilations=(1, 2, 4, 8)).to(device)
    opt_t = torch.optim.AdamW(tcn.parameters(), lr=1e-3, weight_decay=1e-4)
    pw = torch.tensor([float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))], device=device)
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    xv = torch.tensor(X_val, dtype=torch.float32, device=device)
    xte = torch.tensor(X_te, dtype=torch.float32, device=device)

    for ep in range(1, 51):
        tcn.train()
        perm = torch.randperm(len(xt))
        tot_l, steps = 0.0, 0
        for s in range(0, len(xt), 64):
            idx = perm[s : s + 64]
            bx, by = xt[idx].to(device), yt[idx].to(device)
            opt_t.zero_grad()
            pn, lg, _ = tcn(bx)
            loss = F.huber_loss(pn, bx[:, 1:, :]) + 0.9 * F.binary_cross_entropy_with_logits(lg, by, pos_weight=pw)
            loss.backward()
            opt_t.step()
            tot_l += float(loss.item())
            steps += 1
        if ep % 5 == 0 or ep == 50:
            ledger.log_epoch("RealASM_Causal_TCN", ep, loss=tot_l / max(1, steps))

    tcn.eval()
    with torch.no_grad():
        pn_v, lg_v, _ = tcn(xv)
        err_v = ((pn_v - xv[:, 1:, :]) ** 2).mean(dim=(1, 2)).cpu().numpy()
        s_tcn_v = 0.65 * torch.sigmoid(lg_v).cpu().numpy() + 0.35 * (err_v / max(1e-4, np.quantile(err_v, 0.95)))
        pn_te, lg_te, _ = tcn(xte)
        err_te = ((pn_te - xte[:, 1:, :]) ** 2).mean(dim=(1, 2)).cpu().numpy()
        s_tcn_te = 0.65 * torch.sigmoid(lg_te).cpu().numpy() + 0.35 * (err_te / max(1e-4, np.quantile(err_v, 0.95)))
    rows.append(_score_report("Causal_Dilated_TCN", s_tcn_v, s_tcn_te))

    # 2. Light PatchTST
    ptst = LightPatchTST(in_channels=1, patch_len=16, stride=8, d_model=64, n_heads=4, n_layers=3).to(device)
    opt_p = torch.optim.AdamW(ptst.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(1, 46):
        ptst.train()
        perm = torch.randperm(len(xt))
        tot_l, steps = 0.0, 0
        for s in range(0, len(xt), 64):
            idx = perm[s : s + 64]
            bx, by = xt[idx].to(device), yt[idx].to(device)
            opt_p.zero_grad()
            rec, lg, _, tgt_p = ptst(bx)
            loss = F.mse_loss(rec, tgt_p) + 0.9 * F.binary_cross_entropy_with_logits(lg, by, pos_weight=pw)
            loss.backward()
            opt_p.step()
            tot_l += float(loss.item())
            steps += 1
        if ep % 5 == 0 or ep == 45:
            ledger.log_epoch("RealASM_PatchTST", ep, loss=tot_l / max(1, steps))

    ptst.eval()
    with torch.no_grad():
        s_pt_v = torch.sigmoid(ptst(xv)[1]).cpu().numpy()
        s_pt_te = torch.sigmoid(ptst(xte)[1]).cpu().numpy()
    rows.append(_score_report("Light_PatchTST", s_pt_v, s_pt_te))

    # 3. Paper 8 Self-Supervised 1D-CNN (normal-only training, causal norm, D_val threshold)
    w = 50
    cnn1d = Paper8CNN1DBaseline(window_size=w, out_channels=5, kernel_size=3).to(device)
    opt_c = torch.optim.Adam(cnn1d.parameters(), lr=1e-3)
    x_tr_norm_only = X_tr[y_tr == 0, :, 0]
    us, ys = [], []
    for s in range(len(x_tr_norm_only)):
        for t in range(w, 86):
            us.append(x_tr_norm_only[s, t - w : t])
            ys.append(x_tr_norm_only[s, t])
    u_t = torch.tensor(np.array(us), dtype=torch.float32).unsqueeze(1)
    y_t = torch.tensor(np.array(ys), dtype=torch.float32)

    for ep in range(1, 21):
        cnn1d.train()
        perm = torch.randperm(len(u_t))
        for s in range(0, len(u_t), 512):
            idx = perm[s : s + 512]
            opt_c.zero_grad()
            loss = F.mse_loss(cnn1d(u_t[idx].to(device)), y_t[idx].to(device))
            loss.backward()
            opt_c.step()

    def _score_c1(seq_2d: np.ndarray) -> np.ndarray:
        cnn1d.eval()
        out_s = []
        with torch.no_grad():
            for s in range(len(seq_2d)):
                win = np.stack([seq_2d[s, t - w : t] for t in range(w, 86)], axis=0)
                pred = cnn1d(torch.tensor(win, dtype=torch.float32, device=device).unsqueeze(1)).cpu().numpy()
                out_s.append(float(np.mean((pred - seq_2d[s, w:]) ** 2)))
        return np.array(out_s, dtype=np.float32)

    s_c1_v = _score_c1(X_val[:, :, 0])
    s_c1_te = _score_c1(X_te[:, :, 0])
    rows.append(_score_report("Paper8_CNN1D_LeakFree", s_c1_v, s_c1_te))

    # 4. Simple feature baseline (logistic regression on summary statistics of the causally-normalised trace)
    from sklearn.linear_model import LogisticRegression

    def _feats(X):
        x = X[:, :, 0]
        d = np.diff(x, axis=1)
        return np.column_stack([x.mean(1), x.std(1), x.min(1), x.max(1), np.abs(d).max(1), np.abs(d).mean(1), x[:, :20].std(1), x[:, -20:].std(1)])
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(_feats(X_tr), y_tr)
    rows.append(_score_report("LR_summary_stats_baseline", lr.decision_function(_feats(X_val)), lr.decision_function(_feats(X_te))))

    df_run = pd.DataFrame(rows)
    cache = ROOT_DIR / "artifacts" / "cache" / "asm_runs.csv"
    prev = pd.read_csv(cache) if cache.exists() else pd.DataFrame()
    prev = prev[~((prev.get("seed", pd.Series(dtype=int)) == seed) & (prev.get("split_mode", pd.Series(dtype=str)) == mode))] if len(prev) else prev
    allr = pd.concat([prev, df_run], ignore_index=True)
    allr.to_csv(cache, index=False)
    agg = allr.groupby(["split_mode", "model"]).agg(n_runs=("seed", "count"), pr_auc_mean=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"), roc_auc_mean=("roc_auc", "mean"),
                                                   pr_auc_ci_lo_mean=("pr_auc_ci_lo", "mean"), pr_auc_ci_hi_mean=("pr_auc_ci_hi", "mean"), mcc_mean=("mcc_at_val_tau", "mean")).reset_index()
    agg["is_synthetic"] = False
    agg["note"] = "REAL ASM data; npy files carry no recording ids, so recording-level splitting is impossible. 'block' = contiguous file-order blocks (assumes file order is time order)."
    ledger.save_table(agg, "telemetry_real_asm_benchmark.csv")
    df_real = agg

    # Plot real ASM waveforms (normal vs anomalous)
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 4.8), sharex=True)
    axes[0].plot(norm_arr[0], label="Real Normal Stitching (Liersch 506 ASM)")
    axes[0].set_ylabel("Bobbin Delta Angle")
    axes[0].legend()
    axes[1].plot(anom_arr[0], color="crimson", label="Real Anomalous Stitching (Liersch 506 ASM)")
    axes[1].set_xlabel("Stitch Index (0..85)")
    axes[1].set_ylabel("Bobbin Delta Angle")
    axes[1].legend()
    fig.suptitle("Real Industrial Sewing Machine Telemetry (Paper 8 Dataset, is_synthetic=False)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ledger.pres_dir / "telemetry_real_asm_trace.png", dpi=220)
    plt.close(fig)

    ledger.update_master_ledger("phase4_real_asm_telemetry", {"real_asm_rows": rows})
    print(df_real.to_string(index=False))


if __name__ == "__main__":
    main()
