"""Phase 3 (v2): domain-generalisation methods vs ERM under leave-one-style-group-out (LOGO) and leave-one-weave-out (LOFO).
Protocol: dev rows only (final test untouched), 2 seeds per fold, per-fold macro PR-AUC, paired fold-wise difference vs ERM.
DANN-GP is NOT run (its gradient-penalty implementation differentiated w.r.t. a non-leaf tensor; recorded, not hidden).
All data is synthetic; absolute numbers are simulator behaviour."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.domain_gen.adaptation import train_tabm_domain_generalization
from src.tabular.losses import MultiTaskTabMLoss
from src.tabular.models_tabm import MultiTaskTabM
from src.tabular.preprocessing import TabularStage1Preprocessor
from src.tracking.ledger import ExperimentLedger
from src.utils.config import ROOT_DIR, get_device, load_all_configs, set_global_seed

METHODS = ["erm", "groupdro", "deep_coral", "mk_mmd"]
SEEDS = (0, 1)


def macro_ap(y, p):
    return float(np.mean([average_precision_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if y[:, k].sum() > 0]))


def main() -> None:
    cfgs = load_all_configs()
    set_global_seed(int(cfgs["base"]["project"]["seed"]))
    device = get_device(True)
    df = pd.read_parquet(ROOT_DIR / "data" / "synthetic" / "stage1_process.parquet")
    sp = json.loads((ROOT_DIR / "data" / "processed" / "stage1_splits.json").read_text())
    dev = df.iloc[sp["dev_idx"]].reset_index(drop=True)
    dg = cfgs["domain_gen"]["domain_gen"]
    t_cfg = cfgs["tabular_tabm"]["tabm"]
    epochs = 20
    ledger = ExperimentLedger("phase3_domain_gen", "05_domain_gen")
    rows = []
    for axis, folds in (("logo", sp["logo_folds"]), ("lofo", sp["lofo_folds"])):
        for fi, fd in enumerate(folds):
            key = "styles" if axis == "logo" else "weaves"
            tr_df = dev.iloc[np.array(fd["train"])].reset_index(drop=True)
            te_df = dev.iloc[np.array(fd["test"])].reset_index(drop=True)
            prep = TabularStage1Preprocessor(n_bins=int(t_cfg["plr_n_bins"])).fit(tr_df)
            xn, xc = prep.transform_features(tr_df)
            yb, yc = prep.transform_targets(tr_df)
            xn_t, xc_t = prep.transform_features(te_df)
            yb_t, _ = prep.transform_targets(te_df)
            dom = tr_df["style_id"].astype("category").cat.codes.to_numpy()
            pos = np.maximum(1.0, yb.sum(0))
            pw = torch.tensor(np.sqrt(np.maximum(1.0, len(yb) - pos) / pos), dtype=torch.float32, device=device)
            for method in METHODS:
                for sd in SEEDS:
                    set_global_seed(100 * fi + sd)
                    model = MultiTaskTabM(bin_edges=prep.bin_edges, cat_cardinalities=prep.cat_cardinalities, n_defect_tasks=yb.shape[1], n_cont_targets=yc.shape[1],
                                          k_ensemble=int(t_cfg.get("k_ensemble", 16)), plr_d_embedding=int(t_cfg["plr_d_embedding"]), hidden_dims=(192, 192, 96))
                    crit = MultiTaskTabMLoss(n_defect_tasks=yb.shape[1], focal_gamma=float(t_cfg["focal_gamma"]))
                    model = train_tabm_domain_generalization(model, crit, xn, xc, yb, yc, dom, pos_weights=pw, method=method, epochs=epochs,
                                                             batch_size=int(dg["batch_size"]), lr=float(dg["lr"]), groupdro_eta=float(dg["groupdro_eta"]),
                                                             lambda_align=float(dg["lambda_coral"]), device=device, ledger=ledger if (axis == "logo" and fi == 0 and sd == 0) else None)
                    model.eval()
                    with torch.no_grad():
                        out = model.predict_with_uncertainty(torch.tensor(xn_t, dtype=torch.float32, device=device), torch.tensor(xc_t, dtype=torch.long, device=device))
                    p = out["probs_mean"].cpu().numpy()
                    rows.append({"axis": axis, "fold": fi, "held_out": "+".join(fd[key]), "method": method, "seed": sd, "n_test": len(te_df), "macro_pr_auc": macro_ap(yb_t, p),
                                 "prevalence": float(yb_t.mean()), "is_synthetic": True})
                    print(f"[03] {axis} fold{fi} {method} s{sd}: {rows[-1]['macro_pr_auc']:.3f}", flush=True)
    runs = pd.DataFrame(rows)
    ledger.save_table(runs, "dg_fold_runs.csv")
    per = runs.groupby(["axis", "fold", "method"])["macro_pr_auc"].mean().reset_index()
    summ = []
    rng = np.random.default_rng(0)
    for (axis, m), g in per.groupby(["axis", "method"]):
        erm = per[(per.axis == axis) & (per.method == "erm")].set_index("fold")["macro_pr_auc"]
        v = g.set_index("fold")["macro_pr_auc"]
        d = (v - erm).to_numpy()
        bs = rng.choice(d, (4000, len(d))).mean(1)
        summ.append({"axis": axis, "method": m, "mean_pr_auc": float(v.mean()), "worst_fold_pr_auc": float(v.min()), "fold_sd": float(v.std()), "n_folds": int(len(v)),
                     "diff_vs_erm": float(d.mean()), "diff_ci_lo": float(np.percentile(bs, 2.5)), "diff_ci_hi": float(np.percentile(bs, 97.5)),
                     "significant_vs_erm": bool(m != "erm" and (np.percentile(bs, 2.5) > 0 or np.percentile(bs, 97.5) < 0)), "dann_gp": "not run (implementation bug, removed)", "is_synthetic": True})
    sdf = pd.DataFrame(summ)
    ledger.save_table(sdf, "dg_3axis_matrix.csv")
    ledger.save_loss_history("phase3_dg")
    ledger.plot_loss_curves("dg_loss_trajectories.png", "Domain-generalisation training losses (LOGO fold 0, seed 0)")
    piv = sdf.pivot(index="method", columns="axis", values="mean_pr_auc")
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    im = ax.imshow(piv.to_numpy(), cmap="viridis", aspect="auto")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([c.upper() for c in piv.columns])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.iloc[i, j]:.3f}", ha="center", va="center", color="white", fontweight="bold")
    fig.colorbar(im, ax=ax, label="macro PR-AUC (mean over held-out folds)")
    ax.set_title("Domain generalisation (dev rows, synthetic)")
    fig.tight_layout()
    fig.savefig(ledger.pres_dir / "logo_lofo_generalization_heatmap.png", dpi=200)
    plt.close(fig)
    ledger.update_master_ledger("phase3_domain_gen", {"summary": summ})
    print("[03 Complete]", flush=True)


if __name__ == "__main__":
    main()
