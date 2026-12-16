"""Phase 2b: production ensemble bundle, calibration comparison (Venn-Abers etc.), conformal risk control triage,
risk-binned conformal sets, per-target CQR, process-fault / unfamiliar-style OOD (no label oracle), proper unseen-style audit.
Everything evaluated on the untouched final-test lots. All data synthetic.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.schemas.data_contracts import STAGE1_CONTINUOUS_TARGETS, STAGE1_DEFECT_TARGETS
from src.tabular.features import flat_matrix
from src.tabular.preprocessing import TabularStage1Preprocessor
from src.tabular.tuning import _inner
from src.tabular.zoo import Y_COLS, fit_predict, logit, predict_component
from src.tabular.train_nn import predict_tabm, train_tabm
from src.tracking.ledger import ExperimentLedger
from src.uncertainty.calibration import CALIBRATORS, VennAbersCalibrator, aurc_ranked, adaptive_ece, calibration_slope_intercept, fit_temperature_scaling
from src.uncertainty.conformal import CQRIntervalCalibrator, HierarchicalMondrianConformal, RiskBinnedLAC, RiskControlledTriage
from src.uncertainty.process_ood import ProcessContextOOD
from src.utils.config import ROOT_DIR, get_device, load_all_configs, set_global_seed
from src.utils.metrics import brier_skill, log_loss_np
from src.utils.stats import _group_index, _resample_idx, group_bootstrap, macro_pr_auc

HEADS = [t.replace("y_", "") for t in STAGE1_DEFECT_TARGETS]
CACHE = ROOT_DIR / "artifacts" / "cache"
COMPONENTS = ["CatBoost_tuned", "LightGBM_tuned", "LR_eng"]


def boot_scalar(fn, y, p, groups, n_boot=300, seed=0):
    rng = np.random.default_rng(seed)
    gidx = _group_index(groups)
    v = []
    for _ in range(n_boot):
        i = _resample_idx(gidx, rng)
        if 0 < y[i].sum() < len(i):
            v.append(fn(y[i], p[i]))
    return float(fn(y, p)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main() -> None:
    t0 = time.time()
    cfgs = load_all_configs()
    set_global_seed(int(cfgs["base"]["project"]["seed"]))
    device = get_device(True)
    n_boot = int(cfgs["base"]["benchmark"]["n_boot"])
    df = pd.read_parquet(ROOT_DIR / "data" / "synthetic" / "stage1_process.parquet")
    sp = json.loads((ROOT_DIR / "data" / "processed" / "stage1_splits.json").read_text())
    dev_idx, test_idx = np.array(sp["dev_idx"]), np.array(sp["final_test_idx"])
    hp = json.loads((CACHE / "tuned_hp.json").read_text())
    t_cfg = {**cfgs["tabular_tabm"]["tabm"], **hp["tabm_cfg"]}
    oof = pickle.load(open(CACHE / "oof_cv.pkl", "rb"))
    Y = df[Y_COLS].to_numpy(dtype=int)
    lots = df["lot_id"].to_numpy()
    ledger_u = ExperimentLedger("phase2_uq", "03_uncertainty")
    ledger_o = ExperimentLedger("phase2_ood", "04_anomaly_ood")
    ledger_t = ExperimentLedger("phase2_tabm_train", "02_tabular")

    # ------------------ production components (fit on dev minus CQR/OOD-calibration lots) ------------------
    rng = np.random.default_rng(2024)
    dev_lots = df.iloc[dev_idx]["lot_id"].unique()
    cal_lots = set(rng.choice(dev_lots, int(0.12 * len(dev_lots)), replace=False))
    is_cal = df.iloc[dev_idx]["lot_id"].isin(cal_lots).to_numpy()
    fit_pool, cal_ids = dev_idx[~is_cal], dev_idx[is_cal]
    fit_ids, es_ids = _inner(df, fit_pool, seed=31)
    trf, vaf = df.iloc[fit_ids].reset_index(drop=True), df.iloc[es_ids].reset_index(drop=True)
    te_df = df.iloc[test_idx].reset_index(drop=True)
    cal_df = df.iloc[cal_ids].reset_index(drop=True)

    components: dict[str, Any] = {}
    for nm in COMPONENTS:
        _, m = fit_predict(nm, trf, vaf, [te_df], seed=5, hp=hp, device=device, t_cfg=t_cfg, return_models=True)
        components[nm] = m
    prep = TabularStage1Preprocessor(n_bins=int(t_cfg.get("plr_n_bins", 48))).fit(trf)
    tabm, info = train_tabm(prep, trf, vaf, t_cfg, device, seed=5, ledger=ledger_t, label="TabM_production")
    print(f"[02b] components fit; TabM best_epoch={info['best_epoch']} ({time.time() - t0:.0f}s)", flush=True)
    ledger_t.save_loss_history("phase2_tabular")
    ledger_t.plot_loss_curves("tabular_loss_curves.png", "TabM (BCE, fixed task weights) validation log-loss")

    def comp_probs(d: pd.DataFrame) -> dict[str, np.ndarray]:
        out = {nm: predict_component(nm, components[nm], d) for nm in COMPONENTS}
        o = predict_tabm(tabm, prep, d, device)
        out["TabM"] = o["probs_mean"]
        return out, o

    cp_te, o_te = comp_probs(te_df)
    z_te = np.mean([logit(p) for p in cp_te.values()], axis=0)
    cp_cal, o_cal = comp_probs(cal_df)

    # ------------------ calibration comparison ------------------
    z_oof = logit(oof[("Ensemble", 0)])[dev_idx]
    y_oof, y_te = Y[dev_idx], Y[test_idx]
    cal_rows, cal_objs = [], {}
    for cname, C in CALIBRATORS.items():
        objs = [C().fit(z_oof[:, k], y_oof[:, k]) for k in range(4)]
        cal_objs[cname] = objs
        P = np.column_stack([objs[k].predict(z_te[:, k])[0] for k in range(4)])
        for k, h in enumerate(HEADS):
            bs = boot_scalar(brier_skill, y_te[:, k], P[:, k], lots[test_idx], n_boot // 2, 1)
            ec = boot_scalar(lambda a, b: adaptive_ece(b, a), y_te[:, k], P[:, k], lots[test_idx], n_boot // 2, 2)
            slope, citl = calibration_slope_intercept(P[:, k], y_te[:, k])
            cal_rows.append({"calibrator": cname, "head": h, "brier_skill": bs[0], "brier_skill_lo": bs[1], "brier_skill_hi": bs[2], "ece": ec[0], "ece_lo": ec[1], "ece_hi": ec[2],
                             "log_loss": log_loss_np(y_te[:, k], P[:, k]), "cal_slope": slope, "cal_in_large": citl, "prevalence_test": float(y_te[:, k].mean()), "is_synthetic": True})
    cal_df_out = pd.DataFrame(cal_rows)
    macro = cal_df_out.groupby("calibrator")[["brier_skill", "ece", "log_loss"]].mean().reset_index().assign(head="MACRO")
    pd.concat([cal_df_out, macro], ignore_index=True).to_csv(ledger_u.pres_dir / "calibration_comparison.csv", index=False)
    best_cal = "venn_abers"
    cal_va = cal_objs[best_cal]
    Pte = np.column_stack([cal_va[k].predict(z_te[:, k])[0] for k in range(4)])
    Poof = np.column_stack([cal_va[k].predict(z_oof[:, k])[0] for k in range(4)])
    print("[02b] calibration compared", flush=True)

    # ------------------ conformal risk control triage + risk-binned LAC sets ------------------
    triage_rows = []
    triage = RiskControlledTriage(alpha_fnr=0.30).fit(Poof, y_oof, tuple(HEADS))
    for r in triage.evaluate(Pte, y_te):
        triage_rows.append({"mode": "CRC_fnr<=0.30", **r})
    triage20 = RiskControlledTriage(alpha_fnr=0.20).fit(Poof, y_oof, tuple(HEADS))
    for r in triage20.evaluate(Pte, y_te):
        triage_rows.append({"mode": "CRC_fnr<=0.20", **r})
    tri_b = RiskControlledTriage(budget=0.15).fit(Poof, y_oof, tuple(HEADS))
    for r in tri_b.evaluate(Pte, y_te):
        triage_rows.append({"mode": "review_budget_15pct_per_head", **r})
    # legacy v1 design for contrast
    mond = HierarchicalMondrianConformal(alpha=0.10, min_cell_size=30).fit(Poof, y_oof, df.iloc[dev_idx]["style_id"].to_numpy())
    cp_leg = mond.evaluate_coverage(Pte, y_te, df.iloc[test_idx]["style_id"].to_numpy())
    # bootstrap CI on FNR for the primary rule
    any_flag = np.column_stack([Pte[:, k] >= triage.thresholds[k] for k in range(4)]).any(axis=1)
    tri_df = pd.DataFrame(triage_rows)
    tri_df.to_csv(ledger_u.pres_dir / "triage_conformal_risk_control.csv", index=False)
    rev_any = float(any_flag.mean())
    lac = RiskBinnedLAC(alpha=0.10, n_bins=5).fit(Poof, y_oof)
    lac_df = pd.DataFrame(lac.evaluate(Pte, y_te, HEADS))
    lac_df.insert(0, "design", "risk_binned_LAC")
    leg_row = {"design": "legacy_class_conditional_mondrian(v1)", **{k: v for k, v in cp_leg.items()}}
    lac_df.to_csv(ledger_u.pres_dir / "conformal_sets_per_task.csv", index=False)
    pd.DataFrame([leg_row]).to_csv(ledger_u.pres_dir / "conformal_legacy_design_contrast.csv", index=False)
    # review-rate vs FNR curves (selective triage) + ranked AURC per head
    aurc_rows = []
    for k, h in enumerate(HEADS):
        fr, miss, a = aurc_ranked(Pte[:, k], y_te[:, k])
        rng_ = np.random.default_rng(0)
        fr_r, miss_r, a_r = aurc_ranked(rng_.random(len(y_te)), y_te[:, k])
        aurc_rows.append({"head": h, "aurc_triage_ranked": a, "aurc_random_review": a_r, "gain_vs_random": a_r - a})
    pd.DataFrame(aurc_rows).to_csv(ledger_u.pres_dir / "triage_aurc_ranked.csv", index=False)

    # any-defect view
    p_any_te = 1 - np.prod(1 - Pte, axis=1)
    yan = df.iloc[test_idx]["y_any_defect"].to_numpy()
    anyrow = {"any_defect_ap": float(average_precision_score(yan, p_any_te)), "any_defect_prevalence": float(yan.mean()), "any_defect_brier_skill": brier_skill(yan, p_any_te),
              "any_defect_cal_slope": calibration_slope_intercept(p_any_te, yan)[0], "any_head_review_rate_CRC030": rev_any,
              "any_head_FNR_CRC030": float(1 - any_flag[yan == 1].mean())}
    pd.DataFrame([anyrow]).to_csv(ledger_u.pres_dir / "any_defect_view.csv", index=False)

    # ------------------ CQR per target (lot-disjoint calibration lots) ------------------
    q_cal = prep.inverse_cont_targets(o_cal["quantiles_mean"])
    q_te = prep.inverse_cont_targets(o_te["quantiles_mean"])
    yc_cal = cal_df[list(STAGE1_CONTINUOUS_TARGETS)].to_numpy(dtype=np.float32)
    yc_te = te_df[list(STAGE1_CONTINUOUS_TARGETS)].to_numpy(dtype=np.float32)
    cqr = CQRIntervalCalibrator(alpha=0.10).fit(q_cal[:, :, 0], q_cal[:, :, 2], yc_cal)
    lo, hi = cqr.predict_intervals(q_te[:, :, 0], q_te[:, :, 2])
    cqr_rows = []
    for c, tname in enumerate(STAGE1_CONTINUOUS_TARGETS):
        cov = (yc_te[:, c] >= lo[:, c]) & (yc_te[:, c] <= hi[:, c])
        wd = hi[:, c] - lo[:, c]
        by_w = {w: float(cov[(te_df["fabric_weave"] == w).to_numpy()].mean()) for w in te_df["fabric_weave"].unique() if (te_df["fabric_weave"] == w).sum() > 30}
        cqr_rows.append({"target": tname, "unit": "N" if c == 0 else "fraction", "coverage": float(cov.mean()), "target_coverage": 0.90, "mean_width": float(wd.mean()),
                         "median_width": float(np.median(wd)), "mae_median_pred": float(np.abs(yc_te[:, c] - q_te[:, c, 1]).mean()), "min_weave_coverage": min(by_w.values()),
                         "coverage_by_weave": json.dumps({k: round(v, 3) for k, v in by_w.items()}), "cqr_margin": float(cqr.q_adjustments[c])})
    pd.DataFrame(cqr_rows).to_csv(ledger_u.pres_dir / "cqr_per_target.csv", index=False)

    # legacy-compatible aggregate table (per-task rows now carry REAL per-task numbers)
    legacy_rows = []
    for k, h in enumerate(HEADS):
        r = lac_df.iloc[k]
        legacy_rows.append({"stage": "venn_abers_ensemble", "task": f"y_{h}", "brier": float(np.mean((Pte[:, k] - y_te[:, k]) ** 2)),
                            "adaptive_ece": float(adaptive_ece(Pte[:, k], y_te[:, k])), "brier_skill": brier_skill(y_te[:, k], Pte[:, k]),
                            "marginal_coverage": r["coverage"], "positive_class_coverage": r["coverage_pos"], "avg_set_size": r["mean_set_size"],
                            "abstention_rate": float(tri_df[(tri_df["mode"] == "CRC_fnr<=0.30")].iloc[k]["review_rate"]),
                            "abstention_definition": "CRC review rate (FNR<=0.30)"})
    pd.DataFrame(legacy_rows).to_csv(ledger_u.pres_dir / "calibration_conformal_metrics.csv", index=False)

    # figures
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for k, h in enumerate(HEADS):
        ax = axes[k]
        ax.plot([0, 0.6], [0, 0.6], "k--", lw=0.8)
        for cname, col in (("none", "tab:red"), ("temperature", "tab:orange"), ("venn_abers", "tab:blue")):
            pk = np.column_stack([cal_objs[cname][j].predict(z_te[:, j])[0] for j in range(4)])[:, k]
            q = np.quantile(pk, np.linspace(0, 1, 9))
            b = np.clip(np.searchsorted(q[1:-1], pk, side="right"), 0, 7)
            ax.plot([pk[b == i].mean() for i in range(8)], [y_te[b == i, k].mean() for i in range(8)], "o-", color=col, label=cname, ms=3)
        ax.set_title(h, fontsize=9)
        ax.set_xlabel("predicted")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("observed freq (final test)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Reliability by calibrator (equal-mass bins); synthetic data", fontsize=10)
    fig.tight_layout()
    fig.savefig(ledger_u.pres_dir / "reliability_diagrams.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for k, h in enumerate(HEADS):
        fr, miss, a = aurc_ranked(Pte[:, k], y_te[:, k])
        ax.plot(fr, miss, label=f"{h} (AURC {a:.3f})")
    ax.plot([0, 1], [1, 0], "k:", label="random review")
    ax.set_xlabel("fraction of garments sent to review (highest risk first)")
    ax.set_ylabel("share of true defects NOT reviewed (FNR)")
    ax.set_title("Triage curves (final test, synthetic)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(ledger_u.pres_dir / "risk_coverage_aurc.png", dpi=200)
    plt.close(fig)
    order = np.argsort(yc_te[:80, 0])
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    xs = np.arange(len(order))
    ax.fill_between(xs, lo[:80, 0][order], hi[:80, 0][order], alpha=0.3, label="90% CQR interval")
    ax.plot(xs, q_te[:80, 0, 1][order], label="median")
    ax.scatter(xs, yc_te[:80, 0][order], s=10, c="crimson", label="actual")
    ax.set_xlabel("sorted test garment")
    ax.set_ylabel("seam strength (N)")
    ax.legend(fontsize=8)
    ax.set_title("CQR seam-strength intervals")
    fig.tight_layout()
    fig.savefig(ledger_u.pres_dir / "cqr_interval_bands.png", dpi=200)
    plt.close(fig)
    print("[02b] UQ done", flush=True)

    # ------------------ OOD / process fault ------------------
    train_df = df.iloc[fit_pool].reset_index(drop=True)  # NO label filtering
    ood = ProcessContextOOD(device=device, epochs=60, seed=3).fit(train_df, cal_df, ledger=ledger_o)
    res_te = ood.predict_ood(te_df)
    f_te = te_df["is_injected_fault"].astype(int).to_numpy()

    def op_metrics(score: np.ndarray, y: np.ndarray) -> dict[str, float]:
        fpr, tpr, _ = roc_curve(y, score)
        return {"auroc": float(roc_auc_score(y, score)), "auprc": float(average_precision_score(y, score)),
                "fpr_at_95tpr": float(fpr[np.searchsorted(tpr, 0.95)]), "tpr_at_5pct_fpr": float(np.interp(0.05, fpr, tpr))}

    comp = ood.component_scores(te_df)
    flat_tr = flat_matrix(train_df, False).fillna(0).to_numpy()
    iso = IsolationForest(n_estimators=300, random_state=0).fit(flat_tr)
    ood_rows = [{"detector": "ProcessContextOOD(fused)", **op_metrics(res_te["ood_score"], f_te), "flag_rate_alpha05": float(res_te["is_ood"].mean())}]
    for k in ("res_maha", "ecod", "vae_recon"):
        ood_rows.append({"detector": f"component:{k}", **op_metrics(comp[k], f_te)})
    ood_rows.append({"detector": "IsolationForest(flat, matched inputs)", **op_metrics(-iso.score_samples(flat_mat := flat_matrix(te_df, False).fillna(0).to_numpy()), f_te)})
    for r in ood_rows:
        r.update(trained_with_fault_labels=False, n_faults=int(f_te.sum()), n_test=int(len(f_te)))
    pd.DataFrame(ood_rows).to_csv(ledger_o.pres_dir / "ood_benchmark.csv", index=False)
    pd.DataFrame([{**ood.diagnostics, "note": "v1 had KL~0.003 (posterior collapse); free-bits + beta ramp; settings-only x, context-only c"}]).to_csv(ledger_o.pres_dir / "ood_vae_diagnostics.csv", index=False)

    # honest unseen-style audit: detector re-fitted WITHOUT the held-out styles
    audit = []
    for fd in sp["logo_folds"]:
        held = set(fd["styles"])
        dv = df.iloc[dev_idx]
        keep = ~dv["style_id"].isin(held).to_numpy()
        trn = dv[keep & ~is_cal].reset_index(drop=True)
        cal_ = dv[keep & is_cal].reset_index(drop=True)
        det = ProcessContextOOD(device=device, epochs=30, seed=5).fit(trn, cal_)
        held_df = dv[dv["style_id"].isin(held).to_numpy()].reset_index(drop=True)
        vc = trn["style_id"].value_counts()
        trained_styles = set(vc[vc >= 200].index)  # well-represented styles only; styles with <200 training rows (late-introduced) are reported separately
        seen_te = te_df[te_df["style_id"].isin(trained_styles)].reset_index(drop=True)
        late_te = te_df[~te_df["style_id"].isin(trained_styles)].reset_index(drop=True)
        rh, rs = det.predict_ood(held_df), det.predict_ood(seen_te)
        both = np.r_[rh["context_score"], rs["context_score"]]
        lab = np.r_[np.ones(len(held_df)), np.zeros(len(seen_te))]
        audit.append({"held_out_styles": "+".join(sorted(held)), "n_held_rows": len(held_df),
                      "unfamiliar_rate_heldout": float((rh["context_pvalue"] < 0.05).mean()), "false_alarm_rate_seen_test": float((rs["context_pvalue"] < 0.05).mean()),
                      "n_seen_test": len(seen_te), "n_sparse_or_untrained_styles_in_test": len(late_te), "unfamiliar_rate_sparse_or_untrained_styles_test": float((det.predict_ood(late_te)["context_pvalue"] < 0.05).mean()) if len(late_te) else float("nan"),
                      "process_flag_rate_heldout": float(rh["is_ood"].mean()), "process_flag_rate_seen": float(rs["is_ood"].mean()),
                      "context_auroc_heldout_vs_seen": float(roc_auc_score(lab, both)), "detector_fitted_without_heldout_styles": True})
    aud = pd.DataFrame(audit)
    aud.loc[len(aud)] = {"held_out_styles": "MEAN", **{c: float(aud[c].mean()) for c in aud.columns if c not in ("held_out_styles", "detector_fitted_without_heldout_styles")}, "detector_fitted_without_heldout_styles": True}
    aud.to_csv(ledger_o.pres_dir / "ood_unseen_style_audit.csv", index=False)
    ledger_o.save_loss_history("phase2_cvae")
    ledger_o.plot_loss_curves("cvae_loss_curves.png", "Process CVAE (free-bits, beta ramp)")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.hist(res_te["ood_pvalue"][f_te == 0], bins=25, density=True, alpha=0.6, label="normal runs")
    ax.hist(res_te["ood_pvalue"][f_te == 1], bins=25, density=True, alpha=0.7, label="injected process faults")
    ax.axvline(0.05, color="k", ls="--")
    ax.set_xlabel("conformal OOD p-value")
    ax.legend()
    ax.set_title("Process-fault p-values (final test, synthetic faults)")
    fig.tight_layout()
    fig.savefig(ledger_o.pres_dir / "ood_pvalue_distributions.png", dpi=200)
    plt.close(fig)
    print("[02b] OOD done", flush=True)

    # ------------------ bundle ------------------
    temps = fit_temperature_scaling(z_oof, y_oof)
    prevalence = {t: float(df.iloc[dev_idx][t].mean()) for t in STAGE1_DEFECT_TARGETS}
    ood.vae.cpu()
    ood.device = "cpu"
    bundle = {
        "prep": prep, "temps": temps, "mondrian": mond, "cqr": cqr, "ood_suite": ood,           # legacy keys (stable)
        "calibrators": cal_va, "triage": triage, "triage_budget15": tri_b, "lac": lac, "components": components, "tabm_cfg": t_cfg,
        "prevalence": prevalence, "model_name": "Ensemble(CatBoost+LightGBM+LR_eng+TabM)", "bundle_version": 2, "calibration_method": best_cal,
        "dev_style_ids": sorted(df.iloc[dev_idx]["style_id"].unique().tolist()),
        "notes": "synthetic-only; calibrators fit on lot-grouped OOF logits of the dev set; CQR/OOD calibrated on lot-disjoint lots",
    }
    (ROOT_DIR / "artifacts" / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.save(tabm.state_dict(), ROOT_DIR / "artifacts" / "checkpoints" / "tabm_temporal.pt")
    pickle.dump(bundle, open(ROOT_DIR / "artifacts" / "checkpoints" / "tabular_bundle.pkl", "wb"))
    ledger_u.update_master_ledger("phase2_uncertainty", {"calibration": best_cal, "triage_crc030": tri_df[tri_df["mode"] == "CRC_fnr<=0.30"].to_dict("records"), "cqr": cqr_rows, "any_defect": anyrow})
    ledger_o.update_master_ledger("phase2_ood", {"ood_rows": ood_rows, "vae": ood.diagnostics})
    print(f"[02b Complete] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
