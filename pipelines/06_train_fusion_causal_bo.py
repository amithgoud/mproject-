"""Phase 4C + 5: cross-fitted stage-gated fusion (availability-aware eval), DML dose-response vs ORACLE, SHAP, calibrated
sparse recourse vs oracle, constrained BO vs Sobol/random with oracle regret (>=10 seeds). All data synthetic."""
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
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fusion.modalities import telemetry_oof, vision_oof
from src.fusion.stage_gated_stacker import OffsetLogitFusion, StageGatedStackerTrainer
from src.optimization.botorch_opt import benchmark_garment
from src.optimization.causal_dml import estimate_dml_dose_response
from src.optimization.recourse import find_recourse
from src.optimization.xai_dice import compute_grouped_shap_importance
from src.schemas.data_contracts import OEMLimitValidator, STAGE1_DEFECT_TARGETS
from src.tabular.features import gbdt_frame
from src.tabular.generator_v2 import generate_stage1_v2, load_meta, oracle_feature_probs
from src.tabular.scoring import TabularScorer
from src.telemetry.preprocessing import extract_seam_tensors
from src.tracking.ledger import ExperimentLedger
from src.utils.config import ROOT_DIR, get_device, load_all_configs, set_global_seed
from src.utils.stats import group_bootstrap, macro_pr_auc, paired_group_bootstrap

HEADS = [t.replace("y_", "") for t in STAGE1_DEFECT_TARGETS]
CACHE = ROOT_DIR / "artifacts" / "cache"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main() -> None:
    t0 = time.time()
    cfgs = load_all_configs()
    set_global_seed(int(cfgs["base"]["project"]["seed"]))
    device = get_device(True)
    cbo = cfgs["causal_bo"]["causal_bo"]
    n_boot = int(cfgs["base"]["benchmark"]["n_boot"])
    df = pd.read_parquet(ROOT_DIR / "data" / "synthetic" / "stage1_process.parquet")
    orc = pd.read_parquet(ROOT_DIR / "data" / "synthetic" / "stage1_oracle.parquet")
    meta = load_meta()
    sp = json.loads((ROOT_DIR / "data" / "processed" / "stage1_splits.json").read_text())
    dev_idx, test_idx = np.array(sp["dev_idx"]), np.array(sp["final_test_idx"])
    N = len(df)
    Y = df[list(STAGE1_DEFECT_TARGETS)].to_numpy(dtype=int)
    lots = df["lot_id"].to_numpy()
    rec2i = {r: i for i, r in enumerate(df["record_id"])}
    is_dev = np.zeros(N, dtype=bool)
    is_dev[dev_idx] = True
    scorer = TabularScorer.from_disk(device)
    ledger = ExperimentLedger("phase5_causal_bo", "07_causal_bo")
    oem = OEMLimitValidator()

    # ---------------- stage-1 inputs (OOF on dev, production model on test) ----------------
    oof = pickle.load(open(CACHE / "oof_cv.pkl", "rb"))
    z_raw = np.zeros((N, 4))
    z_raw[dev_idx] = logit(oof[("Ensemble", 0)][dev_idx])
    cal = scorer.calibrators
    P1 = np.zeros((N, 4))
    for k in range(4):
        P1[dev_idx, k] = cal[k].predict(z_raw[dev_idx, k])[0]
    s_te = scorer.predict(df.iloc[test_idx].reset_index(drop=True))
    P1[test_idx] = s_te["prob"]
    Z1 = logit(P1)

    # ---------------- modalities (cross-fitted) ----------------
    tel = pd.read_parquet(ROOT_DIR / "data" / "synthetic" / "stage2_telemetry.parquet")
    Xraw, y_seam, y_stitch, seam_ids, _ = extract_seam_tensors(tel, 86)
    seam_rec = tel.groupby("seam_id")["record_id"].first().to_dict()
    tel_rec_idx = np.array([rec2i[seam_rec[s]] for s in seam_ids])
    tel_dev = is_dev[tel_rec_idx]
    Y5 = np.column_stack([Y[tel_rec_idx], y_seam]).astype(np.float32)
    tel_cache = CACHE / "fusion_tel.pkl"
    if tel_cache.exists():
        tel_logits_all, tcn_model_state = pickle.load(open(tel_cache, "rb"))
    else:
        tel_logits_all, m_final, norm_final = telemetry_oof(Xraw, Y5, lots[tel_rec_idx], tel_dev, device)
        tcn_model_state = None
        pickle.dump((tel_logits_all, tcn_model_state), open(tel_cache, "wb"))
        torch.save(m_final.state_dict(), ROOT_DIR / "artifacts" / "checkpoints" / "telemetry_fusion_head.pt")
        pickle.dump(norm_final, open(ROOT_DIR / "artifacts" / "checkpoints" / "telemetry_fusion_norm.pkl", "wb"))
        # early-warning curve (causal TCN on prefixes of held-out test seams)
        from src.fusion.modalities import TelemetryMultiHead, tel_logits as _tl
        te_sel = np.where(~tel_dev)[0]
        ew = []
        for L in (15, 20, 30, 45, 60, 86):
            pr = _tl(m_final, norm_final.transform(Xraw[te_sel])[:, :L, :], device)[:, 4]
            ew.append({"prefix_stitches": L, "auroc_seam_anomaly": float(roc_auc_score(y_seam[te_sel], pr)), "pr_auc": float(average_precision_score(y_seam[te_sel], pr)), "n_seams": len(te_sel),
                       "prevalence": float(y_seam[te_sel].mean()), "is_synthetic": True})
        ledger.save_table(pd.DataFrame(ew), "telemetry_early_warning.csv")
    vis = pd.read_parquet(ROOT_DIR / "data" / "synthetic" / "stage3_vision_manifest.parquet")
    vis_rec_idx = np.array([rec2i[r] for r in vis["record_id"]])
    vis_dev = is_dev[vis_rec_idx]
    vis_cache = CACHE / "fusion_vis.pkl"
    if vis_cache.exists():
        vis_lp = pickle.load(open(vis_cache, "rb"))
    else:
        vis_lp, vnet = vision_oof(vis, vis_dev, device)
        pickle.dump(vis_lp, open(vis_cache, "wb"))
    print(f"[06] modality OOF ready ({time.time() - t0:.0f}s)", flush=True)

    F2 = np.zeros((N, 5), np.float32)
    A2 = np.zeros(N, np.float32)
    F3 = np.zeros((N, 5), np.float32)
    A3 = np.zeros(N, np.float32)
    F2[tel_rec_idx], A2[tel_rec_idx] = tel_logits_all, 1.0
    F3[vis_rec_idx], A3[vis_rec_idx] = vis_lp, 1.0

    # ---------------- fit fusion on dev (cross-fitted inputs) ----------------
    fus = OffsetLogitFusion(l2=3.0).fit(Z1[dev_idx], Y[dev_idx], F2[dev_idx], A2[dev_idx], F3[dev_idx], A3[dev_idx])
    gate = StageGatedStackerTrainer(device=device).fit(Z1[dev_idx], F2[dev_idx], F3[dev_idx], A2[dev_idx], A3[dev_idx], Y[dev_idx])
    ti = test_idx
    subsets = {"all_test_rows(masked)": np.ones(len(ti), bool), "rows_with_telemetry": A2[ti] > 0, "rows_with_image": A3[ti] > 0,
               "rows_with_both": (A2[ti] > 0) & (A3[ti] > 0), "rows_with_neither": (A2[ti] == 0) & (A3[ti] == 0)}
    P_full = orc.set_index("record_id").loc[df["record_id"].to_numpy()][[f"p_true_{h}" for h in ("skipped_stitch", "open_seam", "fabric_damage", "uneven_stitching")]].to_numpy()
    modes = {
        "Mode1_stage1_only": P1[ti],
        "Mode2_stage1+telemetry(OffsetLogit)": fus.predict_probs(Z1[ti], F2[ti], A2[ti], F3[ti], A3[ti], use2=True, use3=False),
        "Mode3_full(OffsetLogit)": fus.predict_probs(Z1[ti], F2[ti], A2[ti], F3[ti], A3[ti]),
        "Mode3_full(neural_gate)": gate.predict_probs(Z1[ti], F2[ti], F3[ti], A2[ti], A3[ti]),
    }
    # v1-bug reproduction: masks forced to 1 on rows WITHOUT the modality (features are zero-filled)
    modes["V1_BUG_neural_gate_masks_all_ones"] = gate.predict_probs(Z1[ti], F2[ti], F3[ti], np.ones(len(ti)), np.ones(len(ti)))
    rows, pair = [], []
    for sname, msk in subsets.items():
        yy, ll = Y[ti][msk], lots[ti][msk]
        if msk.sum() < 40 or yy.sum(0).min() < 2:
            rows.append({"subset": sname, "n_rows": int(msk.sum()), "note": "too few positives for a metric"})
            continue
        base_p = modes["Mode1_stage1_only"][msk]
        for mname, P in modes.items():
            bs = group_bootstrap(yy, P[msk], ll, macro_pr_auc, n_boot // 2, 1)
            d = paired_group_bootstrap(yy, P[msk], base_p, ll, macro_pr_auc, n_boot // 2, 2) if mname != "Mode1_stage1_only" else None
            per_head = [float(average_precision_score(yy[:, k], P[msk][:, k])) for k in range(4)]
            rows.append({"subset": sname, "mode": mname, "n_rows": int(msk.sum()), "n_pos_per_head": yy.sum(0).tolist(), "macro_pr_auc": bs["est"], "pr_auc_lo": bs["lo"], "pr_auc_hi": bs["hi"],
                         "per_head_pr_auc": [round(v, 4) for v in per_head], "diff_vs_mode1": None if d is None else d["diff"],
                         "diff_ci": None if d is None else [d["lo"], d["hi"]], "p_better_than_mode1": None if d is None else d["p_gt0"], "significant_95": None if d is None else d["sig"], "is_synthetic": True})
        bs = group_bootstrap(yy, P_full[ti][msk] * (1 - meta["label_miss_rate"]) + (1 - P_full[ti][msk]) * meta["label_false_alarm"], ll, macro_pr_auc, n_boot // 2, 3)
        rows.append({"subset": sname, "mode": "ORACLE_full_latent(not attainable)", "n_rows": int(msk.sum()), "macro_pr_auc": bs["est"], "pr_auc_lo": bs["lo"], "pr_auc_hi": bs["hi"], "is_synthetic": True})
    fus_df = pd.DataFrame(rows)
    ledger.save_table(fus_df, "fusion_modes_eval.csv")
    # per-modality usefulness diagnostics (telemetry anomaly label AUROC / vision accuracy on test)
    diag = {"telemetry_seams_total": int(len(tel_rec_idx)), "telemetry_test_seams": int((~tel_dev).sum()),
            "tel_anomaly_auroc_test_oof_final_model": float(roc_auc_score(y_seam[~tel_dev], tel_logits_all[~tel_dev, 4])),
            "vision_images_total": int(len(vis)), "vision_test_images": int((~vis_dev).sum()),
            "vision_defect_auroc_test": float(roc_auc_score((vis["class_id"].to_numpy()[~vis_dev] > 0), 1 - np.exp(vis_lp[~vis_dev, 0]))),
            "note": "SYNTHETIC modalities; numbers show simulator behaviour, not field evidence"}
    ledger.save_json(diag, "fusion_modality_diagnostics.json")
    print(f"[06] fusion done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- DML vs oracle ----------------
    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    dml_A, edge_map = estimate_dml_dose_response(dev_df, orc, adjust_shift=True, n_boot=30, seed=0)
    dml_B, _ = estimate_dml_dose_response(dev_df, orc, adjust_shift=False, n_boot=0, seed=0)
    dml_all = pd.concat([dml_A.assign(spec="A_adjust_operator_shift(cluster bootstrap CI)"), dml_B.assign(spec="B_omit_operator_shift(analytic CI)")], ignore_index=True)
    ledger.save_table(dml_all, "dml_causal_audit.csv")
    # replicates over independent worlds for bias / coverage of the analytic CI
    rep = []
    for sd in (101, 102, 103, 104):
        d_, o_, _ = generate_stage1_v2(6000, sd, float(cfgs["base"]["generator"]["signal_scale"]), out_dir=CACHE / f"dml_rep_{sd}", write=True)
        r_, _ = estimate_dml_dose_response(d_, o_, adjust_shift=True, n_boot=0, seed=sd)
        rep.append(r_.assign(world_seed=sd))
    rep_df = pd.concat(rep, ignore_index=True)
    summ = rep_df.groupby("treatment").agg(mean_est=("dml_effect_on_p_any", "mean"), mean_oracle=("oracle_effect", "mean"), mean_bias=("bias", "mean"),
                                          rmse=("bias", lambda x: float(np.sqrt(np.mean(np.square(x))))), sign_acc=("sign_correct", "mean"), analytic_ci_coverage=("covers_oracle", "mean"),
                                          validated_rate=("validated_for_scm", "mean")).reset_index()
    ledger.save_table(rep_df, "dml_replicates_by_world.csv")
    ledger.save_table(summ, "dml_replicate_summary.csv")
    print(f"[06] DML done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- SHAP (LightGBM component) ----------------
    lgb_models = scorer.components["LightGBM_tuned"]
    shap_df, _ = compute_grouped_shap_importance(lgb_models[0], gbdt_frame(dev_df.iloc[:600], True), max_samples=600)
    ledger.save_table(shap_df, "shap_grouped_importance.csv")

    # ---------------- recourse vs oracle ----------------
    def oracle_any(d: pd.DataFrame) -> np.ndarray:
        return oracle_feature_probs(d, meta, n_draws=48, seed=7, oracle=orc)["p_feat_any"].to_numpy()

    te_df = df.iloc[test_idx].reset_index(drop=True)
    risk_te = 1 - np.prod(1 - s_te["prob"], axis=1)
    # 30 garments sampled uniformly from the top-10% predicted-risk decile (realistic flagged garments, not just the extreme tail
    # which is dominated by badly worn needles that a needle swap trivially fixes)
    top_dec = np.where(risk_te >= np.quantile(risk_te, 0.90))[0]
    garments = [int(i) for i in np.random.default_rng(0).choice(top_dec, 30, replace=False)]
    rec_rows = []
    rng = np.random.default_rng(0)
    for gi, i in enumerate(garments):
        row = te_df.iloc[i]
        # fill sensor NaNs so oracle un-masking is not needed for baseline and candidates
        r = find_recourse(row, scorer, oem, max_changes=3, n_candidates=1, seed=gi, ood_suite=scorer.bundle.get("ood_suite"))
        if not r["best"]:
            continue
        b = r["best"]
        base_df = pd.DataFrame([row.to_dict()])
        cand_df = pd.DataFrame([b["proposed_row"]])
        # naive baselines: needle replacement only; random feasible 3-lever change
        nr = dict(row.to_dict())
        nr["needle_hours_used"] = 0.0
        # robustness across model components (min reduction over members)
        comp = {}
        sb, sa = scorer.predict(base_df), scorer.predict(cand_df)
        for nm in sb["component_probs"]:
            comp[nm] = float((1 - np.prod(1 - sb["component_probs"][nm], axis=1))[0] - (1 - np.prod(1 - sa["component_probs"][nm], axis=1))[0])
        o_b, o_a, o_n = oracle_any(base_df)[0], oracle_any(cand_df)[0], oracle_any(pd.DataFrame([nr]))[0]
        rec_rows.append({"record_id": row["record_id"], "pred_risk_before": b["risk_before"], "pred_risk_after": b["risk_after"], "pred_risk_after_upper": b["risk_after_upper"],
                         "oracle_risk_before": float(o_b), "oracle_risk_after": float(o_a), "oracle_reduction": float(o_b - o_a), "oracle_reduction_needle_only": float(o_b - o_n),
                         "min_component_pred_reduction": min(comp.values()), "sparsity": b["sparsity"], "needle_replacement": b["needle_replacement"],
                         "n_machine_setting_changes": b["sparsity"] - int(b["needle_replacement"]), "oem_valid": b["oem_valid"], "plausible": b["plausible"],
                         "oracle_valid_reduction_ge_0.01": bool(o_b - o_a >= 0.01), "changes": json.dumps(b["changes"], default=str)})
    rec_df = pd.DataFrame(rec_rows)
    ledger.save_table(rec_df, "xai_counterfactual_eval.csv")
    rec_sum = {"n_garments": int(len(rec_df)), "oem_violation_rate": float(1 - rec_df["oem_valid"].mean()), "mean_sparsity": float(rec_df["sparsity"].mean()),
               "max_sparsity": int(rec_df["sparsity"].max()), "mean_pred_reduction": float((rec_df["pred_risk_before"] - rec_df["pred_risk_after"]).mean()),
               "mean_oracle_reduction": float(rec_df["oracle_reduction"].mean()), "oracle_valid_rate_ge_0.01": float(rec_df["oracle_valid_reduction_ge_0.01"].mean()),
               "mean_oracle_reduction_needle_only": float(rec_df["oracle_reduction_needle_only"].mean()), "share_with_needle_replacement": float(rec_df["needle_replacement"].mean()),
               "share_plausible": float(rec_df["plausible"].mean()), "mean_oracle_risk_before": float(rec_df["oracle_risk_before"].mean()),
               "mean_oracle_risk_after": float(rec_df["oracle_risk_after"].mean())}
    ledger.save_json(rec_sum, "recourse_summary.json")
    print(f"[06] recourse done ({time.time() - t0:.0f}s) {rec_sum}", flush=True)

    # ---------------- BO benchmark ----------------
    bo_rows = []
    n_seeds = 10
    for sd in range(n_seeds):
        g = te_df.iloc[garments[sd % len(garments)]]
        bo_rows += benchmark_garment(g, scorer, oem, oracle_any, seed=sd, tau=float(cbo["botorch"]["risk_threshold_tau"]), n_initial=12, n_iters=6, q=2,
                                     num_restarts=int(min(6, cbo["botorch"]["num_restarts"])), raw_samples=256)
        print(f"[06] BO seed {sd} done ({time.time() - t0:.0f}s)", flush=True)
    bo_df = pd.DataFrame(bo_rows)
    ledger.save_table(bo_df, "bo_benchmark_runs.csv")
    agg = bo_df.groupby("method").agg(oracle_regret_mean=("oracle_regret", "mean"), oracle_regret_sd=("oracle_regret", "std"), oracle_reduction_mean=("oracle_reduction", "mean"),
                                      picked_oracle_risk=("picked_oracle_risk", "mean"), feasible_rate=("feasible_rate", "mean"), oem_violation_rate=("oem_violation_rate", "mean"),
                                      hv_surrogate=("hypervolume_surrogate", "mean"), n_runs=("seed", "count")).reset_index()
    pv = bo_df.pivot(index="seed", columns="method", values="oracle_regret")
    prs = []
    for other in ("Sobol", "Random"):
        d = (pv[other] - pv["BO_qLogNEHVI"]).to_numpy()  # >0 => BO better
        bs = np.random.default_rng(0).choice(d, (4000, len(d))).mean(1)
        prs.append({"comparison": f"regret({other}) - regret(BO)", "mean_diff": float(d.mean()), "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)), "bo_wins": int((d > 0).sum()), "n": int(len(d))})
    ledger.save_table(agg, "bo_optimization_benchmark.csv")
    ledger.save_table(pd.DataFrame(prs), "bo_paired_vs_baselines.csv")

    # figures
    top = shap_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh(top["feature"], top["mean_abs_shap"], color=["#1f77b4" if g == "machine_controllable" else ("#ff7f0e" if g == "needle_condition" else "#2ca02c") for g in top["group"]])
    ax.set_title("Grouped SHAP (LightGBM component, skipped-stitch head)")
    fig.tight_layout()
    fig.savefig(ledger.pres_dir / "shap_beeswarm_waterfall.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4))
    d = dml_A.copy()
    y = np.arange(len(d))
    ax.errorbar(d["dml_effect_on_p_any"], y + 0.1, xerr=[d["dml_effect_on_p_any"] - d["ci_low"], d["ci_high"] - d["dml_effect_on_p_any"]], fmt="o", label="DML (lot-cluster bootstrap 95% CI)")
    ax.scatter(d["oracle_effect"], y - 0.1, marker="D", color="crimson", label="oracle do-effect")
    ax.axvline(0, color="grey", ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(d["treatment"] + " " + d["shift"])
    ax.set_xlabel("effect on P(any defect)")
    ax.legend(fontsize=8)
    ax.set_title("DML dose-response vs oracle (synthetic)")
    fig.tight_layout()
    fig.savefig(ledger.pres_dir / "dml_propensity_overlap.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, g in bo_df.groupby("method"):
        ax.scatter(g["seed"] + {"BO_qLogNEHVI": -0.2, "Sobol": 0, "Random": 0.2}[m], g["oracle_regret"], label=m, s=22)
    ax.set_xlabel("garment / seed")
    ax.set_ylabel("oracle regret (lower better)")
    ax.legend(fontsize=8)
    ax.set_title("BO vs Sobol vs Random (equal budget, oracle regret)")
    fig.tight_layout()
    fig.savefig(ledger.pres_dir / "bo_pareto_convergence.png", dpi=200)
    plt.close(fig)
    ledger.update_master_ledger("phase5_causal_bo", {"recourse": rec_sum, "bo": agg.to_dict("records"), "dml_validated": dml_A[["treatment", "validated_for_scm", "covers_oracle", "bias"]].to_dict("records"),
                                                      "fusion_diag": diag, "edge_map": edge_map})
    (ROOT_DIR / "artifacts" / "checkpoints" / "dml_edge_map.json").write_text(json.dumps(edge_map, indent=2))
    print(f"[06 Complete] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
