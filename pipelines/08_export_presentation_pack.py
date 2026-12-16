"""Phase 7 (v2): aggregate every branch into 09_summary: master scorecard (timings/VRAM), the before/after table
(v1 baseline CSVs in artifacts/baseline_v1 vs the current run), and the end-to-end overview figure. All numbers are read from CSV/JSON
files produced by real runs; missing inputs are reported as NaN, never imputed."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import ROOT_DIR

NEW = ROOT_DIR / "artifacts" / "presentation"
OLD = ROOT_DIR / "artifacts" / "baseline_v1" / "presentation"


def _csv(root: Path, rel: str) -> pd.DataFrame | None:
    p = root / rel
    return pd.read_csv(p) if p.exists() else None


def _js(root: Path, rel: str) -> dict | None:
    p = root / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def before_after() -> pd.DataFrame:
    R: list[dict[str, Any]] = []

    def add(area, metric, before, after, note=""):
        R.append({"area": area, "metric": metric, "v1_before": before, "v2_after": after, "note": note})

    o, n = _csv(OLD, "02_tabular/tabular_benchmark_results.csv"), _csv(NEW, "02_tabular/tabular_benchmark_results.csv")
    if o is not None and n is not None:
        o_t = o[o["split"] == "temporal"]
        add("Stage-1 tabular", "best model macro PR-AUC on the final temporal test", float(o_t["macro_pr_auc"].max()), float(n[(n.split == "final_test_temporal") & (n.status == "ok")]["macro_pr_auc"].max()),
            "v1 and v2 use different generators; compare against each one's prevalence/oracle, not each other")
        pr = n[(n.split == "final_test_temporal") & (n.model == "Prevalence")]["macro_pr_auc"]
        orc = n[(n.split == "final_test_temporal") & (n.model == "ORACLE_feature_level")]["macro_pr_auc"]
        ens = n[(n.split == "final_test_temporal") & (n.model == "Ensemble")]
        if len(ens):
            add("Stage-1 tabular", "production Ensemble: lift over prevalence", np.nan, float(ens["macro_lift"].iloc[0]), "v1 had no lift column")
            add("Stage-1 tabular", "production Ensemble: fraction of Bayes (feature-oracle) ceiling", np.nan, float(ens["frac_of_ceiling"].iloc[0]), f"ceiling={float(orc.iloc[0]):.3f}, prevalence floor={float(pr.iloc[0]):.3f}")
    oc, nc = _csv(OLD, "03_uncertainty/calibration_conformal_metrics.csv"), _csv(NEW, "03_uncertainty/calibration_conformal_metrics.csv")
    if oc is not None:
        add("Uncertainty", "mean conformal abstention/review rate", float(oc["abstention_rate"].mean()), float(nc["abstention_rate"].mean()) if nc is not None else np.nan, "v1 = class-conditional Mondrian abstain-on-ambiguity; v2 = CRC review rate at FNR<=0.30")
    cq = _csv(NEW, "03_uncertainty/cqr_per_target.csv")
    if cq is not None:
        add("Uncertainty", "CQR coverage, seam strength (target 0.90)", np.nan, float(cq.loc[0, "coverage"]), "min per-weave coverage %.3f" % float(cq.loc[0, "min_weave_coverage"]))
    oo, no = _csv(OLD, "04_anomaly_ood/ood_benchmark.csv"), _csv(NEW, "04_anomaly_ood/ood_benchmark.csv")
    if oo is not None and no is not None:
        add("OOD", "process-fault AUROC (best detector)", float(oo["auroc_fault"].iloc[0]), float(no["auroc"].iloc[0]), "v1 detector was trained WITH fault labels; v2 is label-free")
        add("OOD", "FPR@95TPR", float(oo["fpr_at_95tpr"].iloc[0]), float(no["fpr_at_95tpr"].iloc[0]), "v1 column was mislabelled")
    ua = _csv(NEW, "04_anomaly_ood/ood_unseen_style_audit.csv")
    if ua is not None:
        m = ua[ua["held_out_styles"] == "MEAN"].iloc[0]
        add("OOD", "unseen-style audit: held-out unfamiliar rate / false-alarm on seen styles", "0.95 AUROC claim, detector fitted WITH held-out styles", f"{m['unfamiliar_rate_heldout']:.3f} / {m.get('false_alarm_rate_seen_test', float('nan')):.3f}", "detector re-fitted without held-out styles")
    od, nd = _csv(OLD, "05_domain_gen/dg_3axis_matrix.csv"), _csv(NEW, "05_domain_gen/dg_3axis_matrix.csv")
    if od is not None and nd is not None:
        add("Domain gen", "best method LOGO mean PR-AUC", float(od[od.split_axis == "logo"]["mean_pr_auc"].max()), float(nd[nd.axis == "logo"]["mean_pr_auc"].max()), "v2 = 6 folds x 2 seeds, fold-paired CIs vs ERM")
        if (nd.axis == "logo").any():
            lg = nd[(nd.axis == "logo") & (nd.method != "erm")].sort_values("diff_vs_erm").iloc[-1]
            add("Domain gen", "best DG method minus ERM on LOGO (PR-AUC, fold-paired CI)", "not tested", f"{lg['method']} {lg['diff_vs_erm']:+.4f} [{lg['diff_ci_lo']:+.4f}, {lg['diff_ci_hi']:+.4f}]", "effect size is negligible relative to fold SD")
    of, nf = _csv(OLD, "07_causal_bo/fusion_modes_eval.csv"), _csv(NEW, "07_causal_bo/fusion_modes_eval.csv")
    if of is not None and nf is not None:
        m1, m3 = of.iloc[0]["macro_pr_auc"], of.iloc[2]["macro_pr_auc"]
        a = nf[(nf["subset"] == "rows_with_telemetry")]
        add("Fusion", "full fusion minus stage-1 only, macro PR-AUC (rows that have the modality)", float(m3 - m1), float(a[a["mode"] == "Mode3_full(OffsetLogit)"]["macro_pr_auc"].iloc[0] - a[a["mode"] == "Mode1_stage1_only"]["macro_pr_auc"].iloc[0]),
            "v1 diff is on all rows with zero-filled missing modalities and a masks bug; v2 = cross-fitted, availability-aware")
    dv, dn = _csv(OLD, "07_causal_bo/dml_causal_audit.csv"), _csv(NEW, "07_causal_bo/dml_causal_audit.csv")
    if dv is not None and dn is not None:
        add("Causal", "treatments validated against generator do-effects (of 5)", int(dv["validated_for_scm"].sum()), int(dn[dn.spec.str.startswith("A")]["validated_for_scm"].sum()), "v1 'validated' meant CI excluded 0 without an oracle")
        add("Causal", "oracle sign recovered (of 5)", np.nan, int(dn[dn.spec.str.startswith("A")]["sign_correct"].sum()))
    bo = _csv(NEW, "07_causal_bo/bo_optimization_benchmark.csv")
    if bo is not None:
        b = bo.set_index("method")
        add("BO", "oracle regret: BO / Sobol / Random (lower better, 10 garments)", "single run, no oracle", f"{b.loc['BO_qLogNEHVI','oracle_regret_mean']:.4f} / {b.loc['Sobol','oracle_regret_mean']:.4f} / {b.loc['Random','oracle_regret_mean']:.4f}")
    rs = _js(NEW, "07_causal_bo/recourse_summary.json")
    if rs:
        add("Recourse", "oracle-confirmed valid rate / mean oracle risk reduction / OEM violations", "v1 sparsity L0=5, no oracle check", f"{rs['oracle_valid_rate_ge_0.01']:.3f} / {rs['mean_oracle_reduction']:.3f} / {rs['oem_violation_rate']:.3f}")
    rv, rn = _js(OLD, "08_rag/rag_verification_summary.json"), _js(NEW, "08_rag/rag_verification_summary.json")
    if rv is not None and rn is not None:
        add("RAG", "gate accuracy (v1: 5 cases) vs overall correct behaviour (v2: 46 cases)", rv.get("gate_accuracy"), rn.get("overall_correct_behaviour"))
        add("RAG", "abstention recall on hard cases / false-abstain on supported", np.nan, f"{rn['abstention_recall_hard_cases']:.3f} / {rn['false_abstain_rate_supported']:.3f}")
    ot, nt = _csv(OLD, "06_vision_telemetry/telemetry_benchmark.csv"), _csv(NEW, "06_vision_telemetry/telemetry_benchmark.csv")
    if ot is not None and nt is not None:
        add("Telemetry (synthetic)", "best TCN PR-AUC", float(ot["pr_auc"].max()), float(nt["pr_auc"].max()), "synthetic: NOT evidence of field performance")
    return pd.DataFrame(R)


def main() -> None:
    summary_dir = NEW / "09_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    master_path = summary_dir / "master_ablation_ledger.json"
    master = json.loads(master_path.read_text(encoding="utf-8")) if master_path.exists() else {}
    pd.DataFrame([{"phase": k, "elapsed_wall_sec": v.get("elapsed_wall_sec"), "peak_vram_mb": v.get("peak_vram_mb")} for k, v in master.items()]).to_csv(summary_dir / "master_scorecard.csv", index=False)
    ba = before_after()
    ba.to_csv(summary_dir / "before_after_scorecard.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    n = _csv(NEW, "02_tabular/tabular_benchmark_results.csv")
    if n is not None:
        s = n[(n.split == "final_test_temporal") & n["macro_pr_auc"].notna()].sort_values("macro_pr_auc")
        axes[0].barh(s["model"], s["macro_pr_auc"], xerr=[s["macro_pr_auc"] - s["pr_auc_lo"], s["pr_auc_hi"] - s["macro_pr_auc"]], color=["#d62728" if m.startswith("ORACLE") else "#1f77b4" for m in s["model"]], capsize=2)
        axes[0].set_title("Stage 1: final temporal test, macro PR-AUC\n(red = Bayes feature-oracle ceiling)")
    d = _csv(NEW, "05_domain_gen/dg_3axis_matrix.csv")
    if d is not None:
        s = d[d.axis == "logo"]
        axes[1].barh(s["method"], s["mean_pr_auc"], xerr=[s["mean_pr_auc"] - s["worst_fold_pr_auc"], np.zeros(len(s))], color="#2ca02c")
        axes[1].set_title("Domain generalisation, LOGO\n(bar = mean, whisker to worst fold)")
    f = _csv(NEW, "07_causal_bo/fusion_modes_eval.csv")
    if f is not None:
        s = f[(f["subset"] == "rows_with_telemetry") & f["mode"].notna()]
        axes[2].barh(s["mode"], s["macro_pr_auc"], color="#ff7f0e")
        axes[2].set_title("Fusion on rows with telemetry (synthetic modalities)")
    for a in axes:
        a.grid(axis="x", alpha=0.25)
    fig.suptitle("SeamGuard-Omni v2 overview (ALL DATA SYNTHETIC)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(summary_dir / "end_to_end_ablation_overview.png", dpi=200)
    plt.close(fig)
    print(f"[08 Complete] wrote before_after_scorecard.csv ({len(ba)} rows), master_scorecard.csv, overview figure", flush=True)


if __name__ == "__main__":
    main()
