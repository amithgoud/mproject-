"""SeamGuard-Omni inference facade (stable API for the UI layer).

Public functions (signatures are frozen; fields may be ADDED, never renamed):

    load_assets(force_reload=False) -> Assets
    predict_stage1(row_dict, assets=None) -> dict
    recourse(row_dict, assets=None, max_changes=3, n_candidates=3, seed=0) -> dict
    rag_answer(query, row_dict=None, assets=None) -> dict
    list_results() -> dict[str, pandas.DataFrame]
    list_figures() -> dict[str, list[pathlib.Path]]
    get_style_catalog() -> list[dict]

All risks are *calibrated probabilities on synthetic data*. The returned dicts always carry
`"is_synthetic_model": True` and a `"disclaimer"`; UIs must display it next to every risk number.
Nothing here ever writes to a machine.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.schemas.data_contracts import (
    STAGE1_DEFECT_TARGETS,
    STAGE1_FEATURES,
    OEMLimitValidator,
)
from src.utils.config import ROOT_DIR, get_device, load_all_configs

DISCLAIMER = (
    "Model trained and evaluated on SYNTHETIC data (is_synthetic=True). Probabilities are calibrated against the "
    "synthetic generator only; they are NOT validated on factory data. Decision support only; never auto-applies "
    "machine settings."
)
DEFECT_NAMES = [t.replace("y_", "") for t in STAGE1_DEFECT_TARGETS]

_LOCK = threading.Lock()
_ASSETS: "Assets | None" = None


@dataclass
class Assets:
    cfgs: dict[str, Any]
    device: str
    bundle: dict[str, Any]
    scorer: Any
    oem: OEMLimitValidator
    rag: Any = None  # lazy
    meta: dict[str, Any] = field(default_factory=dict)


def load_assets(force_reload: bool = False) -> Assets:
    """Load (once, thread-safe) tabular bundle + TabM + OOD suite. RAG is loaded lazily on first rag_answer()."""
    global _ASSETS
    with _LOCK:
        if _ASSETS is not None and not force_reload:
            return _ASSETS
        from src.tabular.scoring import TabularScorer

        cfgs = load_all_configs()
        device = get_device(True)
        scorer = TabularScorer.from_disk(device)
        b = scorer.bundle
        meta = {
            "calibration": "venn_abers" if b.get("calibrators") is not None else "temperature",
            "triage": "conformal_risk_control" if b.get("triage") is not None else "mondrian_class_conditional(legacy)",
            "model": b.get("model_name", "TabM_k32_PLR"),
            "bundle_version": b.get("bundle_version", 1),
            "n_styles": len(get_style_catalog()),
        }
        _ASSETS = Assets(cfgs=cfgs, device=device, bundle=b, scorer=scorer, oem=OEMLimitValidator(), meta=meta)
        return _ASSETS


def get_style_catalog() -> list[dict[str, Any]]:
    """Style definitions of the synthetic generator (for UI dropdowns)."""
    from src.tabular import data_generator as dg

    cat = getattr(dg, "STYLE_CATALOG_V2", None) or dg.STYLE_CATALOG
    return [dict(s) for s in cat]


def _row_to_df(row: dict[str, Any]) -> pd.DataFrame:
    r = dict(row)
    defaults = {
        "record_id": "LIVE-001", "lot_id": "LIVE-LOT", "garment_id": "LIVE-GAR", "style_id": "LIVE-STYLE",
        "operator_shift": "Shift_B_Standard", "timestamp": pd.Timestamp("2026-12-06"),
        "data_origin": "live_operator_input", "is_synthetic": False,
        "ambient_temp_c": 24.0, "ambient_rh_pct": 55.0,
    }
    for k, v in defaults.items():
        r.setdefault(k, v)
    missing = [c for c in STAGE1_FEATURES if c not in r]
    if missing:
        raise KeyError(f"row_dict is missing Stage-1 features: {missing}")
    return pd.DataFrame([r])


def predict_stage1(row_dict: dict[str, Any], assets: Assets | None = None) -> dict[str, Any]:
    """Stage-1 (pre-sewing) risk assessment for one garment/setup.

    Returns
    -------
    {
      "is_synthetic_model": True, "disclaimer": str,
      "risks": { <defect>: {
            "prob": float,                  # calibrated P(defect)
            "prob_interval": [lo, hi],      # Venn-Abers [p0,p1] (== [p,p] for legacy bundles)
            "prevalence": float,            # training base rate, for lift display
            "lift": float,                  # prob / prevalence
            "conformal_set": list[int],     # subset of {0,1}; may be [0,1] (uninformative) or []
            "epistemic": float,             # component-ensemble disagreement (std of component probabilities, >=0)
            "epistemic_mi": float,          # TabM-ensemble mutual information (>=0, 0 when unavailable)
            "review": bool,                 # triage/abstain flag from conformal risk control
            "review_reason": str,
            "threshold": float|None }},     # operating threshold of the triage rule
      "any_defect_prob": float,             # 1 - prod(1 - p_k)  (independence approx., flagged)
      "review_flag": bool,                  # any head flagged
      "seam_strength": {"median": N, "lo": N, "hi": N, "coverage": 0.9},
      "aql_rate": {"median":..., "lo":..., "hi":..., "coverage": 0.9},
      "ood": {"is_process_fault_anomaly": bool, "is_unfamiliar_style": bool, "ood_pvalue": float,
              "context_pvalue": float, "ood_score": float},
      "oem": {"is_valid": bool, "violations": [str], "profile": str},
      "meta": {...}
    }
    """
    a = assets or load_assets()
    df = _row_to_df(row_dict)
    s = a.scorer.predict(df)
    b = a.bundle
    prev = b.get("prevalence", {})
    out: dict[str, Any] = {"is_synthetic_model": True, "disclaimer": DISCLAIMER, "risks": {}, "meta": dict(a.meta)}

    triage = b.get("triage")
    lac = b.get("lac")
    mondrian = b.get("mondrian")
    if triage is not None:
        review, reasons, thr = triage.decide(s["prob"], s["prob_lo"], s["prob_hi"], df)
    else:  # legacy bundle
        _, ab = mondrian.predict_sets(s["prob"], df["style_id"].to_numpy())
        review, reasons, thr = ab, np.where(ab, "legacy_set_size!=1", ""), np.full(len(DEFECT_NAMES), np.nan)
    if lac is not None:
        sets = lac.predict_sets(s["prob"])
    else:
        sets, _ = mondrian.predict_sets(s["prob"], df["style_id"].to_numpy())

    for k, name in enumerate(DEFECT_NAMES):
        pv = float(prev.get(STAGE1_DEFECT_TARGETS[k], np.nan))
        p = float(s["prob"][0, k])
        out["risks"][name] = {
            "prob": p,
            "prob_interval": [float(s["prob_lo"][0, k]), float(s["prob_hi"][0, k])],
            "prevalence": pv,
            "lift": float(p / pv) if pv and pv > 0 else float("nan"),
            "conformal_set": [int(v) for v in (0, 1) if bool(sets[0, k, v])],
            "epistemic": float(np.asarray(s.get("epistemic_std", s["epistemic_mi"]))[0, k]),
            "epistemic_mi": float(np.asarray(s["epistemic_mi"])[0, k]),
            "review": bool(review[0, k]),
            "review_reason": str(reasons[0, k]) if np.ndim(reasons) == 2 else str(reasons[k]),
            "threshold": (None if np.isnan(float(np.atleast_1d(thr)[k])) else float(np.atleast_1d(thr)[k])),
        }
    p_all = s["prob"][0]
    out["any_defect_prob"] = float(1.0 - np.prod(1.0 - p_all))
    out["review_flag"] = bool(review[0].any())

    cqr = b["cqr"]
    q = s["quantiles_phys"]
    lo, hi = cqr.predict_intervals(q[:, :, 0], q[:, :, 2])
    out["seam_strength"] = {"median": float(q[0, 0, 1]), "lo": float(lo[0, 0]), "hi": float(hi[0, 0]), "coverage": 1.0 - cqr.alpha, "unit": "N"}
    out["aql_rate"] = {"median": float(q[0, 1, 1]), "lo": float(lo[0, 1]), "hi": float(hi[0, 1]), "coverage": 1.0 - cqr.alpha, "unit": "fraction"}

    ood = b["ood_suite"].predict_ood(df, s["x_num"], s["x_cat"], alpha_ood=0.05)
    out["ood"] = {
        "is_process_fault_anomaly": bool(ood["is_process_fault_anomaly"][0]),
        "is_unfamiliar_style": bool(ood["is_unfamiliar_normal_style"][0]),
        "ood_pvalue": float(ood["ood_pvalue"][0]),
        "context_pvalue": float(ood["context_pvalue"][0]),
        "ood_score": float(ood["ood_score"][0]),
    }
    oem = a.oem.validate(df.iloc[0].to_dict())
    out["oem"] = {"is_valid": bool(oem.is_valid), "violations": list(oem.violations), "profile": oem.applied_profile}
    return out


def recourse(
    row_dict: dict[str, Any],
    assets: Assets | None = None,
    max_changes: int = 3,
    n_candidates: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Simulation-only counterfactual recourse on CALIBRATED risk with sparsity <= max_changes.

    Returns {"is_synthetic_model", "disclaimer", "baseline": {...risk}, "candidates": [ {"changes": {param: {before, after}},
             "sparsity": int, "risk_before": float, "risk_after": float, "risk_after_upper": float,
             "oem_valid": bool, "needle_replacement": bool, "plausible": bool} ], "best": candidate|None,
             "method": str, "notes": [str]}.
    """
    from src.optimization.recourse import find_recourse

    a = assets or load_assets()
    res = find_recourse(pd.Series(_row_to_df(row_dict).iloc[0]), a.scorer, a.oem, max_changes=max_changes, n_candidates=n_candidates, seed=seed, ood_suite=a.bundle.get("ood_suite"))
    res.update({"is_synthetic_model": True, "disclaimer": DISCLAIMER})
    return res


def rag_answer(query: str, row_dict: dict[str, Any] | None = None, assets: Assets | None = None) -> dict[str, Any]:
    """4-gate verified manual QA. Returns the verifier dict:
    {status, abstained, reason, answer, citations, conflicts, oem_validation, entailment_score, llm_backend, ...}.
    Loads RAG models lazily (GPU memory is only taken on first call)."""
    a = assets or load_assets()
    if a.rag is None:
        from src.rag.runtime import build_rag

        a.rag = build_rag(a.cfgs, a.device)
    row = dict(row_dict) if row_dict else None
    ans = a.rag.answer_with_verification(query, context_row=row, proposed_setpoints=row)
    ans.setdefault("disclaimer", "Manuals are synthetic (generated from configs/oem_limits.yaml).")
    return ans


def list_results() -> dict[str, pd.DataFrame]:
    """All benchmark tables under artifacts/presentation (stem -> DataFrame). Keys are '<folder>/<file stem>'."""
    out: dict[str, pd.DataFrame] = {}
    root = ROOT_DIR / "artifacts" / "presentation"
    for p in sorted(root.rglob("*.csv")):
        try:
            out[f"{p.parent.name}/{p.stem}"] = pd.read_csv(p)
        except Exception:  # pragma: no cover
            continue
    return out


def list_figures() -> dict[str, list[Path]]:
    root = ROOT_DIR / "artifacts" / "presentation"
    res: dict[str, list[Path]] = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        res[d.name] = sorted(d.glob("*.png"))
    return res
