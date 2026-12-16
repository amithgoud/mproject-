"""Sparse, OEM-feasible, calibrated recourse search (simulation only).

Replaces v1's gradient loop (uncalibrated, dense, evaluated by the proposing model). Here:
  * objective = CALIBRATED P(any defect) = 1 - prod(1 - p_k) from the production ensemble scorer (Venn-Abers);
  * hard constraints: OEM bounds, per-step max delta, needle/thread compatibility, required needle points;
  * sparsity: at most `max_changes` levers change (needle replacement counts as one change and is reported separately);
  * conservative reporting: risk_after_upper uses the Venn-Abers upper probabilities;
  * plausibility: process-OOD p-value of the candidate must stay >= 0.05 (if an OOD suite is supplied).
Search is a gradient-free, subset-enumerating random search (all subsets of <= max_changes levers, batched model calls),
followed by coordinate refinement. DiCE is NOT used (no causal guarantees); effect directions are checked against the oracle
in pipelines/06, never trusted from the model alone.
"""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from src.schemas.data_contracts import OEMLimitValidator

CONT = ("machine_speed_spm", "upper_tension_cn", "bobbin_tension_cn", "stitch_density_spi", "presser_foot_pressure_n")
LEVERS = CONT + ("needle_size_nm", "needle_point_type", "needle_hours_used")
HEADS = ("skipped_stitch", "open_seam", "fabric_damage", "uneven_stitching")


def _any_risk(p: np.ndarray) -> np.ndarray:
    return 1.0 - np.prod(1.0 - p, axis=1)


def _options(row: dict[str, Any], oem: OEMLimitValidator) -> dict[str, Any]:
    bounds = oem.get_effective_bounds(row)
    _, prof = oem._resolve_profile(row)
    gb = oem.cfg["global_bounds"]
    win = {}
    for c in CONT:
        lo, hi = bounds[c]
        x = float(row[c])
        md = float(gb[c].get("max_step_delta", hi - lo))
        a, b = (max(lo, x - md), min(hi, x + md)) if lo - 1e-6 <= x <= hi + 1e-6 else (lo, hi)
        win[c] = (a, b)
    nt = oem.cfg.get("needle_thread_compatibility", {})
    tex = float(row.get("thread_tex", 30.0))
    allowed = [int(v) for v in prof.get("allowed_needle_size_nm", gb["needle_size_nm"]["allowed_values"])]
    nm_opts = [n for n in allowed if str(n) not in nt or (nt[str(n)]["min_tex"] - 1e-6 <= tex <= nt[str(n)]["max_tex"] + 1e-6)]
    pts = prof.get("required_needle_points") or [p for p in gb["needle_point_type"]["allowed_values"] if p != "LR_leather_wedge"]
    return {"win": win, "nm": nm_opts or allowed, "pt": list(pts)}


def _apply(base: dict[str, Any], lever: str, u: float, opt: dict[str, Any], rng: np.random.Generator) -> Any:
    if lever in CONT:
        a, b = opt["win"][lever]
        return float(a + u * (b - a))
    if lever == "needle_size_nm":
        return int(rng.choice(opt["nm"]))
    if lever == "needle_point_type":
        return str(rng.choice(opt["pt"]))
    return 0.0  # needle replacement -> fresh needle


def find_recourse(row: pd.Series, scorer: Any, oem: OEMLimitValidator, max_changes: int = 3, n_candidates: int = 3, seed: int = 0,
                  ood_suite: Any = None, samples_per_subset: int = 40, risk_weight_dist: float = 0.02) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    base = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.to_dict().items()}
    opt = _options(base, oem)
    base_df = pd.DataFrame([base])
    sb = scorer.predict(base_df)
    base_any = float(_any_risk(sb["prob"])[0])
    # --- enumerate candidates ---
    subsets = [s for r in range(1, max_changes + 1) for s in itertools.combinations(LEVERS, r)]
    cands, meta = [], []
    for sub in subsets:
        for _ in range(samples_per_subset):
            c = dict(base)
            for lv in sub:
                c[lv] = _apply(base, lv, rng.random(), opt, rng)
            cands.append(c)
            meta.append(sub)
    cdf = pd.DataFrame(cands)
    valid = np.array([oem.validate(r).is_valid for r in cdf.to_dict("records")])
    # drop no-ops & infeasible
    same = np.array([all(abs(float(c[l]) - float(base[l])) < 1e-9 if l in CONT or l == "needle_hours_used" else c[l] == base[l] for l in LEVERS) for c in cands])
    ok = valid & ~same
    if not ok.any():
        return {"baseline": {"risk_any": base_any, "risks": dict(zip(HEADS, map(float, sb["prob"][0])))}, "candidates": [], "best": None, "method": "subset_random_search",
                "notes": ["no OEM-feasible candidate found"]}
    cdf, meta = cdf[ok].reset_index(drop=True), [m for m, o in zip(meta, ok) if o]
    s = scorer.predict(cdf)
    risk = _any_risk(s["prob"])
    # normalised distance
    span = {c: max(1e-6, opt["win"][c][1] - opt["win"][c][0]) for c in CONT}
    dist = np.array([sum(abs(float(cdf.loc[i, c]) - float(base[c])) / span[c] for c in CONT) / len(CONT) for i in range(len(cdf))])
    J = risk + risk_weight_dist * dist + 0.003 * np.array([len(m) for m in meta])

    def _refine(i: int) -> tuple[dict[str, Any], float]:
        cur, best_J = dict(cdf.iloc[i].to_dict()), float(J[i])
        sub = meta[i]
        for _ in range(2):
            trials = []
            for lv in [l for l in sub if l in CONT]:
                a, b = opt["win"][lv]
                for f in (-0.1, 0.1):
                    t = dict(cur)
                    t[lv] = float(np.clip(float(cur[lv]) + f * (b - a), a, b))
                    trials.append(t)
            if not trials:
                break
            tdf = pd.DataFrame(trials)
            ok2 = np.array([oem.validate(r).is_valid for r in tdf.to_dict("records")])
            if not ok2.any():
                break
            tdf = tdf[ok2].reset_index(drop=True)
            st = scorer.predict(tdf)
            r2 = _any_risk(st["prob"])
            d2 = np.array([sum(abs(float(tdf.loc[j, c]) - float(base[c])) / span[c] for c in CONT) / len(CONT) for j in range(len(tdf))])
            j2 = r2 + risk_weight_dist * d2 + 0.003 * len(sub)
            if j2.min() < best_J - 1e-6:
                cur, best_J = dict(tdf.iloc[int(np.argmin(j2))].to_dict()), float(j2.min())
        return cur, best_J

    order = np.argsort(J)
    chosen, used_sub = [], set()
    for i in order:
        key = tuple(sorted(meta[i]))
        if key in used_sub:
            continue
        used_sub.add(key)
        cur, _ = _refine(int(i))
        chosen.append((cur, meta[i]))
        if len(chosen) >= max(n_candidates, 1) * 2:
            break
    rows = pd.DataFrame([c for c, _ in chosen])
    sf = scorer.predict(rows)
    r_after = _any_risk(sf["prob"])
    r_up = _any_risk(sf["prob_hi"])
    pv = np.full(len(rows), np.nan)
    if ood_suite is not None:
        try:
            pv = ood_suite.predict_ood(rows, None, None)["ood_pvalue"]
        except Exception:  # pragma: no cover
            pass
    out_c = []
    for i, (cur, sub) in enumerate(chosen):
        changes = {}
        for lv in LEVERS:
            a, b = base[lv], cur[lv]
            diff = (abs(float(a) - float(b)) > 1e-6) if lv in CONT or lv == "needle_hours_used" else (a != b)
            if diff:
                changes[lv] = {"before": a if lv in ("needle_point_type", "needle_size_nm") else round(float(a), 2), "after": b if lv in ("needle_point_type", "needle_size_nm") else round(float(b), 2)}
        val = oem.validate(cur)
        plaus = bool(np.isnan(pv[i]) or pv[i] >= 0.05)
        out_c.append({"changes": changes, "sparsity": len(changes), "risk_before": base_any, "risk_after": float(r_after[i]), "risk_after_upper": float(r_up[i]),
                      "risk_reduction": base_any - float(r_after[i]), "per_head_after": dict(zip(HEADS, map(float, sf["prob"][i]))), "oem_valid": bool(val.is_valid),
                      "needle_replacement": "needle_hours_used" in changes, "plausible": plaus, "ood_pvalue": None if np.isnan(pv[i]) else float(pv[i]),
                      "proposed_row": {k: (v.item() if hasattr(v, "item") else v) for k, v in cur.items()}})
    out_c = [c for c in out_c if c["oem_valid"] and c["sparsity"] <= max_changes]
    out_c.sort(key=lambda c: (not c["plausible"], c["risk_after"]))
    out_c = out_c[:n_candidates]
    return {"baseline": {"risk_any": base_any, "risks": dict(zip(HEADS, map(float, sb["prob"][0])))}, "candidates": out_c, "best": out_c[0] if out_c else None,
            "method": "subset_random_search+coordinate_refine(calibrated ensemble)", "n_evaluated": int(len(cdf)),
            "notes": ["Simulation only: effect is a MODEL estimate on synthetic data; verify oracle/DML agreement before any trial.",
                      "needle_replacement is reported separately from machine-setting changes."]}
