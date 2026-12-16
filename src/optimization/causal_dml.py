"""Causal audit v2: orthogonal DML dose-response (spline treatment featuriser) validated against ORACLE do-effects.

Estimand: effect on P(any observed defect) of the stated shift  T -> T + delta  applied to every garment
(modified-treatment-policy / do-intervention on one controllable lever, other settings held fixed).
 * Treatments are manipulable levers or reparameterised lever combinations: speed, needle hours, tension imbalance
   (upper - 3.8*bobbin, intervened via bobbin), stitch density, presser-foot pressure.
 * EconML LinearDML with a piecewise-linear spline `treatment_featurizer` => nonlinear (hinge / V-shaped) dose response.
 * Overlap for continuous treatments: conditional-density-ratio of the shift (Gaussian residual model) with ESS and trimming.
 * Inference: lot-cluster bootstrap CI (analytic HC CI also reported, known to be anti-conservative under clustering).
 * Confounder: operator shift is in the adjustment set (spec A) and omitted (spec B) to expose confounding bias.
 * Oracle: generator_v2.true_do_effect gives the true effect for each shift.
`validated_for_scm` uses ONLY observational criteria (overlap ESS, CI excludes 0, RV); oracle agreement is reported separately.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from econml.dml import LinearDML
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import SplineTransformer

from src.tabular.generator_v2 import true_do_effect

TREATMENTS: dict[str, dict[str, Any]] = {
    "speed": {"label": "machine_speed_spm", "delta": 300.0, "unit": "spm"},
    "hours": {"label": "needle_hours_used", "delta": 3.0, "unit": "h"},
    "imbalance": {"label": "tension_imbalance (upper-3.8*bobbin)", "delta": 10.0, "unit": "cN"},
    "spi": {"label": "stitch_density_spi", "delta": 1.0, "unit": "spi"},
    "foot": {"label": "presser_foot_pressure_n", "delta": 5.0, "unit": "N"},
}
_CTX = ["fabric_gsm", "fabric_stretch_pct", "ply_count", "thread_tex", "ambient_temp_c", "ambient_rh_pct", "needle_size_nm"]
_COL = {"speed": "machine_speed_spm", "hours": "needle_hours_used", "spi": "stitch_density_spi", "foot": "presser_foot_pressure_n"}


def _t_series(df: pd.DataFrame, tr: str) -> np.ndarray:
    if tr == "imbalance":
        return (df["upper_tension_cn"] - 3.8 * df["bobbin_tension_cn"]).to_numpy(dtype=float)
    return df[_COL[tr]].to_numpy(dtype=float)


def _controls(df: pd.DataFrame, tr: str, adjust_shift: bool) -> np.ndarray:
    cols = list(_CTX)
    others = {"speed": ["upper_tension_cn", "bobbin_tension_cn", "stitch_density_spi", "presser_foot_pressure_n", "needle_hours_used"],
              "hours": ["machine_speed_spm", "upper_tension_cn", "bobbin_tension_cn", "stitch_density_spi", "presser_foot_pressure_n"],
              "imbalance": ["machine_speed_spm", "upper_tension_cn", "stitch_density_spi", "presser_foot_pressure_n", "needle_hours_used"],
              "spi": ["machine_speed_spm", "upper_tension_cn", "bobbin_tension_cn", "presser_foot_pressure_n", "needle_hours_used"],
              "foot": ["machine_speed_spm", "upper_tension_cn", "bobbin_tension_cn", "stitch_density_spi", "needle_hours_used"]}[tr]
    W = df[cols + others].astype(float)
    for c in ("fabric_weave", "needle_point_type"):
        W = pd.concat([W, pd.get_dummies(df[c].astype(str), prefix=c).astype(float)], axis=1)
    if adjust_shift:
        W = pd.concat([W, pd.get_dummies(df["operator_shift"].astype(str), prefix="shift").astype(float)], axis=1)
    return W.fillna(W.median()).to_numpy()


def _fit_dml(Y, T, W, groups, seed, n_knots=4):
    feat = SplineTransformer(n_knots=n_knots, degree=1, knots="quantile", include_bias=False, extrapolation="linear")
    m = LinearDML(model_y=HistGradientBoostingRegressor(max_depth=4, max_iter=150, learning_rate=0.06, random_state=seed),
                  model_t=MultiOutputRegressor(HistGradientBoostingRegressor(max_depth=4, max_iter=100, learning_rate=0.08, random_state=seed)),
                  treatment_featurizer=feat, cv=4, random_state=seed)
    m.fit(Y, np.asarray(T).reshape(-1, 1), X=None, W=W, groups=groups)
    return m


def overlap_diagnostics(T: np.ndarray, W: np.ndarray, delta: float, groups: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Generalised-propensity diagnostic for a shift: Gaussian conditional density T|W (cross-fitted residuals)."""
    from sklearn.model_selection import GroupKFold

    m = np.zeros_like(T)
    for a, b in GroupKFold(4).split(W, groups=groups):
        m[b] = HistGradientBoostingRegressor(max_depth=4, max_iter=100, learning_rate=0.08, random_state=seed).fit(W[a], T[a]).predict(W[b])
    eps = T - m
    sig = max(1e-6, float(eps.std()))
    # ratio of density at the shifted-back value: f(T - delta | W) / f(T | W)
    logr = (2.0 * delta * eps - delta ** 2) / (2.0 * sig ** 2)
    r = np.exp(np.clip(logr, -20, 20))
    ess = float(r.sum() ** 2 / (r ** 2).sum() / len(r))
    return {"ess_ratio": ess, "frac_ratio_gt20": float((r > 20).mean()), "frac_ratio_lt005": float((r < 0.05).mean()), "resid_sd": sig,
            "keep_mask": (np.abs(logr) <= np.log(20.0))}  # type: ignore[dict-item]


def estimate_dml_dose_response(df: pd.DataFrame, oracle: pd.DataFrame | None, treatments: list[str] | None = None, adjust_shift: bool = True,
                               n_boot: int = 0, seed: int = 0, trim: bool = True, outcome_col: str = "y_any_defect") -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    treatments = treatments or list(TREATMENTS)
    rows, edge_map = [], {}
    groups_all = df["lot_id"].astype("category").cat.codes.to_numpy()
    for tr in treatments:
        spec = TREATMENTS[tr]
        d = df
        ok = np.ones(len(df), dtype=bool)
        if tr == "hours":
            ok = df["needle_hours_used"].notna().to_numpy()
        d = df[ok].reset_index(drop=True)
        g = groups_all[ok]
        T = _t_series(d, tr)
        W = _controls(d, tr, adjust_shift)
        Y = d[outcome_col].to_numpy(dtype=float)
        delta = spec["delta"]
        ov = overlap_diagnostics(T, W, delta, g, seed)
        keep = ov.pop("keep_mask") if trim else np.ones(len(d), dtype=bool)
        keep = np.asarray(keep)
        m = _fit_dml(Y[keep], T[keep], W[keep], g[keep], seed)
        T1 = np.clip(T + delta, T.min(), T.max())
        c1 = lambda a: np.asarray(a).reshape(-1, 1)  # noqa: E731
        eff_rows = m.effect(None, T0=c1(T[keep]), T1=c1(T1[keep]))
        est = float(np.mean(eff_rows))
        # analytic CI of the mean effect (HC; ignores lot clustering)
        inf = m.effect_inference(None, T0=c1(T[keep]), T1=c1(T1[keep]))
        sd_ = np.asarray(inf.stderr)
        an_se = float(np.sqrt(np.mean(sd_ ** 2) / 1.0)) if len(sd_) else float("nan")
        lo_b = hi_b = np.nan
        if n_boot > 0:
            rng = np.random.default_rng(seed + 1)
            lots = np.unique(g[keep])
            gi = {u: np.where(g[keep] == u)[0] for u in lots}
            vals = []
            for b in range(n_boot):
                pick = rng.choice(lots, len(lots), replace=True)
                idx = np.concatenate([gi[u] for u in pick])
                mb = _fit_dml(Y[keep][idx], T[keep][idx], W[keep][idx], np.repeat(np.arange(len(pick)), [len(gi[u]) for u in pick]), seed + b)
                vals.append(float(np.mean(mb.effect(None, T0=c1(T[keep]), T1=c1(T1[keep])))))
            lo_b, hi_b = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        se = (hi_b - lo_b) / 3.92 if n_boot > 0 else an_se
        lo, hi = (lo_b, hi_b) if n_boot > 0 else (est - 1.96 * an_se, est + 1.96 * an_se)
        t_stat = abs(est) / max(se, 1e-9)
        f2 = t_stat ** 2 / max(10, len(np.unique(g[keep])) - 1)
        rv = float(0.5 * (np.sqrt(f2 ** 2 + 4 * f2) - f2))
        row = {"treatment": tr, "lever": spec["label"], "shift": f"+{delta} {spec['unit']}", "adjusted_for_operator_shift": adjust_shift, "n_used": int(keep.sum()),
               "dml_effect_on_p_any": est, "ci_low": lo, "ci_high": hi, "ci_type": "lot-cluster bootstrap" if n_boot > 0 else "analytic HC (anti-conservative)",
               "ess_ratio": ov["ess_ratio"], "frac_density_ratio_gt20": ov["frac_ratio_gt20"], "robustness_value_approx": rv}
        if oracle is not None:
            truth = true_do_effect(d[keep], oracle, tr, lambda x, dd=delta: np.full(len(x), dd))
            row.update(oracle_effect=truth["ate"], bias=est - truth["ate"], covers_oracle=bool(lo <= truth["ate"] <= hi),
                       sign_correct=bool(np.sign(est) == np.sign(truth["ate"])), abs_bias_over_oracle=abs(est - truth["ate"]) / max(abs(truth["ate"]), 1e-9))
        sig = (lo > 0) or (hi < 0)
        row["validated_for_scm"] = bool(sig and ov["ess_ratio"] >= 0.5 and rv >= 0.02)
        rows.append(row)
        edge_map[tr] = {"effect": est, "per_unit": est / delta, "validated": row["validated_for_scm"], "rv": rv, "ess_ratio": ov["ess_ratio"], "delta": delta}
    return pd.DataFrame(rows), edge_map
