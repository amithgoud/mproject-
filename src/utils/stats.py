"""Group-aware bootstrap CIs and paired model comparisons (resampling unit = lot)."""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

MetricFn = Callable[[np.ndarray, np.ndarray], float]


def macro_pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    vals = [average_precision_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]
    return float(np.mean(vals)) if vals else float("nan")


def macro_roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    vals = [roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]
    return float(np.mean(vals)) if vals else float("nan")


def _group_index(groups: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(groups, kind="stable")
    g_sorted = groups[order]
    bounds = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1], True])
    return [order[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]


def _resample_idx(gidx: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    pick = rng.integers(0, len(gidx), len(gidx))
    return np.concatenate([gidx[i] for i in pick])


def group_bootstrap(y: np.ndarray, p: np.ndarray, groups: np.ndarray, fn: MetricFn = macro_pr_auc, n_boot: int = 400, seed: int = 0) -> dict[str, float]:
    """Point estimate + 95% percentile CI by resampling groups (lots) with replacement."""
    rng = np.random.default_rng(seed)
    gidx = _group_index(np.asarray(groups))
    pt = fn(y, p)
    vals = []
    for _ in range(n_boot):
        idx = _resample_idx(gidx, rng)
        v = fn(y[idx], p[idx])
        if np.isfinite(v):
            vals.append(v)
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan))
    return {"est": float(pt), "lo": float(lo), "hi": float(hi)}


def paired_group_bootstrap(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, groups: np.ndarray, fn: MetricFn = macro_pr_auc,
                           n_boot: int = 400, seed: int = 0) -> dict[str, float]:
    """Paired difference fn(a)-fn(b) on identical resamples. `p_gt0` = bootstrap P(diff>0)."""
    rng = np.random.default_rng(seed)
    gidx = _group_index(np.asarray(groups))
    d0 = fn(y, p_a) - fn(y, p_b)
    ds = []
    for _ in range(n_boot):
        idx = _resample_idx(gidx, rng)
        d = fn(y[idx], p_a[idx]) - fn(y[idx], p_b[idx])
        if np.isfinite(d):
            ds.append(d)
    ds = np.asarray(ds)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return {"diff": float(d0), "lo": float(lo), "hi": float(hi), "p_gt0": float((ds > 0).mean()), "sig": bool(lo > 0 or hi < 0)}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))
