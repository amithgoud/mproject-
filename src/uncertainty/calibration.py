"""Per-head Temperature Scaling, Brier Score, Adaptive-Bin ECE, and Risk-Coverage (AURC)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def fit_temperature_scaling(logits_cal: np.ndarray, y_cal: np.ndarray) -> np.ndarray:
    """Fit positive scalar temperature T_k per binary head on calibration logits minimizing NLL."""
    n_tasks = logits_cal.shape[1]
    temps = np.ones(n_tasks, dtype=np.float32)

    for k in range(n_tasks):
        zk = logits_cal[:, k].astype(np.float64)
        yk = y_cal[:, k].astype(np.float64)

        def nll(temp: float) -> float:
            p = np.clip(sigmoid_np(zk / temp), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(yk * np.log(p) + (1.0 - yk) * np.log(1.0 - p)))

        res = minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded")
        temps[k] = float(res.x)
    return temps


def apply_temperature_scaling(logits: np.ndarray, temps: np.ndarray) -> np.ndarray:
    """Apply fitted per-head temperatures and return calibrated probabilities."""
    return sigmoid_np(logits / temps.reshape(1, -1))


def adaptive_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Compute Adaptive-Bin Expected Calibration Error (equal-mass quantile bins)."""
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(probs) < n_bins:
        return float(np.abs(probs.mean() - targets.mean()))

    order = np.argsort(probs)
    p_sorted = probs[order]
    y_sorted = targets[order]
    bins = np.array_split(np.arange(len(probs)), n_bins)
    ece = 0.0
    n = float(len(probs))
    for b in bins:
        if len(b) == 0:
            continue
        conf = float(p_sorted[b].mean())
        acc = float(y_sorted[b].mean())
        ece += (len(b) / n) * abs(acc - conf)
    return float(ece)


def compute_risk_coverage_aurc(
    probs: np.ndarray,
    targets: np.ndarray,
    uncertainty_scores: np.ndarray,
    n_points: int = 25,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Risk-Coverage curve (selective 0-1 error vs coverage) and AURC."""
    preds = (probs >= 0.5).astype(np.int32)
    errors = (preds != targets.astype(np.int32)).astype(np.float64)
    order = np.argsort(uncertainty_scores)  # ascending: most certain first
    sorted_err = errors[order]
    n = len(sorted_err)

    coverages = np.linspace(0.10, 1.00, n_points)
    risks = np.zeros_like(coverages)
    for i, cov in enumerate(coverages):
        k = max(1, int(round(cov * n)))
        risks[i] = float(sorted_err[:k].mean())

    aurc = float(np.trapezoid(risks, coverages) / max(1e-8, (coverages[-1] - coverages[0])))
    return coverages, risks, aurc


def summarize_calibration(
    probs: np.ndarray,
    targets: np.ndarray,
    epistemic_scores: np.ndarray,
    task_names: list[str],
) -> dict[str, dict[str, float]]:
    """Return Brier, Adaptive-ECE, and AURC per task."""
    out: dict[str, dict[str, float]] = {}
    for k, name in enumerate(task_names):
        pk = probs[:, k]
        yk = targets[:, k]
        ek = epistemic_scores[:, k] if epistemic_scores.ndim == 2 else epistemic_scores
        _, _, aurc = compute_risk_coverage_aurc(pk, yk, ek)
        out[name] = {
            "brier": round(float(brier_score_loss(yk, pk)), 5),
            "adaptive_ece": round(adaptive_ece(pk, yk), 5),
            "aurc": round(aurc, 5),
        }
    return out


# ---------------------------------------------------------------------------------------------
# v2 calibrators operating on LOGITS (all expose .predict(logit) -> (p, p_lo, p_hi))
import warnings  # noqa: E402

from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402


class IdentityCalibrator:
    name = "none"

    def fit(self, z, y):
        return self

    def predict(self, z):
        p = sigmoid_np(np.asarray(z, dtype=np.float64))
        return p, p, p


class TemperatureCalibrator:
    """Single scalar T (kept as a baseline; cannot repair an intercept shift)."""
    name = "temperature"

    def fit(self, z, y):
        self.T = float(fit_temperature_scaling(np.asarray(z)[:, None], np.asarray(y)[:, None])[0])
        return self

    def predict(self, z):
        p = sigmoid_np(np.asarray(z, dtype=np.float64) / self.T)
        return p, p, p


class PlattCalibrator:
    """Platt scaling WITH intercept: p = sigmoid(a*z + b)."""
    name = "platt"

    def fit(self, z, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(z, dtype=np.float64).reshape(-1, 1), np.asarray(y).astype(int))
        return self

    def predict(self, z):
        p = self.lr.predict_proba(np.asarray(z, dtype=np.float64).reshape(-1, 1))[:, 1]
        return p, p, p


class IsotonicCalibrator:
    name = "isotonic"

    def fit(self, z, y):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(np.asarray(z), np.asarray(y))
        return self

    def predict(self, z):
        p = self.iso.predict(np.asarray(z))
        return p, p, p


class VennAbersCalibrator:
    """Inductive Venn-Abers predictor on the logit score (Vovk & Petej). Returns the merged probability and the
    multiprobability interval [p0, p1] (width = distribution-free epistemic indicator)."""
    name = "venn_abers"

    def fit(self, z, y):
        from venn_abers import VennAbers

        p = sigmoid_np(np.asarray(z, dtype=np.float64))
        self.va = VennAbers()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.va.fit(np.column_stack([1 - p, p]), np.asarray(y).astype(int))
        return self

    def predict(self, z):
        p = sigmoid_np(np.asarray(z, dtype=np.float64))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pp, p01 = self.va.predict_proba(np.column_stack([1 - p, p]))
        return pp[:, 1], p01[:, 0], p01[:, 1]


CALIBRATORS = {"none": IdentityCalibrator, "temperature": TemperatureCalibrator, "platt": PlattCalibrator,
               "isotonic": IsotonicCalibrator, "venn_abers": VennAbersCalibrator}


def calibration_slope_intercept(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Logistic recalibration slope and calibration-in-the-large of predicted probabilities (ideal: 1.0, 0.0)."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), y.astype(int))
    citl = float(np.mean(y) - np.mean(p))
    return float(lr.coef_[0, 0]), citl


def aurc_ranked(risk_score: np.ndarray, y: np.ndarray, n_points: int = 25) -> tuple[np.ndarray, np.ndarray, float]:
    """Risk-coverage of a *review triage*: reviewing the highest-score fraction removes those rows; the residual
    miss-rate (positives left unreviewed / all positives) is the 'risk'. Informative at any prevalence (unlike 0-1 error)."""
    order = np.argsort(-risk_score)
    ys = y[order]
    tot = max(1, int(y.sum()))
    fr = np.linspace(0.0, 1.0, n_points)
    miss = np.array([1.0 - ys[: int(round(f * len(ys)))].sum() / tot for f in fr])
    return fr, miss, float(np.trapezoid(miss, fr))
