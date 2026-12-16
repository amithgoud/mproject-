"""Hierarchical Mondrian Split Conformal Prediction (class x style_cluster) & CQR intervals."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


@dataclass
class HierarchicalMondrianConformal:
    """Mondrian Split CP partitioned by (class y in {0,1} x style_cluster), with shrinkage fallback.

    Uses `(y, style_cluster)` quantiles only when calibration cell n_cell >= min_cell_size (30);
    otherwise shrinks smoothly to `y`-only Mondrian quantiles to guarantee finite-sample coverage.
    """

    alpha: float = 0.10
    min_cell_size: int = 30
    class_quantiles: dict[tuple[int, int], float] = field(default_factory=dict)  # (task_k, y) -> q
    cell_quantiles: dict[tuple[int, int, str], float] = field(default_factory=dict)  # (task_k, y, group) -> q

    def fit(
        self,
        probs_cal: np.ndarray,
        y_cal: np.ndarray,
        style_groups_cal: np.ndarray,
    ) -> "HierarchicalMondrianConformal":
        n_tasks = y_cal.shape[1]
        self.class_quantiles = {}
        self.cell_quantiles = {}

        for k in range(n_tasks):
            pk = np.clip(probs_cal[:, k], 1e-6, 1.0 - 1e-6)
            yk = y_cal[:, k].astype(int)
            for cls_val in (0, 1):
                cls_mask = yk == cls_val
                cls_scores = (1.0 - pk[cls_mask]) if cls_val == 1 else pk[cls_mask]
                q_cls = _conformal_quantile(cls_scores, self.alpha)
                self.class_quantiles[(k, cls_val)] = q_cls

                for grp in np.unique(style_groups_cal):
                    cell_mask = cls_mask & (style_groups_cal == grp)
                    if int(cell_mask.sum()) >= self.min_cell_size:
                        c_scores = (1.0 - pk[cell_mask]) if cls_val == 1 else pk[cell_mask]
                        self.cell_quantiles[(k, cls_val, str(grp))] = _conformal_quantile(c_scores, self.alpha)
        return self

    def predict_sets(
        self,
        probs: np.ndarray,
        style_groups: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (prediction_sets [N, K, 2] bool for {0,1}, abstain_mask [N, K] bool)."""
        n, n_tasks = probs.shape
        pred_sets = np.zeros((n, n_tasks, 2), dtype=bool)
        abstain = np.zeros((n, n_tasks), dtype=bool)

        for i in range(n):
            grp = str(style_groups[i])
            for k in range(n_tasks):
                p1 = float(probs[i, k])
                p0 = 1.0 - p1
                q0 = self.cell_quantiles.get((k, 0, grp), self.class_quantiles[(k, 0)])
                q1 = self.cell_quantiles.get((k, 1, grp), self.class_quantiles[(k, 1)])
                # Include label y if non-conformity score (1 - p_y) <= q_y
                in_0 = (1.0 - p0) <= q0
                in_1 = (1.0 - p1) <= q1
                pred_sets[i, k, 0] = in_0
                pred_sets[i, k, 1] = in_1
                set_size = int(in_0) + int(in_1)
                abstain[i, k] = set_size != 1  # either ambiguous {0,1} or empty {}
        return pred_sets, abstain

    def evaluate_coverage(
        self,
        probs: np.ndarray,
        y_true: np.ndarray,
        style_groups: np.ndarray,
    ) -> dict[str, float]:
        pred_sets, abstain = self.predict_sets(probs, style_groups)
        n, n_tasks = y_true.shape
        cov_list, pos_cov_list, size_list, abs_list = [], [], [], []
        for k in range(n_tasks):
            yk = y_true[:, k].astype(int)
            covered = np.array([pred_sets[i, k, yk[i]] for i in range(n)], dtype=float)
            cov_list.append(float(covered.mean()))
            pos_mask = yk == 1
            if pos_mask.any():
                pos_cov_list.append(float(covered[pos_mask].mean()))
            size_list.append(float(pred_sets[:, k, :].sum(axis=1).mean()))
            abs_list.append(float(abstain[:, k].mean()))
        return {
            "marginal_coverage": round(float(np.mean(cov_list)), 4),
            "positive_class_coverage": round(float(np.mean(pos_cov_list)) if pos_cov_list else 0.0, 4),
            "avg_set_size": round(float(np.mean(size_list)), 4),
            "abstention_rate": round(float(np.mean(abs_list)), 4),
        }


@dataclass
class CQRIntervalCalibrator:
    """Conformalized Quantile Regression (CQR) for continuous targets (seam strength, AQL)."""

    alpha: float = 0.10
    q_adjustments: np.ndarray | None = None

    def fit(self, q_low_cal: np.ndarray, q_high_cal: np.ndarray, y_cal: np.ndarray) -> "CQRIntervalCalibrator":
        n_targets = y_cal.shape[1]
        adj = np.zeros(n_targets, dtype=np.float32)
        for c in range(n_targets):
            scores = np.maximum(q_low_cal[:, c] - y_cal[:, c], y_cal[:, c] - q_high_cal[:, c])
            adj[c] = _conformal_quantile(scores, self.alpha)
        self.q_adjustments = adj
        return self

    def predict_intervals(
        self, q_low: np.ndarray, q_high: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.q_adjustments is not None
        lo = q_low - self.q_adjustments.reshape(1, -1)
        hi = q_high + self.q_adjustments.reshape(1, -1)
        return lo, hi

    def evaluate_coverage(
        self, q_low: np.ndarray, q_high: np.ndarray, y_true: np.ndarray
    ) -> dict[str, float]:
        lo, hi = self.predict_intervals(q_low, q_high)
        covered = (y_true >= lo) & (y_true <= hi)
        widths = hi - lo
        return {
            "cqr_coverage": round(float(covered.mean()), 4),
            "cqr_mean_width": round(float(widths.mean()), 4),
        }


# ---------------------------------------------------------------------------------------------
# v2: conformal risk control + risk-binned Mondrian LAC sets
@dataclass
class RiskControlledTriage:
    """Per-head review rule  flag_k = [p_k >= lambda_k]  with lambda_k chosen by Conformal Risk Control
    (Angelopoulos, Bates, Fisch, Lei, Schuster 2024) so that E[FNR_k] <= alpha_fnr (exchangeable positives).

    Loss for a positive example i:  l_i(lambda) = 1[p_i < lambda]  (monotone non-increasing in lambda... non-decreasing as
    lambda grows). lambda_hat = sup{lambda : n/(n+1) * Rhat(lambda) + 1/(n+1) <= alpha}, n = #calibration positives.
    The empirical review rate is reported separately (it is the operating cost, NOT guaranteed).
    An additional `budget` mode picks lambda so that the realised review rate on calibration data equals `budget`.
    """

    alpha_fnr: float = 0.30
    budget: float | None = None
    thresholds: np.ndarray | None = None
    head_names: tuple[str, ...] = ()
    cal_review_rate: np.ndarray | None = None
    n_pos_cal: np.ndarray | None = None

    def fit(self, p_cal: np.ndarray, y_cal: np.ndarray, head_names: tuple[str, ...] = ()) -> "RiskControlledTriage":
        K = p_cal.shape[1]
        thr = np.zeros(K)
        rr = np.zeros(K)
        npos = np.zeros(K, dtype=int)
        for k in range(K):
            pk, yk = p_cal[:, k], y_cal[:, k].astype(int)
            pos = np.sort(pk[yk == 1])
            n = len(pos)
            npos[k] = n
            if self.budget is not None:
                thr[k] = float(np.quantile(pk, 1.0 - self.budget))
            else:
                # largest lambda s.t. (#pos below lambda + 1)/(n+1) <= alpha  -> lambda = pos[m] where m = floor(alpha*(n+1)) - 1
                m = int(np.floor(self.alpha_fnr * (n + 1))) - 1
                thr[k] = float(pos[m]) if m >= 0 else 0.0  # m<0: cannot control -> flag everything
            rr[k] = float((pk >= thr[k]).mean())
        self.thresholds, self.cal_review_rate, self.n_pos_cal, self.head_names = thr, rr, npos, tuple(head_names)
        return self

    def decide(self, p: np.ndarray, p_lo: np.ndarray | None = None, p_hi: np.ndarray | None = None, df=None):
        """Returns (review [N,K] bool, reasons [N,K] str, thresholds [K])."""
        review = p >= self.thresholds[None, :]
        reasons = np.where(review, f"risk>=CRC-threshold(FNR<={self.alpha_fnr:.2f})", "")
        return review, reasons, self.thresholds

    def evaluate(self, p: np.ndarray, y: np.ndarray) -> list[dict]:
        out = []
        for k in range(p.shape[1]):
            fl = p[:, k] >= self.thresholds[k]
            yk = y[:, k].astype(int)
            npos = int(yk.sum())
            out.append({"head": self.head_names[k] if self.head_names else k, "threshold": float(self.thresholds[k]),
                        "review_rate": float(fl.mean()), "fnr": float(1.0 - fl[yk == 1].mean()) if npos else float("nan"),
                        "precision_of_review": float(yk[fl].mean()) if fl.any() else float("nan"),
                        "lift_of_review": float(yk[fl].mean() / max(yk.mean(), 1e-9)) if fl.any() else float("nan"), "n_pos": npos})
        return out


@dataclass
class RiskBinnedLAC:
    """Marginal least-ambiguous-classifier conformal sets, Mondrian-partitioned by predicted-risk bin.
    Score s = 1 - p_y. Coverage >= 1-alpha holds WITHIN each risk bin (local validity), sets shrink to {0} in the
    low-risk bins and to {1} / {0,1} in the high-risk bins. Replaces v1's class-conditional(y x style) Mondrian whose
    sets were forced to {0,1} almost everywhere because it demanded 90% recall of a 4-9% class."""

    alpha: float = 0.10
    n_bins: int = 5
    edges: list[np.ndarray] = field(default_factory=list)
    q: list[np.ndarray] = field(default_factory=list)  # per head, per bin: (q0, q1) -> shape [n_bins]

    def fit(self, p_cal: np.ndarray, y_cal: np.ndarray) -> "RiskBinnedLAC":
        self.edges, self.q = [], []
        for k in range(p_cal.shape[1]):
            pk = np.clip(p_cal[:, k], 1e-6, 1 - 1e-6)
            e = np.unique(np.quantile(pk, np.linspace(0, 1, self.n_bins + 1)[1:-1]))
            b = np.searchsorted(e, pk, side="right")
            s = np.where(y_cal[:, k] == 1, 1 - pk, pk)
            qs = np.array([_conformal_quantile(s[b == j], self.alpha) if (b == j).sum() > 10 else 1.0 for j in range(len(e) + 1)])
            self.edges.append(e)
            self.q.append(qs)
        return self

    def predict_sets(self, p: np.ndarray) -> np.ndarray:
        n, K = p.shape
        sets = np.zeros((n, K, 2), dtype=bool)
        for k in range(K):
            pk = np.clip(p[:, k], 1e-6, 1 - 1e-6)
            b = np.searchsorted(self.edges[k], pk, side="right")
            qk = self.q[k][b]
            sets[:, k, 1] = (1 - pk) <= qk
            sets[:, k, 0] = pk <= qk
        return sets

    def evaluate(self, p: np.ndarray, y: np.ndarray, head_names: list[str]) -> list[dict]:
        S = self.predict_sets(p)
        rows = []
        for k in range(p.shape[1]):
            yk = y[:, k].astype(int)
            cov = S[np.arange(len(yk)), k, yk]
            sz = S[:, k, :].sum(axis=1)
            b = np.searchsorted(self.edges[k], np.clip(p[:, k], 1e-6, 1 - 1e-6), side="right")
            bin_cov = [float(cov[b == j].mean()) for j in range(len(self.edges[k]) + 1) if (b == j).sum() > 20]
            rows.append({"head": head_names[k], "coverage": float(cov.mean()), "coverage_pos": float(cov[yk == 1].mean()) if yk.sum() else float("nan"),
                         "coverage_neg": float(cov[yk == 0].mean()), "min_bin_coverage": float(min(bin_cov)) if bin_cov else float("nan"),
                         "mean_set_size": float(sz.mean()), "frac_singleton": float((sz == 1).mean()), "frac_both": float((sz == 2).mean()),
                         "frac_empty": float((sz == 0).mean()), "target_coverage": 1 - self.alpha})
        return rows
