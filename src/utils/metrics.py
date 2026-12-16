"""Shared evaluation metrics (PR-AUC, Macro-F1, Recall@5%FPR, Prevalence-adjusted Precision)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.05) -> float:
    neg = y_prob[y_true == 0]
    pos = y_prob[y_true == 1]
    if len(neg) == 0 or len(pos) == 0:
        return 0.0
    thr = float(np.quantile(neg, 1.0 - max_fpr))
    return float((pos >= thr).mean())


def brier_skill(y: np.ndarray, p: np.ndarray) -> float:
    """1 - Brier / Brier(prevalence-only). >0 means better than predicting the base rate."""
    prev = y.mean()
    b0 = np.mean((prev - y) ** 2)
    return float(1.0 - np.mean((p - y) ** 2) / max(b0, 1e-12))


def log_loss_np(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def eval_heads(y_true: np.ndarray, probs: np.ndarray, oracle_pr: np.ndarray | None = None, prev_ref: np.ndarray | None = None,
               head_names: list[str] | None = None) -> dict[str, object]:
    """Honest per-head metrics: PR-AUC, lift over prevalence, fraction of Bayes ceiling, ROC, Brier skill, log-loss, ECE.

    No 0.5-threshold F1 (meaningless at 4-9% prevalence). `oracle_pr`: oracle PR-AUC per head on the same rows.
    """
    from src.uncertainty.calibration import adaptive_ece

    K = y_true.shape[1]
    names = head_names or [f"h{k}" for k in range(K)]
    per: dict[str, dict[str, float]] = {}
    for k in range(K):
        yk, pk = y_true[:, k].astype(int), probs[:, k]
        prev = float(yk.mean())
        d: dict[str, float] = {"prevalence": prev, "n_pos": int(yk.sum())}
        if 0 < yk.sum() < len(yk):
            ap = float(average_precision_score(yk, pk))
            d.update(pr_auc=ap, lift=ap / max(prev, 1e-9), roc_auc=float(roc_auc_score(yk, pk)),
                     brier_skill=brier_skill(yk, pk), log_loss=log_loss_np(yk, pk), ece=float(adaptive_ece(pk, yk)),
                     recall_at_5pct_fpr=recall_at_fpr(yk, pk, 0.05))
            if oracle_pr is not None:
                d["oracle_pr_auc"] = float(oracle_pr[k])
                d["frac_of_ceiling"] = ap / max(float(oracle_pr[k]), 1e-9)
        per[names[k]] = d
    macro = {m: float(np.mean([v[m] for v in per.values() if m in v])) for m in
             ("pr_auc", "lift", "roc_auc", "brier_skill", "log_loss", "ece", "frac_of_ceiling") if any(m in v for v in per.values())}
    return {"per_head": per, "macro": macro}


def eval_multilabel(y_true: np.ndarray, probs: np.ndarray) -> dict[str, object]:
    pr_aucs, rocs, f1s, precs, recs, r5s = [], [], [], [], [], []
    for k in range(y_true.shape[1]):
        yk = y_true[:, k].astype(int)
        pk = probs[:, k]
        if len(np.unique(yk)) < 2:
            pr_aucs.append(0.0)
            rocs.append(0.5)
            f1s.append(0.0)
            precs.append(0.0)
            recs.append(0.0)
            r5s.append(0.0)
            continue
        pr_aucs.append(float(average_precision_score(yk, pk)))
        rocs.append(float(roc_auc_score(yk, pk)))
        pred = (pk >= 0.5).astype(int)
        f1s.append(float(f1_score(yk, pred, zero_division=0)))
        precs.append(float(precision_score(yk, pred, zero_division=0)))
        recs.append(float(recall_score(yk, pred, zero_division=0)))
        r5s.append(recall_at_fpr(yk, pk, 0.05))
    return {
        "macro_pr_auc": round(float(np.mean(pr_aucs)), 4),
        "macro_roc_auc": round(float(np.mean(rocs)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_precision": round(float(np.mean(precs)), 4),
        "macro_recall": round(float(np.mean(recs)), 4),
        "recall_at_5pct_fpr": round(float(np.mean(r5s)), 4),
        "per_task_pr_auc": [round(v, 4) for v in pr_aucs],
    }
