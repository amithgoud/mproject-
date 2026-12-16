"""Zero-leakage data splitters: Temporal Rolling, StratifiedGroupKFold, LOGO, and LOFO."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


@dataclass(frozen=True)
class SplitIndices:
    """Container holding disjoint train, calibration/validation, and test index arrays."""

    name: str
    train_idx: np.ndarray
    cal_idx: np.ndarray
    test_idx: np.ndarray


def assert_zero_group_overlap(
    df: pd.DataFrame,
    split: SplitIndices,
    group_col: str = "lot_id",
) -> None:
    """Verify no group identifier overlaps across train, calibration, and test splits."""
    g_train = set(df.iloc[split.train_idx][group_col].tolist())
    g_cal = set(df.iloc[split.cal_idx][group_col].tolist())
    g_test = set(df.iloc[split.test_idx][group_col].tolist())
    if (g_train & g_cal) or (g_train & g_test) or (g_cal & g_test):
        raise AssertionError(
            f"Group leakage in split '{split.name}' on '{group_col}': "
            f"train∩cal={len(g_train & g_cal)}, train∩test={len(g_train & g_test)}, cal∩test={len(g_cal & g_test)}"
        )


def make_temporal_split(
    df: pd.DataFrame,
    time_col: str = "timestamp",
    group_col: str = "lot_id",
    train_frac: float = 0.65,
    cal_frac: float = 0.15,
) -> SplitIndices:
    """Chronological split ordered by lot start time so no lot spans two splits."""
    lot_times = df.groupby(group_col)[time_col].min().sort_values()
    lots = lot_times.index.to_numpy()
    n_lots = len(lots)
    n_tr = max(1, int(round(n_lots * train_frac)))
    n_cal = max(1, int(round(n_lots * cal_frac)))

    train_lots = set(lots[:n_tr])
    cal_lots = set(lots[n_tr : n_tr + n_cal])
    test_lots = set(lots[n_tr + n_cal :])

    train_idx = np.where(df[group_col].isin(train_lots))[0]
    cal_idx = np.where(df[group_col].isin(cal_lots))[0]
    test_idx = np.where(df[group_col].isin(test_lots))[0]
    split = SplitIndices("temporal_forward", train_idx, cal_idx, test_idx)
    assert_zero_group_overlap(df, split, group_col)
    return split


def make_group_kfold_splits(
    df: pd.DataFrame,
    group_col: str = "lot_id",
    stratify_col: str = "y_any_defect",
    n_splits: int = 5,
    seed: int = 42,
) -> list[SplitIndices]:
    """StratifiedGroupKFold splitting train/cal vs test cleanly by lot_id."""
    y = df[stratify_col].to_numpy() if stratify_col in df.columns else np.zeros(len(df), dtype=int)
    groups = df[group_col].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits: list[SplitIndices] = []
    for fold_idx, (tr_cal_idx, test_idx) in enumerate(sgkf.split(df, y, groups)):
        sub_df = df.iloc[tr_cal_idx]
        sub_groups = sub_df[group_col].to_numpy()
        sub_y = y[tr_cal_idx]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + fold_idx)
        in_tr_rel, in_cal_rel = next(inner.split(sub_df, sub_y, sub_groups))
        train_idx = tr_cal_idx[in_tr_rel]
        cal_idx = tr_cal_idx[in_cal_rel]
        sp = SplitIndices(f"group_kfold_{fold_idx}", train_idx, cal_idx, test_idx)
        assert_zero_group_overlap(df, sp, group_col)
        splits.append(sp)
    return splits


def make_holdout_domain_split(
    df: pd.DataFrame,
    domain_col: str,
    holdout_values: list[str],
    group_col: str = "lot_id",
    cal_frac: float = 0.20,
    seed: int = 42,
    name: str | None = None,
) -> SplitIndices:
    """Leave-One-Style-Out (LOGO) or Leave-One-Fabric-Out (LOFO) split with lot-safe train/cal split."""
    is_test = df[domain_col].isin(holdout_values)
    test_idx = np.where(is_test)[0]
    tr_cal_idx = np.where(~is_test)[0]

    sub_df = df.iloc[tr_cal_idx]
    unique_lots = sub_df[group_col].unique()
    rng = np.random.default_rng(seed)
    shuffled_lots = rng.permutation(unique_lots)
    n_cal_lots = max(1, int(round(len(shuffled_lots) * cal_frac)))
    cal_lots = set(shuffled_lots[:n_cal_lots])

    cal_mask = sub_df[group_col].isin(cal_lots).to_numpy()
    cal_idx = tr_cal_idx[cal_mask]
    train_idx = tr_cal_idx[~cal_mask]

    sp = SplitIndices(name or f"leave_{domain_col}_out", train_idx, cal_idx, test_idx)
    assert_zero_group_overlap(df, sp, group_col)
    return sp


# ---------------------------------------------------------------------------------------------
# v2 benchmark protocol helpers
def make_dev_test_split(df: pd.DataFrame, dev_frac: float = 0.80, time_col: str = "timestamp", group_col: str = "lot_id") -> tuple[np.ndarray, np.ndarray]:
    """Chronological lot-level split: first `dev_frac` of lots = development (CV, tuning, calibration), rest = FINAL TEST."""
    lot_times = df.groupby(group_col)[time_col].min().sort_values()
    lots = lot_times.index.to_numpy()
    n_dev = int(round(len(lots) * dev_frac))
    dev_lots = set(lots[:n_dev])
    is_dev = df[group_col].isin(dev_lots).to_numpy()
    return np.where(is_dev)[0], np.where(~is_dev)[0]


def repeated_group_kfold(df: pd.DataFrame, idx: np.ndarray, n_splits: int = 5, seeds: tuple[int, ...] = (11, 22, 33),
                         group_col: str = "lot_id", stratify_col: str = "y_any_defect") -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Repeated StratifiedGroupKFold over positions `idx` (global row ids). Returns [repeat][fold] -> (train_ids, val_ids)."""
    sub = df.iloc[idx]
    y, g = sub[stratify_col].to_numpy(), sub[group_col].to_numpy()
    out = []
    for s in seeds:
        sg = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=s)
        out.append([(idx[a], idx[b]) for a, b in sg.split(sub, y, g)])
    return out


def domain_group_folds(df: pd.DataFrame, idx: np.ndarray, domain_col: str, n_folds: int | None = None, seed: int = 7) -> list[tuple[np.ndarray, np.ndarray, list[str]]]:
    """Leave-domain-group-out folds. n_folds=None -> leave ONE domain out per fold (LOFO for weave). Otherwise
    domains are shuffled into `n_folds` disjoint groups (LOGO over styles)."""
    sub = df.iloc[idx]
    doms = sorted(sub[domain_col].unique().tolist())
    if n_folds is None or n_folds >= len(doms):
        groups = [[d] for d in doms]
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(doms).tolist()
        groups = [perm[i::n_folds] for i in range(n_folds)]
    res = []
    for g in groups:
        te = sub[domain_col].isin(g).to_numpy()
        res.append((idx[~te], idx[te], list(g)))
    return res
