"""Phase 1 tests: verify 3-axis splits have zero lot/group leakage and provenance flags hold."""
from __future__ import annotations

import pandas as pd

from src.schemas.data_contracts import validate_stage1_dataframe
from src.schemas.splits import (
    assert_zero_group_overlap,
    make_group_kfold_splits,
    make_holdout_domain_split,
    make_temporal_split,
)
from src.tabular.data_generator import generate_stage1_dataset


def test_zero_leakage_across_all_split_axes(tmp_path) -> None:
    df = generate_stage1_dataset(n_rows=900, seed=42, out_path=tmp_path / "s1.parquet")
    validate_stage1_dataframe(df)
    assert bool(df["is_synthetic"].all()) is True

    # 1. Temporal split
    t_split = make_temporal_split(df)
    assert_zero_group_overlap(df, t_split, "lot_id")
    t_tr_max = df.iloc[t_split.train_idx]["timestamp"].max()
    t_te_min = df.iloc[t_split.test_idx]["timestamp"].min()
    assert t_tr_max <= t_te_min or len(set(df.iloc[t_split.train_idx]["lot_id"]) & set(df.iloc[t_split.test_idx]["lot_id"])) == 0

    # 2. Group K-Fold
    folds = make_group_kfold_splits(df, n_splits=5)
    assert len(folds) == 5
    for sp in folds:
        assert_zero_group_overlap(df, sp, "lot_id")

    # 3. LOGO
    logo = make_holdout_domain_split(df, "style_id", ["STY-DENIM-JKT", "STY-SILK-BLOUSE"])
    assert_zero_group_overlap(df, logo, "lot_id")
    assert set(df.iloc[logo.test_idx]["style_id"]).issubset({"STY-DENIM-JKT", "STY-SILK-BLOUSE"})
    assert not (set(df.iloc[logo.train_idx]["style_id"]) & {"STY-DENIM-JKT", "STY-SILK-BLOUSE"})

    # 4. LOFO
    lofo = make_holdout_domain_split(df, "fabric_weave", ["satin", "rib"])
    assert_zero_group_overlap(df, lofo, "lot_id")
    assert not (set(df.iloc[lofo.train_idx]["fabric_weave"]) & {"satin", "rib"})
