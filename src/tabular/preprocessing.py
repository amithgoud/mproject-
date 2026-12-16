"""Fold-safe Stage 1 tabular preprocessor with causal isolation enforcement."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.schemas.data_contracts import (
    STAGE1_CONTINUOUS_TARGETS,
    STAGE1_DEFECT_TARGETS,
    STAGE1_FEATURES,
    assert_stage1_causal_isolation,
)

CATEGORICAL_COLS: tuple[str, ...] = (
    "garment_type",
    "seam_type",
    "stitch_type",
    "fabric_weave",
    "needle_size_nm",
    "needle_point_type",
)

NUMERIC_COLS: tuple[str, ...] = tuple(
    c for c in STAGE1_FEATURES if c not in CATEGORICAL_COLS
)


@dataclass
class TabularStage1Preprocessor:
    """Fits strictly on train split; maps unseen categories to UNK index 0."""

    n_bins: int = 48
    cat_maps: dict[str, dict[str, int]] = field(default_factory=dict)
    cat_cardinalities: list[int] = field(default_factory=list)
    num_medians: np.ndarray | None = None
    num_scaler: StandardScaler = field(default_factory=StandardScaler)
    cont_target_scaler: StandardScaler = field(default_factory=StandardScaler)
    bin_edges: list[np.ndarray] = field(default_factory=list)

    def fit(self, train_df: pd.DataFrame) -> "TabularStage1Preprocessor":
        assert_stage1_causal_isolation(STAGE1_FEATURES)
        self.cat_maps = {}
        self.cat_cardinalities = []
        for col in CATEGORICAL_COLS:
            uniq = sorted(train_df[col].astype(str).unique().tolist())
            mapping = {val: idx + 1 for idx, val in enumerate(uniq)}  # 0 reserved for UNK
            self.cat_maps[col] = mapping
            self.cat_cardinalities.append(len(uniq) + 1)

        x_num_raw = train_df[list(NUMERIC_COLS)].astype(np.float32).to_numpy()
        self.num_medians = np.nanmedian(x_num_raw, axis=0)
        x_num_imp = np.where(np.isnan(x_num_raw), self.num_medians, x_num_raw)
        x_scaled = self.num_scaler.fit_transform(x_num_imp)

        # Compute quantile bin edges on train only for PLR piecewise-linear encoding
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)
        self.bin_edges = []
        for j in range(x_scaled.shape[1]):
            edges = np.quantile(x_scaled[:, j], qs).astype(np.float32)
            # Ensure strictly increasing or fallback to linear span
            if np.unique(edges).size < 3:
                lo, hi = float(x_scaled[:, j].min()), float(x_scaled[:, j].max()) + 1e-4
                edges = np.linspace(lo, hi, self.n_bins + 1, dtype=np.float32)
            self.bin_edges.append(edges)

        y_cont = train_df[list(STAGE1_CONTINUOUS_TARGETS)].astype(np.float32).to_numpy()
        self.cont_target_scaler.fit(y_cont)
        return self

    def transform_features(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (x_num_scaled [N, D_num], x_cat_idx [N, D_cat])."""
        x_num_raw = df[list(NUMERIC_COLS)].astype(np.float32).to_numpy()
        x_num_imp = np.where(np.isnan(x_num_raw), self.num_medians, x_num_raw)
        x_num_scaled = self.num_scaler.transform(x_num_imp).astype(np.float32)

        cat_arrays = []
        for col in CATEGORICAL_COLS:
            mapping = self.cat_maps[col]
            codes = df[col].astype(str).map(lambda v: mapping.get(v, 0)).to_numpy(dtype=np.int64)
            cat_arrays.append(codes)
        x_cat = np.stack(cat_arrays, axis=1)
        return x_num_scaled, x_cat

    def transform_targets(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (y_bin [N, K], y_cont_scaled [N, C])."""
        y_bin = df[list(STAGE1_DEFECT_TARGETS)].astype(np.float32).to_numpy()
        y_cont_raw = df[list(STAGE1_CONTINUOUS_TARGETS)].astype(np.float32).to_numpy()
        y_cont_scaled = self.cont_target_scaler.transform(y_cont_raw).astype(np.float32)
        return y_bin, y_cont_scaled

    def inverse_cont_targets(self, y_cont_scaled: np.ndarray) -> np.ndarray:
        """Convert standardized continuous predictions back to physical units (Newtons, AQL rate)."""
        mean = self.cont_target_scaler.mean_.astype(y_cont_scaled.dtype)
        scale = self.cont_target_scaler.scale_.astype(y_cont_scaled.dtype)
        if y_cont_scaled.ndim == 2:
            return y_cont_scaled * scale[None, :] + mean[None, :]
        if y_cont_scaled.ndim == 3:
            return y_cont_scaled * scale[None, :, None] + mean[None, :, None]
        raise ValueError(f"Unsupported shape for inverse_cont_targets: {y_cont_scaled.shape}")

    def to_flat_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """One-hot + scaled dataframe for GBDT/sklearn/EconML baselines (strictly Stage 1 features)."""
        x_num, _ = self.transform_features(df)
        out: dict[str, Any] = {col: x_num[:, j] for j, col in enumerate(NUMERIC_COLS)}
        for col in CATEGORICAL_COLS:
            mapping = self.cat_maps[col]
            vals = df[col].astype(str)
            for cat_val in sorted(mapping.keys()):
                out[f"{col}__{cat_val}"] = (vals == cat_val).astype(np.float32).to_numpy()
        return pd.DataFrame(out, index=df.index)
