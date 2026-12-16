"""Strictly causal sewing telemetry normalization (fixing Paper 8 future min-max leakage)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CHANNELS: tuple[str, ...] = (
    "bobbin_tension_raw",
    "upper_tension_raw",
    "motor_current_ma",
    "needle_bar_vib_rms",
)


@dataclass
class CausalTelemetryNormalizer:
    """Normalizes each seam using ONLY its initial k=10 stitches and frozen train-fold IQR."""

    baseline_k: int = 10
    train_iqr: np.ndarray | None = None

    def fit(self, train_sequences: np.ndarray) -> "CausalTelemetryNormalizer":
        """Fit global IQR strictly on training seams after causal initial-k baseline subtraction."""
        # train_sequences: [N_seams, L, C]
        b_med = np.median(train_sequences[:, : self.baseline_k, :], axis=1, keepdims=True)
        centered = train_sequences - b_med
        flat = centered.reshape(-1, centered.shape[-1])
        q75 = np.quantile(flat, 0.75, axis=0)
        q25 = np.quantile(flat, 0.25, axis=0)
        self.train_iqr = np.maximum(1e-3, q75 - q25).astype(np.float32)
        return self

    def transform(self, sequences: np.ndarray) -> np.ndarray:
        """Apply strictly causal normalization (future stitches >= k never affect baseline)."""
        assert self.train_iqr is not None
        b_med = np.median(sequences[:, : self.baseline_k, :], axis=1, keepdims=True)
        normed = (sequences - b_med) / self.train_iqr.reshape(1, 1, -1)
        return np.clip(normed, -15.0, 15.0).astype(np.float32)


def extract_seam_tensors(
    tel_df: pd.DataFrame,
    seam_len: int = 86,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """Pivot telemetry dataframe into (X [N, L, C], y_seam [N], y_stitch [N, L], seam_ids, lot_ids)."""
    tel_sorted = tel_df.sort_values(["seam_id", "stitch_idx"])
    grouped = tel_sorted.groupby("seam_id", sort=False)

    seqs, y_seam, y_stitch, seam_ids, lot_ids = [], [], [], [], []
    for sid, grp in grouped:
        if len(grp) < seam_len:
            continue
        g = grp.iloc[:seam_len]
        seqs.append(g[list(CHANNELS)].to_numpy(dtype=np.float32))
        y_seam.append(int(g["y_seam_anomaly"].iloc[0]))
        y_stitch.append(g["y_stitch_anomaly"].to_numpy(dtype=np.float32))
        seam_ids.append(str(sid))
        lot_ids.append(str(g["lot_id"].iloc[0]))

    return (
        np.stack(seqs, axis=0),
        np.array(y_seam, dtype=np.int64),
        np.stack(y_stitch, axis=0),
        seam_ids,
        lot_ids,
    )
