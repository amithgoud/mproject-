"""The Streamlit sample list can outlive the backend's in-memory data."""
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from app import backend


@pytest.mark.parametrize("labels_first", [False, True])
def test_cached_sample_after_backend_reload(monkeypatch, labels_first):
    frame = pd.DataFrame({
        "seam_id": ["A", "B", "A"],
        "stitch_idx": [2, 1, 1],
        "y_seam_anomaly": [1, 0, 1],
        "style_id": ["shirt", "pants", "shirt"],
        "y_stitch_anomaly": [1, 0, 0],
        **{name: [i + 10, 99, i] for i, name in enumerate(backend.CHANNELS)},
    })
    read = Mock(return_value=frame)
    monkeypatch.setattr(backend.pd, "read_parquet", read)
    monkeypatch.setattr(backend, "_A", {})
    seam_id = backend.telemetry_samples()["items"][0][0]
    backend._A.clear()
    read.reset_mock()
    if labels_first:
        backend.telemetry_stitch_labels(seam_id)
    np.testing.assert_array_equal(backend.telemetry_seam(seam_id),
                                  [[0, 1, 2, 3], [10, 11, 12, 13]])
    np.testing.assert_array_equal(backend.telemetry_stitch_labels(seam_id), [0, 1])
    read.assert_called_once()
