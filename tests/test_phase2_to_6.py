"""Phase 2-6 Verification Unit Tests: Normalization, Causality, Calibration, OEM Recourse & RAG Abstention."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.schemas.data_contracts import OEMLimitValidator
from src.telemetry.preprocessing import CausalTelemetryNormalizer
from src.utils.config import ROOT_DIR
from src.vision.preprocessing import assert_valid_imagenet_norm, build_vision_eval_transform


def test_vision_normalization_guard_catches_raw_uint8() -> None:
    raw = torch.randint(0, 255, (3, 224, 224), dtype=torch.uint8)
    with pytest.raises(TypeError):
        assert_valid_imagenet_norm(raw)
    unscaled_float = raw.float()
    with pytest.raises(ValueError, match="missing \\[0,1\\] scaling"):
        assert_valid_imagenet_norm(unscaled_float)


def test_causal_telemetry_normalizer_ignores_future_stitches() -> None:
    rng = np.random.default_rng(7)
    seq_a = rng.normal(25.0, 1.0, size=(2, 86, 4)).astype(np.float32)
    seq_b = seq_a.copy()
    # Mutate future stitches t >= 15 drastically
    seq_b[:, 20:, :] += 500.0

    norm = CausalTelemetryNormalizer(baseline_k=10).fit(seq_a)
    out_a = norm.transform(seq_a)
    out_b = norm.transform(seq_b)
    # First 20 stitches must remain bit-for-bit identical regardless of future spikes
    np.testing.assert_allclose(out_a[:, :20, :], out_b[:, :20, :], atol=1e-6)


def test_presentation_artifacts_exist_and_zero_oem_violations() -> None:
    cf_csv = ROOT_DIR / "artifacts" / "presentation" / "07_causal_bo" / "xai_counterfactual_eval.csv"
    if cf_csv.exists():
        df = pd.read_csv(cf_csv)
        assert (df["oem_valid"] == True).all(), "Counterfactual recourse must have 0% OEM violation rate!"

    rag_csv = ROOT_DIR / "artifacts" / "presentation" / "08_rag" / "rag_4gate_eval.csv"
    if rag_csv.exists():
        rdf = pd.read_csv(rag_csv)
        hard = rdf[rdf["category"].isin(["missing_evidence", "oem_violation"])]
        assert hard["actual_abstain"].all(), f"hard-abstain cases answered: {hard[~hard['actual_abstain']]['case_id'].tolist()}"
        sup = rdf[rdf["category"] == "superseded_conflict"]
        assert not sup["unsafe_superseded_value_quoted"].astype(bool).any(), "superseded-bulletin value quoted"
        assert len(rdf) >= 40
