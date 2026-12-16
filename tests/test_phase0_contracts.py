"""Phase 0 contract, stage isolation, and OEM limit tests."""
from __future__ import annotations

import pandas as pd
import pytest

from src.schemas.data_contracts import (
    OEMLimitValidator,
    STAGE1_FEATURES,
    assert_stage1_causal_isolation,
    validate_stage1_dataframe,
)


def test_stage1_causal_isolation_passes_clean_features() -> None:
    assert_stage1_causal_isolation(STAGE1_FEATURES)


def test_stage1_causal_isolation_blocks_telemetry_and_vision() -> None:
    with pytest.raises(ValueError, match="Causal stage isolation"):
        assert_stage1_causal_isolation(list(STAGE1_FEATURES) + ["bobbin_tension_raw"])
    with pytest.raises(ValueError, match="Causal stage isolation"):
        assert_stage1_causal_isolation(list(STAGE1_FEATURES) + ["yolo_defect_prob"])
    with pytest.raises(ValueError, match="Causal stage isolation"):
        assert_stage1_causal_isolation(list(STAGE1_FEATURES) + ["y_skipped_stitch"])


def test_oem_limit_validator_fabric_profiles() -> None:
    validator = OEMLimitValidator()
    # Valid delicate satin config
    ok_row = {
        "fabric_weave": "satin",
        "fabric_gsm": 110.0,
        "fabric_stretch_pct": 2.0,
        "thread_tex": 24.0,
        "machine_speed_spm": 2800.0,
        "upper_tension_cn": 90.0,
        "bobbin_tension_cn": 22.0,
        "stitch_density_spi": 13.0,
        "presser_foot_pressure_n": 24.0,
        "needle_size_nm": 80,
        "needle_point_type": "R_round",
        "needle_hours_used": 2.0,
    }
    res_ok = validator.validate(ok_row)
    assert res_ok.is_valid, f"Unexpected violations: {res_ok.violations}"

    # Invalid speed + needle Nm for delicate satin
    bad_row = dict(ok_row)
    bad_row["machine_speed_spm"] = 4400.0
    bad_row["needle_size_nm"] = 110
    res_bad = validator.validate(bad_row)
    assert not res_bad.is_valid
    assert len(res_bad.violations) >= 2


def test_stage1_dataframe_requires_explicit_synthetic_flag() -> None:
    df = pd.DataFrame(
        [
            {
                "record_id": "R1",
                "lot_id": "L1",
                "garment_id": "G1",
                "style_id": "S1",
                "operator_shift": "A",
                "timestamp": pd.Timestamp("2026-01-01"),
                "data_origin": "synthetic_prior",
                "is_synthetic": True,
                "garment_type": "shirt",
                "seam_type": "SSa",
                "stitch_type": "301",
                "fabric_weave": "plain",
                "fabric_gsm": 130.0,
                "fabric_stretch_pct": 2.0,
                "ply_count": 2,
                "thread_tex": 30.0,
                "ambient_temp_c": 24.0,
                "ambient_rh_pct": 55.0,
                "machine_speed_spm": 3000.0,
                "upper_tension_cn": 100.0,
                "bobbin_tension_cn": 25.0,
                "stitch_density_spi": 12.0,
                "presser_foot_pressure_n": 28.0,
                "needle_size_nm": 80,
                "needle_point_type": "R_round",
                "needle_hours_used": 1.5,
                "y_skipped_stitch": 0,
                "y_open_seam": 0,
                "y_fabric_damage": 0,
                "y_uneven_stitching": 0,
                "y_seam_strength_n": 280.0,
                "y_aql_defect_rate": 0.01,
            }
        ]
    )
    validate_stage1_dataframe(df)
