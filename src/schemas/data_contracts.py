"""Strict Stage 1/2/3 data contracts, causal stage isolation, and OEM limit validator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.utils.config import CONFIGS_DIR, load_yaml

STAGE1_IDENTIFIERS: tuple[str, ...] = (
    "record_id",
    "lot_id",
    "garment_id",
    "style_id",
    "operator_shift",
    "timestamp",
    "data_origin",
    "is_synthetic",
)

STAGE1_IMMUTABLE_CONTEXT: tuple[str, ...] = (
    "garment_type",
    "seam_type",
    "stitch_type",
    "fabric_weave",
    "fabric_gsm",
    "fabric_stretch_pct",
    "ply_count",
    "thread_tex",
    "ambient_temp_c",
    "ambient_rh_pct",
)

STAGE1_CONTROLLABLE: tuple[str, ...] = (
    "machine_speed_spm",
    "upper_tension_cn",
    "bobbin_tension_cn",
    "stitch_density_spi",
    "presser_foot_pressure_n",
    "needle_size_nm",
    "needle_point_type",
    "needle_hours_used",
)

STAGE1_FEATURES: tuple[str, ...] = STAGE1_IMMUTABLE_CONTEXT + STAGE1_CONTROLLABLE

STAGE1_DEFECT_TARGETS: tuple[str, ...] = (
    "y_skipped_stitch",
    "y_open_seam",
    "y_fabric_damage",
    "y_uneven_stitching",
)

STAGE1_CONTINUOUS_TARGETS: tuple[str, ...] = (
    "y_seam_strength_n",
    "y_aql_defect_rate",
)

STAGE2_TELEMETRY_FORBIDDEN_IN_STAGE1: frozenset[str] = frozenset(
    {
        "bobbin_tension_raw",
        "upper_tension_raw",
        "motor_current_ma",
        "needle_bar_vib_rms",
        "y_stitch_anomaly",
        "y_bobbin_runout_warn",
        "tcn_anomaly_score",
    }
)

STAGE3_VISION_FORBIDDEN_IN_STAGE1: frozenset[str] = frozenset(
    {
        "yolo_defect_prob",
        "dinomaly_anomaly_score",
        "dssim_score",
        "image_defect_label",
        "visual_defect_box_count",
    }
)


ORACLE_FORBIDDEN_PREFIXES: tuple[str, ...] = ("p_true_", "p_feat_", "y_true_", "p_obs_", "wear_", "tens_off", "feed_slip", "lint", "machine_id", "imb_true", "rown_")


def assert_stage1_causal_isolation(feature_columns: list[str] | tuple[str, ...]) -> None:
    """Raise ValueError if any Stage 2 telemetry, Stage 3 vision, or target/ID column leaks into Stage 1 features."""
    col_set = set(feature_columns)
    leaked_s2 = col_set & STAGE2_TELEMETRY_FORBIDDEN_IN_STAGE1
    leaked_s3 = col_set & STAGE3_VISION_FORBIDDEN_IN_STAGE1
    leaked_targets = col_set & (set(STAGE1_DEFECT_TARGETS) | set(STAGE1_CONTINUOUS_TARGETS))
    leaked_ids = col_set & set(STAGE1_IDENTIFIERS)
    leaked_oracle = {c for c in col_set if c.startswith(ORACLE_FORBIDDEN_PREFIXES)}
    if leaked_oracle:
        raise ValueError(f"Oracle/latent columns leaked into Stage 1 features: {sorted(leaked_oracle)}")
    if leaked_s2 or leaked_s3 or leaked_targets or leaked_ids:
        raise ValueError(
            "Causal stage isolation violation detected! "
            f"Stage2={sorted(leaked_s2)}, Stage3={sorted(leaked_s3)}, "
            f"Targets={sorted(leaked_targets)}, IDs={sorted(leaked_ids)}"
        )


def validate_stage1_dataframe(df: pd.DataFrame) -> None:
    """Validate required columns, provenance flags, and non-null constraints on Stage 1 dataframe."""
    required = (
        list(STAGE1_IDENTIFIERS)
        + list(STAGE1_FEATURES)
        + list(STAGE1_DEFECT_TARGETS)
        + list(STAGE1_CONTINUOUS_TARGETS)
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Stage 1 dataframe missing required columns: {missing}")
    if df["is_synthetic"].isna().any():
        raise ValueError("Column 'is_synthetic' must be explicitly boolean with no nulls.")
    if df["lot_id"].isna().any() or df["style_id"].isna().any():
        raise ValueError("Split keys 'lot_id' and 'style_id' cannot contain nulls.")


@dataclass(frozen=True)
class OEMValidationResult:
    """Structured result of checking candidate settings against configs/oem_limits.yaml."""

    is_valid: bool
    violations: list[str]
    applied_profile: str


class OEMLimitValidator:
    """Shared deterministic OEM bounds & needle-thread compatibility checker."""

    def __init__(self, oem_config_path: str | None = None) -> None:
        cfg_path = oem_config_path or (CONFIGS_DIR / "oem_limits.yaml")
        self.cfg: dict[str, Any] = load_yaml(cfg_path)

    def _resolve_profile(self, row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        weave = str(row.get("fabric_weave", "")).lower()
        gsm = float(row.get("fabric_gsm", 180.0))
        stretch = float(row.get("fabric_stretch_pct", 2.0))
        overrides = self.cfg.get("fabric_category_overrides", {})

        for name, rule in overrides.items():
            weaves = [w.lower() for w in rule.get("weaves", [])]
            if weave in weaves:
                return name, rule
            if "max_gsm" in rule and gsm < float(rule["max_gsm"]):
                return name, rule
            if "min_stretch_pct" in rule and stretch >= float(rule["min_stretch_pct"]):
                return name, rule
            if "min_gsm" in rule and gsm >= float(rule["min_gsm"]):
                return name, rule
        return "global_default", {}

    def get_effective_bounds(self, context_row: dict[str, Any]) -> dict[str, tuple[float, float]]:
        """Return effective [min, max] bounds for controllable continuous parameters."""
        _, profile = self._resolve_profile(context_row)
        global_b = self.cfg["global_bounds"]
        cont_keys = (
            "machine_speed_spm",
            "upper_tension_cn",
            "bobbin_tension_cn",
            "stitch_density_spi",
            "presser_foot_pressure_n",
            "needle_hours_used",
        )
        bounds: dict[str, tuple[float, float]] = {}
        for k in cont_keys:
            g_min = float(global_b[k]["min"])
            g_max = float(global_b[k]["max"])
            p_rule = profile.get(k, {})
            bounds[k] = (
                max(g_min, float(p_rule.get("min", g_min))),
                min(g_max, float(p_rule.get("max", g_max))),
            )
        return bounds

    def validate(
        self,
        candidate: dict[str, Any],
        baseline: dict[str, Any] | None = None,
    ) -> OEMValidationResult:
        """Validate a proposed machine configuration against global, fabric-specific, step-delta, and needle-thread rules."""
        violations: list[str] = []
        profile_name, profile = self._resolve_profile(candidate)
        bounds = self.get_effective_bounds(candidate)
        global_b = self.cfg["global_bounds"]

        for param, (lo, hi) in bounds.items():
            if param in candidate and candidate[param] is not None:
                val = float(candidate[param])
                if val < lo - 1e-6 or val > hi + 1e-6:
                    violations.append(f"{param}={val:.2f} outside [{lo:.2f}, {hi:.2f}] ({profile_name})")

        # Step delta validation if baseline is given
        if baseline is not None:
            for param, rule in global_b.items():
                if "max_step_delta" in rule and param in candidate and param in baseline:
                    delta = abs(float(candidate[param]) - float(baseline[param]))
                    max_d = float(rule["max_step_delta"])
                    if delta > max_d + 1e-6:
                        violations.append(f"|delta {param}|={delta:.2f} exceeds max_step_delta={max_d:.2f}")

        # Needle size check
        if "needle_size_nm" in candidate and candidate["needle_size_nm"] is not None:
            nm = int(round(float(candidate["needle_size_nm"])))
            allowed_nm = profile.get("allowed_needle_size_nm", global_b["needle_size_nm"]["allowed_values"])
            if nm not in [int(x) for x in allowed_nm]:
                violations.append(f"needle_size_nm={nm} not in allowed {allowed_nm} for {profile_name}")

            # Needle vs thread Tex compatibility
            nt_map = self.cfg.get("needle_thread_compatibility", {})
            if str(nm) in nt_map and "thread_tex" in candidate and candidate["thread_tex"] is not None:
                tex = float(candidate["thread_tex"])
                t_min = float(nt_map[str(nm)]["min_tex"])
                t_max = float(nt_map[str(nm)]["max_tex"])
                if tex < t_min - 1e-6 or tex > t_max + 1e-6:
                    violations.append(
                        f"thread_tex={tex:.1f} incompatible with needle_size_nm={nm} (allowed [{t_min}, {t_max}])"
                    )

        # Needle point check for stretch fabrics
        if "required_needle_points" in profile and "needle_point_type" in candidate:
            pt = str(candidate["needle_point_type"])
            req_pts = profile["required_needle_points"]
            if pt not in req_pts:
                violations.append(f"needle_point_type={pt} not in {req_pts} for {profile_name}")

        return OEMValidationResult(
            is_valid=(len(violations) == 0),
            violations=violations,
            applied_profile=profile_name,
        )
