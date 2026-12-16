"""Grouped SHAP attribution & Constrained SCM-Aware Counterfactual Recourse (DiCE-style)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
import torch

from src.schemas.data_contracts import OEMLimitValidator
from src.tabular.models_tabm import MultiTaskTabM
from src.tabular.preprocessing import NUMERIC_COLS, TabularStage1Preprocessor


def compute_grouped_shap_importance(
    catboost_model: Any,
    X_flat: pd.DataFrame,
    max_samples: int = 500,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute exact TreeSHAP values and group importance by Machine vs Material vs Needle/Env."""
    sub = X_flat.iloc[:max_samples]
    explainer = shap.TreeExplainer(catboost_model)
    sv = explainer.shap_values(sub)
    if isinstance(sv, list):
        sv = sv[-1]
    mean_abs = np.abs(sv).mean(axis=0)

    def _group(col: str) -> str:
        if any(k in col for k in ("speed", "tension", "spi", "presser")):
            return "machine_controllable"
        if "needle" in col:
            return "needle_condition"
        if any(k in col for k in ("fabric", "thread", "ply", "seam", "stitch", "garment")):
            return "material_garment_context"
        return "environment"

    df_imp = pd.DataFrame(
        {
            "feature": sub.columns,
            "group": [_group(c) for c in sub.columns],
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    return df_imp, sv


def generate_constrained_counterfactual(
    sample_row: pd.Series,
    model: MultiTaskTabM,
    prep: TabularStage1Preprocessor,
    oem_validator: OEMLimitValidator,
    dml_edge_map: dict[str, dict[str, Any]] | None = None,
    device: str = "cuda",
    steps: int = 160,
    lr: float = 0.06,
    target_max_risk: float = 0.12,
) -> dict[str, Any]:
    """Optimize minimal feasible changes strictly on controllable numeric levers respecting OEM & causal constraints."""
    df_one = pd.DataFrame([sample_row])
    x_num0, x_cat0 = prep.transform_features(df_one)
    bounds = oem_validator.get_effective_bounds(sample_row.to_dict())

    # Identify mutable numeric indices (machine_speed_spm, upper_tension_cn, bobbin_tension_cn, spi, foot_pressure)
    mutable_cols = [
        "machine_speed_spm",
        "upper_tension_cn",
        "bobbin_tension_cn",
        "stitch_density_spi",
        "presser_foot_pressure_n",
    ]
    mut_indices = [NUMERIC_COLS.index(c) for c in mutable_cols]

    # Compute scaled min/max bounds matching StandardScaler
    means = prep.num_scaler.mean_
    scales = prep.num_scaler.scale_
    lo_scaled = torch.tensor(
        [(bounds[c][0] - means[idx]) / scales[idx] for c, idx in zip(mutable_cols, mut_indices)],
        dtype=torch.float32,
        device=device,
    )
    hi_scaled = torch.tensor(
        [(bounds[c][1] - means[idx]) / scales[idx] for c, idx in zip(mutable_cols, mut_indices)],
        dtype=torch.float32,
        device=device,
    )

    x_num_base = torch.tensor(x_num0, dtype=torch.float32, device=device)
    x_cat_t = torch.tensor(x_cat0, dtype=torch.long, device=device)
    delta = torch.zeros(len(mut_indices), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)

    # Causal direction sign weights from validated DML edges
    causal_dirs = []
    for c in mutable_cols:
        if dml_edge_map and c in dml_edge_map and dml_edge_map[c].get("validated", False):
            causal_dirs.append(float(np.sign(dml_edge_map[c]["ate_per_unit"])))
        else:
            causal_dirs.append(0.0)
    causal_dir_t = torch.tensor(causal_dirs, dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        init_out = model.predict_with_uncertainty(x_num_base, x_cat_t)
        init_risk = float(init_out["probs_mean"][0].max().item())

    for _ in range(steps):
        opt.zero_grad()
        x_cf = x_num_base.clone()
        new_mut = torch.clamp(x_num_base[0, mut_indices] + delta, lo_scaled, hi_scaled)
        x_cf[0, mut_indices] = new_mut
        logits, _, _ = model(x_cf, x_cat_t)
        probs = torch.sigmoid(logits).mean(dim=1)[0]  # [K]
        max_risk = probs.max()
        mean_risk = probs.mean()

        risk_loss = torch.relu(max_risk - target_max_risk) * 8.0 + mean_risk * 2.0
        l1_prox = 0.15 * torch.abs(new_mut - x_num_base[0, mut_indices]).sum()
        # Soft preference to move along validated DML causal reduction direction
        causal_pen = 0.05 * torch.relu(causal_dir_t * (new_mut - x_num_base[0, mut_indices])).sum()
        loss = risk_loss + l1_prox + causal_pen
        loss.backward()
        opt.step()

    with torch.no_grad():
        x_cf = x_num_base.clone()
        new_mut = torch.clamp(x_num_base[0, mut_indices] + delta, lo_scaled, hi_scaled)
        x_cf[0, mut_indices] = new_mut
        cf_out = model.predict_with_uncertainty(x_cf, x_cat_t)
        cf_risk = float(cf_out["probs_mean"][0].max().item())
        cf_raw = new_mut.cpu().numpy() * scales[mut_indices] + means[mut_indices]

    proposed = sample_row.to_dict()
    # Project controllable needle parameters into OEM compliance if baseline was invalid/worn
    _, profile = oem_validator._resolve_profile(proposed)
    if "required_needle_points" in profile and proposed.get("needle_point_type") not in profile["required_needle_points"]:
        proposed["needle_point_type"] = profile["required_needle_points"][0]
    nt_map = oem_validator.cfg.get("needle_thread_compatibility", {})
    allowed_nm = [int(v) for v in profile.get("allowed_needle_size_nm", [70, 80, 90, 100, 110])]
    tex = float(proposed.get("thread_tex", 30.0))
    compat_nm = [
        nm for nm in allowed_nm
        if str(nm) not in nt_map or (float(nt_map[str(nm)]["min_tex"]) - 1e-6 <= tex <= float(nt_map[str(nm)]["max_tex"]) + 1e-6)
    ]
    if compat_nm and int(round(float(proposed.get("needle_size_nm", compat_nm[0])))) not in compat_nm:
        proposed["needle_size_nm"] = compat_nm[0]
    if float(proposed.get("needle_hours_used", 0.0)) > 8.0:
        proposed["needle_hours_used"] = 0.0  # recommend fresh needle replacement

    changes: dict[str, dict[str, float | str]] = {}
    for ck in ("needle_point_type", "needle_size_nm", "needle_hours_used"):
        if proposed.get(ck) != sample_row.get(ck):
            changes[ck] = {"before": sample_row.get(ck), "after": proposed.get(ck)}

    for col, raw_val in zip(mutable_cols, cf_raw):
        old_val = float(sample_row[col])
        lo, hi = bounds[col]
        # Enforce hard OEM [lo, hi] bounds first; apply max_step_delta only when baseline is already in-bounds
        new_val = float(np.clip(raw_val, lo, hi))
        if lo <= old_val <= hi and col in oem_validator.cfg["global_bounds"]:
            md = oem_validator.cfg["global_bounds"][col].get("max_step_delta")
            if md is not None:
                new_val = float(np.clip(new_val, max(lo, old_val - float(md)), min(hi, old_val + float(md))))
        new_val = round(new_val, 2)
        if abs(new_val - old_val) > 0.05:
            proposed[col] = new_val
            changes[col] = {"before": round(old_val, 2), "after": new_val, "delta": round(new_val - old_val, 2)}

    # Recompute risk on exact OEM-projected proposed row
    prop_xn, prop_xc = prep.transform_features(pd.DataFrame([proposed]))
    with torch.no_grad():
        cf_out = model.predict_with_uncertainty(
            torch.tensor(prop_xn, dtype=torch.float32, device=device),
            torch.tensor(prop_xc, dtype=torch.long, device=device),
        )
        cf_risk = float(cf_out["probs_mean"][0].max().item())

    # Validate absolute OEM compliance on proposed row (skip step-delta fail when rescuing out-of-spec baseline)
    oem_check = oem_validator.validate(proposed, baseline=None)

    return {
        "initial_max_risk": round(init_risk, 4),
        "counterfactual_max_risk": round(cf_risk, 4),
        "risk_reduction": round(init_risk - cf_risk, 4),
        "valid_reduction": bool(cf_risk <= init_risk and oem_check.is_valid),
        "oem_valid": oem_check.is_valid,
        "oem_violations": oem_check.violations,
        "sparsity_l0": len(changes),
        "l1_scaled_distance": round(float(torch.abs(new_mut - x_num_base[0, mut_indices]).sum().item()), 4),
        "changes": changes,
        "proposed_row": proposed,
    }
