"""Shared calibrated scorer used by facade, fusion, recourse and BO.

Every consumer of Stage-1 risk MUST go through TabularScorer.predict so that risks come from the same production ensemble
(mean logit of CatBoost/LightGBM/LR_eng/TabM when the bundle has `components`, TabM only for legacy v1 bundles) and pass
through the SAME calibration map (Venn-Abers when the bundle has `calibrators`, temperature scaling otherwise).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from src.schemas.data_contracts import STAGE1_DEFECT_TARGETS
from src.tabular.models_tabm import MultiTaskTabM
from src.uncertainty.calibration import apply_temperature_scaling
from src.utils.config import ROOT_DIR, load_all_configs


def build_tabm_from_cfg(prep: Any, t_cfg: dict[str, Any], device: str) -> MultiTaskTabM:
    return MultiTaskTabM(
        bin_edges=prep.bin_edges, cat_cardinalities=prep.cat_cardinalities, n_defect_tasks=len(STAGE1_DEFECT_TARGETS), n_cont_targets=2,
        n_quantiles=len(t_cfg["quantiles"]), k_ensemble=int(t_cfg["k_ensemble"]), plr_d_embedding=int(t_cfg["plr_d_embedding"]),
        plr_sigma=float(t_cfg["plr_sigma"]), cat_d_embedding=int(t_cfg["cat_d_embedding"]), hidden_dims=tuple(t_cfg["hidden_dims"]),
        dropout=float(t_cfg["dropout"]),
    ).to(device)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class TabularScorer:
    """Calibrated Stage-1 scorer. `bundle` is artifacts/checkpoints/tabular_bundle.pkl."""

    def __init__(self, bundle: dict[str, Any], tabm: MultiTaskTabM, device: str) -> None:
        self.bundle = bundle
        self.prep = bundle["prep"]
        self.tabm = tabm.eval()
        self.device = device
        self.temps = np.asarray(bundle["temps"], dtype=np.float64)
        self.calibrators = bundle.get("calibrators")
        self.components = bundle.get("components")  # {"CatBoost_tuned": models, "LightGBM_tuned": ..., "LR_eng": ...}

    @classmethod
    def from_disk(cls, device: str | None = None) -> "TabularScorer":
        import io
        import pickle

        from src.utils.config import get_device

        device = device or get_device(True)
        cfgs = load_all_configs()
        class DeviceUnpickler(pickle.Unpickler):
            # Bundled trusted sklearn/PyTorch objects may contain CUDA tensors.
            def find_class(self, module, name):
                if module == "torch.storage" and name == "_load_from_bytes":
                    return lambda data: torch.load(io.BytesIO(data), map_location=device, weights_only=False)
                return super().find_class(module, name)

        with open(ROOT_DIR / "artifacts" / "checkpoints" / "tabular_bundle.pkl", "rb") as f:
            bundle = DeviceUnpickler(f).load()
        ood = bundle.get("ood_suite")
        if ood is not None and hasattr(ood, "device"):
            ood.device = device
            for value in vars(ood).values():
                if isinstance(value, torch.nn.Module):
                    value.to(device)
        t_cfg = bundle.get("tabm_cfg") or cfgs["tabular_tabm"]["tabm"]
        tabm = build_tabm_from_cfg(bundle["prep"], t_cfg, device)
        tabm.load_state_dict(torch.load(ROOT_DIR / "artifacts" / "checkpoints" / "tabm_temporal.pt", map_location=device))
        return cls(bundle, tabm, device)

    def calibrate_logits(self, logits: np.ndarray) -> dict[str, np.ndarray]:
        if self.calibrators is not None:
            ps, los, his = [], [], []
            for k, cal in enumerate(self.calibrators):
                p, lo, hi = cal.predict(logits[:, k])
                ps.append(p), los.append(lo), his.append(hi)
            return {"prob": np.column_stack(ps), "prob_lo": np.column_stack(los), "prob_hi": np.column_stack(his)}
        p = apply_temperature_scaling(logits, self.temps)
        return {"prob": p, "prob_lo": p, "prob_hi": p}

    def predict(self, df: pd.DataFrame) -> dict[str, Any]:
        xn, xc = self.prep.transform_features(df)
        with torch.no_grad():
            out = self.tabm.predict_with_uncertainty(torch.tensor(xn, dtype=torch.float32, device=self.device), torch.tensor(xc, dtype=torch.long, device=self.device))
        raw = {k: v.detach().cpu().numpy() for k, v in out.items()}
        comp_p: dict[str, np.ndarray] = {"TabM": raw["probs_mean"]}
        if self.components:
            from src.tabular.zoo import predict_component

            for nm, mdl in self.components.items():
                comp_p[nm] = predict_component(nm, mdl, df)
            logit = np.mean([_logit(p) for p in comp_p.values()], axis=0)
        else:
            logit = raw["logits_mean"]
        cal = self.calibrate_logits(logit)
        stack = np.stack(list(comp_p.values()), axis=0)
        return {
            "logit": logit, "prob": cal["prob"], "prob_lo": cal["prob_lo"], "prob_hi": cal["prob_hi"],
            "prob_uncalibrated": 1 / (1 + np.exp(-logit)), "component_probs": comp_p,
            "epistemic_mi": raw["epistemic_mi"], "epistemic_std": stack.std(axis=0) if stack.shape[0] > 1 else raw["epistemic_std"],
            "quantiles_phys": self.prep.inverse_cont_targets(raw["quantiles_mean"]), "x_num": xn, "x_cat": xc,
        }
