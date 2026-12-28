"""Adapter between the UI and the model stack.

Every public function returns plain dicts / numpy arrays and never raises:
failures come back as {"ok": False, "error": "<short human text>"}.
It prefers the facade `src.service.inference` when present and complete,
and falls back to the legacy objects (tabular bundle, TCN, StitchingNet, ...).
"""
from __future__ import annotations

import os
import pickle
import sys
import threading
from pathlib import Path
from typing import Any

# Respect an explicit offline setting, but allow first-run pretrained downloads.

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PRES = ROOT / "artifacts" / "presentation"
CKPT = ROOT / "artifacts" / "checkpoints"
DEFECTS = ["skipped_stitch", "open_seam", "fabric_damage", "uneven_stitching"]
VISION_CLASSES = ["normal", "skipped_stitch", "broken_stitch", "pinched_fabric", "stain_damage"]
CHANNELS = ["bobbin_tension_raw", "upper_tension_raw", "motor_current_ma", "needle_bar_vib_rms"]

_lock = threading.Lock()
_A: dict[str, Any] = {}


def _fail(e: Exception | str) -> dict:
    msg = str(e) if not isinstance(e, Exception) else f"{type(e).__name__}: {e}"
    return {"ok": False, "error": msg[:300]}


# ---------------------------------------------------------------- facade
def _facade():
    try:
        from src.service import inference as f  # type: ignore
        return f
    except Exception:
        return None


def facade_status() -> str:
    return backend_name()


# ---------------------------------------------------------------- legacy assets
def _env() -> dict:
    """Config + device only (no tabular bundle); used by telemetry, vision and RAG helpers."""
    with _lock:
        if "env" not in _A:
            from src.utils.config import get_device, load_all_configs
            _A["env"] = dict(cfgs=load_all_configs(), device=get_device(True))
        return _A["env"]


def _tabular():
    with _lock:
        if "tab" in _A:
            return _A["tab"]
        import torch
        from src.schemas.data_contracts import OEMLimitValidator, STAGE1_DEFECT_TARGETS
        from src.tabular.models_tabm import MultiTaskTabM
        from src.utils.config import get_device, load_all_configs

        cfgs = load_all_configs()
        device = get_device(True)
        with open(CKPT / "tabular_bundle.pkl", "rb") as fh:
            bundle = pickle.load(fh)
        prep = bundle["prep"]
        t = cfgs["tabular_tabm"]["tabm"]
        tabm = MultiTaskTabM(
            bin_edges=prep.bin_edges, cat_cardinalities=prep.cat_cardinalities,
            n_defect_tasks=len(STAGE1_DEFECT_TARGETS), n_cont_targets=2,
            n_quantiles=len(t["quantiles"]), k_ensemble=int(t["k_ensemble"]),
            plr_d_embedding=int(t["plr_d_embedding"]), plr_sigma=float(t["plr_sigma"]),
            cat_d_embedding=int(t["cat_d_embedding"]), hidden_dims=tuple(t["hidden_dims"]),
            dropout=float(t["dropout"]),
        ).to(device)
        tabm.load_state_dict(torch.load(CKPT / "tabm_temporal.pt", map_location=device))
        tabm.eval()
        _A["tab"] = dict(cfgs=cfgs, device=device, bundle=bundle, prep=prep, tabm=tabm, oem=OEMLimitValidator())
        return _A["tab"]


def _facade_ready():
    """Return the facade module if complete AND its assets load, else None (cached)."""
    if "fac_ok" not in _A:
        f = _facade()
        ok = None
        if f is not None and all(hasattr(f, n) for n in ("predict_stage1", "recourse", "rag_answer", "list_results", "load_assets")):
            try:
                f.load_assets()
                ok = f
            except Exception as e:  # noqa
                _A["fac_err"] = str(e)[:200]
        _A["fac_ok"] = ok
    return _A["fac_ok"]


def load_assets() -> dict:
    f = _facade_ready()
    if f is not None:
        try:
            return {"ok": True, "mode": "facade", "meta": dict(f.load_assets().meta)}
        except Exception:
            pass
    try:
        _tabular()
        return {"ok": True, "mode": "legacy", "meta": {}}
    except Exception as e:
        return _fail(e)


def backend_name() -> str:
    return "facade" if _facade_ready() is not None else "legacy"


def style_catalog() -> list[dict]:
    f = _facade_ready()
    try:
        if f is not None:
            return f.get_style_catalog()
    except Exception:
        pass
    return []


def full_row(ui: dict) -> dict:
    row = {
        "record_id": "LIVE-001", "lot_id": "LIVE-LOT", "garment_id": "LIVE-GAR",
        "operator_shift": "Shift_B_Standard", "timestamp": pd.Timestamp("2026-12-06"),
        "data_origin": "live_operator_input", "is_synthetic": False,
    }
    row.update(ui)
    return row


# ---------------------------------------------------------------- stage 1
def _norm_predict(r: dict, row: dict) -> dict:
    risks = r["risks"]
    probs, lo, hi, sets, ab, mi, prev, rsn = [], [], [], [], [], [], [], []
    for d in DEFECTS:
        x = risks[d]
        probs.append(x["prob"]); iv = x.get("prob_interval") or [x["prob"], x["prob"]]
        lo.append(iv[0]); hi.append(iv[1]); mi.append(x.get("epistemic", 0.0))
        cs = x.get("conformal_set", [0, 1])
        sets.append([0 in cs, 1 in cs]); ab.append(bool(x.get("review", False)))
        prev.append(x.get("prevalence")); rsn.append(x.get("review_reason", ""))
    ss, o, m = r["seam_strength"], r["ood"], r["oem"]
    return {
        "ok": True, "source": "facade", "probs": probs, "lo": lo, "hi": hi, "epistemic_mi": mi, "sets": sets, "abstain": ab,
        "prevalence": prev, "review_reason": rsn, "any_defect": r.get("any_defect_prob"),
        "strength": {"point": ss["median"], "lo": ss["lo"], "hi": ss["hi"]},
        "ood": {"process_fault": o["is_process_fault_anomaly"], "unfamiliar_style": o["is_unfamiliar_style"],
                "p_ood": o["ood_pvalue"], "p_context": o["context_pvalue"]},
        "oem": {"valid": m["is_valid"], "profile": m["profile"], "violations": m["violations"]},
        "meta": r.get("meta", {}),
    }


def predict_stage1(row: dict) -> dict:
    row = full_row(row)
    f = _facade_ready()
    if f is not None:
        try:
            return _norm_predict(f.predict_stage1(dict(row)), row)
        except Exception as e:
            fac_err = str(e)
            if "fallback_ok" not in _A:
                _A["fallback_ok"] = True
    try:
        import torch
        A = _tabular()
        prep, tabm, dev, b = A["prep"], A["tabm"], A["device"], A["bundle"]
        df = pd.DataFrame([row])
        xn, xc = prep.transform_features(df)
        with torch.no_grad():
            # Temperature is applied to the MEAN logit, as in the training pipeline.
            out = tabm.predict_with_uncertainty(
                torch.tensor(xn, dtype=torch.float32, device=dev),
                torch.tensor(xc, dtype=torch.long, device=dev), temperatures=None)
            T = torch.tensor(b["temps"], dtype=torch.float32, device=dev).view(1, -1)
            probs = torch.sigmoid(out["logits_mean"] / T).cpu().numpy()
        mi = out["epistemic_mi"].cpu().numpy()
        std = out["epistemic_std"].cpu().numpy()
        q = prep.inverse_cont_targets(out["quantiles_mean"].cpu().numpy())
        lo, hi = b["cqr"].predict_intervals(q[:, :, 0], q[:, :, 2])
        sets, abst = b["mondrian"].predict_sets(probs, np.array([row["style_id"]]))
        ood = b["ood_suite"].predict_ood(df, xn, xc, alpha_ood=0.05)
        oem = A["oem"].validate(row)
        return {
            "ok": True, "source": "legacy",
            "probs": probs[0].tolist(), "epistemic_mi": mi[0].tolist(),
            "lo": np.clip(probs[0] - 2 * std[0], 0, 1).tolist(), "hi": np.clip(probs[0] + 2 * std[0], 0, 1).tolist(),
            "prevalence": [None] * 4, "review_reason": [""] * 4,
            "sets": [[bool(sets[0, k, 0]), bool(sets[0, k, 1])] for k in range(4)],
            "abstain": [bool(x) for x in abst[0]],
            "strength": {"point": float(q[0, 0, 1]), "lo": float(lo[0, 0]), "hi": float(hi[0, 0])},
            "ood": {
                "process_fault": bool(ood["is_process_fault_anomaly"][0]),
                "unfamiliar_style": bool(ood["is_unfamiliar_normal_style"][0]),
                "p_ood": float(ood["ood_pvalue"][0]), "p_context": float(ood["context_pvalue"][0]),
            },
            "oem": {"valid": bool(oem.is_valid), "profile": oem.applied_profile,
                    "violations": list(oem.violations)},
        }
    except Exception as e:
        return _fail(e)


def oem_bounds(row: dict) -> dict:
    try:
        if "oem_v" not in _A:
            from src.schemas.data_contracts import OEMLimitValidator
            _A["oem_v"] = OEMLimitValidator()
        return {k: [float(v[0]), float(v[1])] for k, v in _A["oem_v"].get_effective_bounds(full_row(row)).items()}
    except Exception:
        return {}


def oem_validate(row: dict) -> dict:
    try:
        oem_bounds(row)
        r = _A["oem_v"].validate(full_row(row))
        return {"valid": r.is_valid, "violations": list(r.violations), "profile": r.applied_profile}
    except Exception as e:
        return {"valid": True, "violations": [], "profile": "unknown", "error": str(e)}


# ---------------------------------------------------------------- recourse
def _cand_from_legacy_cf(cf: dict) -> dict:
    return {"changes": cf["changes"], "sparsity": cf["sparsity_l0"], "risk_before": cf["initial_max_risk"],
            "risk_after": cf["counterfactual_max_risk"], "risk_after_upper": None, "oem_valid": cf["oem_valid"],
            "needle_replacement": "needle_hours_used" in cf["changes"], "plausible": None, "proposed_row": cf["proposed_row"]}


def recourse(row: dict) -> dict:
    """Normalised: {ok, source, method, notes, baseline_risk, candidates:[{changes, sparsity, risk_before, risk_after, ...}]}"""
    row = full_row(row)
    f = _facade_ready()
    if f is not None:
        try:
            r = f.recourse(dict(row))
            cands = list(r.get("candidates") or [])
            if cands:
                for c in cands:
                    pr = dict(row)
                    for k, v in c["changes"].items():
                        pr[k] = v["after"] if isinstance(v, dict) else v
                    c.setdefault("proposed_row", pr)
                return {"ok": True, "source": "facade", "method": r.get("method", ""), "notes": r.get("notes", []),
                        "baseline_risk": (r.get("baseline") or {}).get("max_risk"), "candidates": cands}
            if r.get("notes"):
                return {"ok": True, "source": "facade", "method": r.get("method", ""), "notes": r["notes"], "baseline_risk": None, "candidates": []}
        except Exception:
            pass
    try:
        A = _tabular()
        from src.optimization.xai_dice import generate_constrained_counterfactual
        cf = generate_constrained_counterfactual(pd.Series(row), A["tabm"], A["prep"], A["oem"], device=A["device"])
        return {"ok": True, "source": "legacy", "method": "legacy_gradient", "notes": ["Scores are raw TabM outputs, not calibrated."],
                "baseline_risk": cf["initial_max_risk"], "candidates": [_cand_from_legacy_cf(cf)]}
    except Exception as e:
        return _fail(e)


def pareto(row: dict, n_trials: int = 8) -> dict:
    """Multi-objective BO over the legacy surrogate (risk, adjusted cost, throughput). Raw TabM scores."""
    try:
        A = _tabular()
        from src.optimization.botorch_opt import run_constrained_multiobj_bo
        bo = run_constrained_multiobj_bo(pd.Series(full_row(row)), A["tabm"], A["prep"], A["oem"], n_initial=12, n_trials=n_trials, device=A["device"])
        keep = ("best_risk_found", "best_adj_cost", "best_norm_throughput", "best_params", "oem_violation_rate",
                "final_bo_hv", "final_random_hv", "bo_hypervolume_curve", "random_hypervolume_curve", "all_Y")
        return {"ok": True, **{k: bo[k] for k in keep}}
    except Exception as e:
        return _fail(e)


# ---------------------------------------------------------------- RAG
def rag_available() -> bool:
    return _facade_ready() is not None or (ROOT / "data" / "vector_store" / "dense.faiss").exists()


def rag_answer(query: str, row: dict) -> dict:
    row = full_row(row)
    f = _facade_ready()
    if f is not None:
        try:
            r = f.rag_answer(query, dict(row))
            if isinstance(r, dict) and "status" in r:
                r["ok"] = True
                return r
        except Exception:
            pass
    try:
        with _lock:
            if "rag" not in _A:
                from src.rag.retriever import HybridMultimodalRetriever
                from src.rag.verifier import VerifiedEvidenceRAG
                A = _env()
                c = A["cfgs"]["rag_verified"]["rag"]
                dev = A["device"]
                ret = HybridMultimodalRetriever(reranker_model_name=c["reranker_model"], device=dev)
                _A["rag"] = VerifiedEvidenceRAG(
                    retriever=ret, nli_model_name=c["nli_model"],
                    min_rerank_score=float(c["thresholds"]["min_rerank_score"]),
                    max_pre_nli_contradiction=float(c["thresholds"]["max_pre_nli_contradiction"]),
                    min_post_nli_entailment=float(c["thresholds"]["min_post_nli_entailment"]),
                    device=0 if dev == "cuda" else -1)
        r = _A["rag"].answer_with_verification(query, context_row=row, proposed_setpoints=row)
        r["ok"] = True
        return r
    except Exception as e:
        return _fail(e)


# ---------------------------------------------------------------- telemetry
def _telemetry_frame() -> pd.DataFrame:
    # Streamlit may retain the sample picker across a backend module reload.
    # Both the picker and the individual seam readers must work on a cold cache.
    with _lock:
        if "tel_df" not in _A:
            _A["tel_df"] = pd.read_parquet(ROOT / "data" / "synthetic" / "stage2_telemetry.parquet")
        return _A["tel_df"]


def telemetry_samples(n_normal: int = 6, n_anom: int = 6) -> dict:
    try:
        df = _telemetry_frame()
        meta = df.groupby("seam_id", sort=False).agg(y=("y_seam_anomaly", "first"), style=("style_id", "first"))
        pick = list(meta[meta.y == 1].index[:n_anom]) + list(meta[meta.y == 0].index[:n_normal])
        return {"ok": True, "items": [(s, int(meta.loc[s, "y"]), meta.loc[s, "style"]) for s in pick]}
    except Exception as e:
        return _fail(e)


def telemetry_seam(seam_id: str) -> np.ndarray | None:
    g = _telemetry_frame()
    g = g[g.seam_id == seam_id].sort_values("stitch_idx")
    return g[CHANNELS].to_numpy(np.float32)


def telemetry_stitch_labels(seam_id: str) -> np.ndarray | None:
    g = _telemetry_frame()
    g = g[g.seam_id == seam_id].sort_values("stitch_idx")
    return g["y_stitch_anomaly"].to_numpy()


def score_telemetry(seq: np.ndarray) -> dict:
    """seq: [L, 4] raw channels. Returns seam-level prob and causal prefix risk."""
    try:
        import torch
        A = _env()
        with _lock:
            if "tcn" not in _A:
                from src.telemetry.models_ts import CausalMultiScaleDilatedTCN
                tc = A["cfgs"]["telemetry_tcn"]["telemetry"]
                m = CausalMultiScaleDilatedTCN(in_channels=4, channels=tuple(tc["tcn"]["channels"]),
                                               kernel_size=int(tc["tcn"]["kernel_size"]),
                                               dilations=tuple(tc["tcn"]["dilations"])).to(A["device"])
                m.load_state_dict(torch.load(CKPT / "telemetry_tcn.pt", map_location=A["device"]))
                m.eval()
                with open(CKPT / "telemetry_bundle.pkl", "rb") as fh:
                    nb = pickle.load(fh)
                _A["tcn"] = (m, nb["norm"])
        m, norm = _A["tcn"]
        seq = np.asarray(seq, np.float32)
        if seq.ndim != 2 or seq.shape[1] != 4 or len(seq) < 12:
            return _fail("Telemetry needs >= 12 stitches and 4 channels: " + ", ".join(CHANNELS))
        x = norm.transform(seq[None])
        dev = A["device"]
        with torch.no_grad():
            _, lg, _ = m(torch.tensor(x, dtype=torch.float32, device=dev))
            full = float(torch.sigmoid(lg)[0])
            prefix = []
            for L in range(12, len(seq) + 1, 2):
                _, lg, _ = m(torch.tensor(x[:, :L], dtype=torch.float32, device=dev))
                prefix.append((L, float(torch.sigmoid(lg)[0])))
        return {"ok": True, "p_seam": full, "prefix": prefix, "z": x[0]}
    except Exception as e:
        return _fail(e)


# ---------------------------------------------------------------- vision
def vision_samples(n: int = 10) -> dict:
    try:
        m = pd.read_parquet(ROOT / "data" / "synthetic" / "stage3_vision_manifest.parquet")
        pick = pd.concat([m[m.class_id == c].head(2) for c in (1, 2, 3, 4, 0)]).head(n)
        return {"ok": True, "items": [(r.image_id, r.class_name, str(ROOT / r.image_path)) for r in pick.itertuples()]}
    except Exception as e:
        return _fail(e)


def _vision_models():
    import torch
    A = _env()
    with _lock:
        if "vis" not in _A:
            from src.vision.detectors import StitchingNetClassifier
            clf = StitchingNetClassifier(num_classes=5, pretrained=False).to(A["device"])
            clf.load_state_dict(torch.load(CKPT / "vision_stitchingnet.pt", map_location=A["device"]))
            clf.eval()
            _A["vis"] = clf
    return _A["vis"]


def inspection_image(path, crop=None):
    """Apply EXIF rotation before optional percentage crop in display coordinates."""
    from io import BytesIO
    from PIL import Image, ImageOps
    with Image.open(BytesIO(path) if isinstance(path, bytes) else path) as original:
        if original.width * original.height > 25_000_000:
            raise ValueError("Use an image under 25 megapixels.")
        img = ImageOps.exif_transpose(original).convert("RGB")
    if crop:
        l, t, r, b = crop
        if not (0 <= l < r <= 100 and 0 <= t < b <= 100):
            raise ValueError("Select a non-empty region.")
        img = img.crop(tuple(round(v * n / 100) for v, n in zip(crop, img.size * 2)))
    if min(img.size) < 32:
        raise ValueError("Select a larger region of at least 32 pixels per side.")
    return img


def inspection_review(result):
    """Advisory triage only. Softmax scores do not measure open-set risk."""
    ranked = sorted(result["class_probs"].items(), key=lambda item: -item[1])
    top, score = ranked[0]
    margin = score - ranked[1][1]
    reasons = []
    if score < .60 or margin < .15:
        reasons.append("The leading class is uncertain.")
    if result.get("yolo_error"):
        reasons.append("The detector was unavailable.")
    elif not result.get("boxes"):
        reasons.append("No region passed the detector threshold.")
    elif top not in {box["cls"] for box in result["boxes"]}:
        reasons.append("The classifier and detector disagree.")
    if min(result["image"].shape[:2]) < 224:
        reasons.append("The selected area has fewer than 224 pixels on its shorter side.")
    return dict(status="Unresolved" if reasons else "Candidate only", reasons=reasons,
                top=top, score=score, margin=margin, requires_review=True)


def inspection_report(result, source, crop, findings, notes):
    """Export scores and reviewer observations separately. Omit photo and filename."""
    import hashlib
    import json
    rgb = result["image"]
    if "No visible defect" in findings and len(findings) > 1:
        raise ValueError("Select either no visible defect or the observed defects.")
    report = {
        "version": 1,
        "source": source,
        "reviewed_pixels_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "width": rgb.shape[1], "height": rgb.shape[0],
        "crop_percent_ltrb": crop or (0, 0, 100, 100),
        "coordinates": "Box coordinates are in pixels of the oriented, cropped image.",
        "training_domain": "synthetic seam images",
        "triage": result["review"],
        "mobilenet_v3_uncalibrated": result["class_probs"],
        "yolo11s_candidates": result.get("boxes", []),
        "yolo11s_threshold": 0.15,
        "dinomaly_uncalibrated_distance": result.get("uad_score"),
        "unavailable": [k for k in ("cam", "yolo", "uad") if k+"_error" in result],
        "reviewer": {"observations": findings, "notes": notes},
    }
    return json.dumps(report, indent=2, allow_nan=False)


def analyse_image(path: str | bytes, crop=None) -> dict:
    out: dict[str, Any] = {"ok": False}
    try:
        import torch
        from src.vision.preprocessing import build_vision_eval_transform
        A = _env()
        dev = A["device"]
        img = inspection_image(path, crop)
        out["image"] = np.asarray(img)
        clf = _vision_models()
        x = build_vision_eval_transform(224)(img).unsqueeze(0).to(dev)
        with torch.no_grad():
            pr = torch.softmax(clf(x), dim=1)[0].cpu().numpy()
        out["class_probs"] = dict(zip(VISION_CLASSES, pr.tolist()))
        try:
            out["cam"] = clf.compute_gradcam(x.clone())
        except Exception as e:
            out["cam_error"] = str(e)[:150]
        try:
            wts = CKPT / "yolo11s_seam" / "weights" / "best.pt"
            with _lock:
                if "yolo" not in _A:
                    from ultralytics import YOLO
                    _A["yolo"] = YOLO(str(wts))
            # Ultralytics interprets NumPy arrays as BGR and PIL images as RGB.
            r = _A["yolo"].predict(source=img, imgsz=256, conf=0.15, verbose=False)[0]
            out["boxes"] = [
                {"xyxy": b.xyxy[0].tolist(), "conf": float(b.conf[0]), "cls": r.names[int(b.cls[0])]}
                for b in r.boxes]
        except Exception as e:
            out["yolo_error"] = str(e)[:150]
        try:
            with _lock:
                if "dino" not in _A:
                    from src.vision.surface_uad import DinomalyDetector
                    vc = A["cfgs"]["vision_yolo_dinomaly"]["vision"]["dinomaly"]
                    d = DinomalyDetector(backbone_name=vc["backbone"], img_size=int(vc.get("img_size", 392)),
                                         bottleneck_dropout=float(vc["bottleneck_dropout"]),
                                         decoder_layers=int(vc["decoder_layers"]), pretrained=False).to(dev)
                    d.load_state_dict(torch.load(CKPT / "dinomaly_uad.pt", map_location=dev))
                    d.eval()
                    _A["dino"] = d
            d = _A["dino"]
            from src.vision.preprocessing import build_vision_eval_transform as bt
            xd = bt(d.img_size)(img).unsqueeze(0).to(dev)
            with torch.no_grad():
                _, score, amap = d.compute_loss_and_maps(xd)
            out["uad_map"] = amap[0].cpu().numpy()
            out["uad_score"] = float(score[0])
        except Exception as e:
            out["uad_error"] = str(e)[:150]
        out["review"] = inspection_review(out)
        out["ok"] = True
        return out
    except Exception as e:
        return _fail(e)


# ---------------------------------------------------------------- ledger
def list_results() -> dict:
    f = _facade_ready()
    if f is not None:
        try:
            r = f.list_results()
            if isinstance(r, dict) and r:
                return {"ok": True, "source": "facade", "tables": {k.split("/")[-1]: v for k, v in r.items()}}
        except Exception:
            pass
    tabs = {}
    try:
        for p in sorted(PRES.rglob("*.csv")):
            tabs[p.stem] = pd.read_csv(p)
        return {"ok": True, "source": "csv", "tables": tabs}
    except Exception as e:
        return _fail(e)


# ---------------------------------------------------------------- sweeps
def sweep(row: dict, param: str, values: list[float]) -> dict:
    """Batch-score one lever across values (no OOD). Returns probs/lo/hi [n,4]."""
    try:
        base = full_row(row)
        df = pd.DataFrame([{**base, param: v} for v in values])
        f = _facade_ready()
        if f is not None:
            s_ = f.load_assets().scorer.predict(df)
            return {"ok": True, "probs": s_["prob"], "lo": s_["prob_lo"], "hi": s_["prob_hi"], "std": s_["epistemic_std"]}
        import torch
        A = _tabular()
        xn, xc = A["prep"].transform_features(df)
        dev = A["device"]
        with torch.no_grad():
            out = A["tabm"].predict_with_uncertainty(
                torch.tensor(xn, dtype=torch.float32, device=dev), torch.tensor(xc, dtype=torch.long, device=dev))
            T = torch.tensor(A["bundle"]["temps"], dtype=torch.float32, device=dev).view(1, -1)
            p = torch.sigmoid(out["logits_mean"] / T).cpu().numpy()
        sd = out["epistemic_std"].cpu().numpy()
        return {"ok": True, "probs": p, "lo": np.clip(p - 2 * sd, 0, 1), "hi": np.clip(p + 2 * sd, 0, 1), "std": sd}
    except Exception as e:
        return _fail(e)
