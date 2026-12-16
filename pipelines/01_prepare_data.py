"""Phase 1: generate synthetic world (generator v2 by default), oracle sidecar, telemetry/vision, manuals, and leak-free splits."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.manual_corpus_generator import generate_sample_oem_manuals
from src.schemas.data_contracts import (
    STAGE1_CONTINUOUS_TARGETS, STAGE1_DEFECT_TARGETS, STAGE1_FEATURES, assert_stage1_causal_isolation,
)
from src.schemas.splits import (
    domain_group_folds, make_dev_test_split, make_group_kfold_splits, make_holdout_domain_split, make_temporal_split,
)
from src.tabular.data_generator import generate_stage1_dataset, generate_stage2_telemetry, generate_stage3_vision_dataset
from src.tabular.generator_v2 import generate_stage1_v2, generate_stage2_v2, generate_stage3_v2
from src.tracking.ledger import ExperimentLedger
from src.utils.config import ROOT_DIR, ensure_project_dirs, load_all_configs, set_global_seed


def main() -> None:
    cfgs = load_all_configs()
    base = cfgs["base"]
    gcfg = base.get("generator", {})
    seed = int(base["project"]["seed"])
    set_global_seed(seed)
    ensure_project_dirs()
    assert_stage1_causal_isolation(STAGE1_FEATURES)
    version = int(gcfg.get("version", 2))

    if version == 2:
        print("[Phase 1] Generator v2: Stage 1 + oracle sidecar (is_synthetic=True)...")
        s1_df, oracle, meta = generate_stage1_v2(int(gcfg.get("n_rows", 12000)), seed, float(gcfg.get("signal_scale", 0.7)))
        print("[Phase 1] Stage 2 telemetry from shared latent state...")
        s2_df = generate_stage2_v2(s1_df, oracle, frac=float(gcfg.get("telemetry_machine_frac", 0.34)), seed=seed)
        print("[Phase 1] Stage 3 vision images from realised defects...")
        s3_df = generate_stage3_v2(s1_df, oracle, n_images=int(gcfg.get("n_images", 1800)), seed=seed)
    else:
        s1_df = generate_stage1_dataset(n_rows=12000, seed=seed)
        s2_df = generate_stage2_telemetry(s1_df, n_short_seams=2400, short_len=86, seed=seed)
        s3_df = generate_stage3_vision_dataset(s1_df, n_images=720, img_size=256, seed=seed)
        meta = {"generator": "v1"}

    print("[Phase 1] OEM/SOP manual PDFs...")
    manual_paths = generate_sample_oem_manuals()

    proc_dir = ROOT_DIR / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    temporal = make_temporal_split(s1_df, train_frac=float(base["splits"]["temporal_train_frac"]), cal_frac=float(base["splits"]["temporal_cal_frac"]))
    logo = make_holdout_domain_split(s1_df, domain_col="style_id", holdout_values=list(base["splits"]["logo_holdout_styles"]), name="logo")
    lofo = make_holdout_domain_split(s1_df, domain_col="fabric_weave", holdout_values=list(base["splits"]["lofo_holdout_fabrics"]), name="lofo")
    gkf = make_group_kfold_splits(s1_df, n_splits=int(base["splits"]["n_folds"]))
    dev_idx, test_idx = make_dev_test_split(s1_df, float(base["benchmark"]["dev_frac_lots"]))
    logo_folds = domain_group_folds(s1_df, dev_idx, "style_id", int(base["benchmark"]["logo_folds"]))
    lofo_folds = domain_group_folds(s1_df, dev_idx, "fabric_weave", None)

    def _pack(sp):
        return {"train_idx": sp.train_idx.tolist(), "cal_idx": sp.cal_idx.tolist(), "test_idx": sp.test_idx.tolist()}

    payload = {
        "temporal": _pack(temporal), "logo": _pack(logo), "lofo": _pack(lofo),
        "group_kfold": [{"name": sp.name, **_pack(sp)} for sp in gkf],
        "dev_idx": dev_idx.tolist(), "final_test_idx": test_idx.tolist(),
        "logo_folds": [{"train": a.tolist(), "test": b.tolist(), "styles": g} for a, b, g in logo_folds],
        "lofo_folds": [{"train": a.tolist(), "test": b.tolist(), "weaves": g} for a, b, g in lofo_folds],
    }
    (proc_dir / "stage1_splits.json").write_text(json.dumps(payload))

    ledger = ExperimentLedger("phase1_data_prep", "01_architecture")
    prevalence = {t: round(float(s1_df[t].mean()), 4) for t in STAGE1_DEFECT_TARGETS}
    data_hash = hashlib.sha256(s1_df.drop(columns=["timestamp"]).to_csv(index=False).encode()).hexdigest()[:16]
    contract = {
        "project": base["project"], "generator": meta, "data_hash_sha256_16": data_hash,
        "stage1_rows": int(len(s1_df)), "stage1_lots": int(s1_df["lot_id"].nunique()),
        "stage1_styles": sorted(s1_df["style_id"].unique().tolist()), "stage1_fabrics": sorted(s1_df["fabric_weave"].unique().tolist()),
        "stage1_is_synthetic": bool(s1_df["is_synthetic"].all()), "stage1_features": list(STAGE1_FEATURES),
        "stage1_defect_targets": list(STAGE1_DEFECT_TARGETS), "stage1_continuous_targets": list(STAGE1_CONTINUOUS_TARGETS),
        "stage1_defect_prevalence": prevalence,
        "stage1_missing_rates": {k: round(float(v), 4) for k, v in s1_df[list(STAGE1_FEATURES)].isna().mean().items() if v > 0},
        "stage2_rows": int(len(s2_df)), "stage2_seams": int(s2_df["seam_id"].nunique()),
        "stage2_seam_anomaly_rate": round(float(s2_df.groupby("seam_id")["y_seam_anomaly"].first().mean()), 4),
        "stage2_coverage_of_records": round(float(s2_df["record_id"].nunique() / len(s1_df)), 4),
        "stage3_images": int(len(s3_df)), "stage3_coverage_of_records": round(float(len(s3_df) / len(s1_df)), 4),
        "stage3_class_counts": s3_df["class_name"].value_counts().to_dict(),
        "manual_pdfs": [p.name for p in manual_paths],
        "splits_summary": {k: {"train": len(v.train_idx), "cal": len(v.cal_idx), "test": len(v.test_idx)} for k, v in
                           (("temporal", temporal), ("logo", logo), ("lofo", lofo))},
        "benchmark_split": {"dev_rows": int(len(dev_idx)), "final_test_rows": int(len(test_idx)),
                            "dev_lots": int(s1_df.iloc[dev_idx]["lot_id"].nunique()), "test_lots": int(s1_df.iloc[test_idx]["lot_id"].nunique())},
        "notice": "ALL DATA IS SYNTHETIC (is_synthetic=True). Telemetry/vision metrics on it are simulator checks, not evidence.",
    }
    ledger.save_json(contract, "stage_schema_contract.json")
    ledger.update_master_ledger("phase1_data", contract)
    print(f"[Phase 1 Complete] Stage1={len(s1_df)} Stage2_seams={s2_df['seam_id'].nunique()} Stage3_imgs={len(s3_df)}")


if __name__ == "__main__":
    main()
