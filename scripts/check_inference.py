"""Smoke-test bundled app models without training or upstream model downloads."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main():
    import pandas as pd
    import backend as be
    from src.service.inference import predict_stage1

    for path in (ROOT / "artifacts/checkpoints").rglob("*.pt"):
        with path.open("rb") as stream:
            if stream.read(42).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise RuntimeError("Model files are LFS pointers. Run git lfs pull first.")
    loaded = be.load_assets()
    assert loaded["ok"], loaded
    assert loaded["mode"] == "facade", loaded
    row = pd.read_parquet(ROOT / "data/synthetic/stage1_process.parquet").iloc[0].to_dict()
    result = predict_stage1(row)
    assert len(result["risks"]) == 4
    print("PASS: calibrated tabular inference", flush=True)
    from src.tabular.scoring import TabularScorer
    scorer = TabularScorer.from_disk("cpu")
    frame = pd.DataFrame([row])
    cpu = scorer.predict(frame)
    scorer.bundle["ood_suite"].predict_ood(frame, cpu["x_num"], cpu["x_cat"], alpha_ood=0.05)
    print("PASS: CPU checkpoint loading and anomaly inference", flush=True)
    samples = be.telemetry_samples()
    assert samples["ok"], samples
    result = be.score_telemetry(be.telemetry_seam(samples["items"][0][0]))
    assert result["ok"], result
    print("PASS: telemetry inference", flush=True)
    samples = be.vision_samples()
    assert samples["ok"], samples
    result = be.analyse_image(samples["items"][0][2])
    assert result["ok"], result
    for key in ("cam_error", "yolo_error", "uad_error"):
        assert key not in result, result.get(key)
    print("PASS: classifier, Grad-CAM, YOLO and Dinomaly inference", flush=True)
    from src.service.inference import list_results
    assert list_results(), "Missing result tables"
    for name in ("corpus_meta.json", "bm25.pkl", "dense.faiss", "pages_visual.faiss"):
        assert (ROOT / "data/vector_store" / name).is_file(), name
    print("PASS: result tables and retrieval index present", flush=True)
    print("This check does not download or exercise Manual Copilot's upstream models.")


if __name__ == "__main__":
    main()
