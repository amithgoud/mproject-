"""Make generated image references portable before publishing runtime assets."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def relative(value):
    path = Path(value)
    return path.relative_to(ROOT).as_posix() if path.is_absolute() else path.as_posix()


if __name__ == "__main__":
    path = ROOT / "data/synthetic/stage3_vision_manifest.parquet"
    frame = pd.read_parquet(path)
    frame["image_path"] = frame["image_path"].map(relative)
    frame.to_parquet(path, index=False)
    path = ROOT / "data/vector_store/corpus_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    for group in ("chunks", "pages"):
        for row in meta[group]:
            if "image_path" in row:
                row["image_path"] = relative(row["image_path"])
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
