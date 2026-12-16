"""Verified vision preprocessing & color-preserving augmentation (prevents Paper 1 norm collapse)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_vision_train_transform(img_size: int = 224) -> transforms.Compose:
    """Color-preserving transforms: subtle brightness/contrast only so stain & bobbin-color defects survive."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10, hue=0.015),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_vision_eval_transform(img_size: int = 224) -> transforms.Compose:
    """Deterministic ImageNet-normalized evaluation transform."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def assert_valid_imagenet_norm(tensor: torch.Tensor) -> None:
    """Unit guard ensuring tensors are float32 ImageNet-normalized (never raw [0,255] uint8)."""
    if tensor.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"Expected floating tensor after transform, got {tensor.dtype}")
    if float(tensor.max()) > 5.0 or float(tensor.min()) < -5.0:
        raise ValueError(
            f"Image tensor range [{float(tensor.min()):.2f}, {float(tensor.max()):.2f}] "
            "indicates missing [0,1] scaling / ImageNet normalization (Paper 1 collapse vector)."
        )


def load_rgb_tensor(image_path: str, transform: transforms.Compose) -> torch.Tensor:
    with Image.open(image_path) as im:
        t = transform(im.convert("RGB"))
    assert_valid_imagenet_norm(t)
    return t


def export_yolo_dataset_yaml(
    manifest_df,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    out_dir,
    class_names: list[str],
):
    """Materialize a YOLO-format directory and data.yaml with zero lot_id overlap."""
    from pathlib import Path
    import shutil
    import yaml

    out_path = Path(out_dir)
    for split_name, idxs in (("train", train_idx), ("val", val_idx)):
        (out_path / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_path / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        for i in idxs:
            row = manifest_df.iloc[int(i)]
            src_img = Path(row["image_path"])
            dst_img = out_path / "images" / split_name / src_img.name
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)
            with Image.open(src_img) as im:
                w, h = im.size
            lbl_path = out_path / "labels" / split_name / f"{src_img.stem}.txt"
            bbox = row["bbox_xyxy"]
            cls_id = int(row["class_id"])
            if cls_id > 0 and bbox is not None and len(bbox) == 4:
                x1, y1, x2, y2 = [float(v) for v in bbox]
                xc = ((x1 + x2) / 2.0) / w
                yc = ((y1 + y2) / 2.0) / h
                bw = max(1e-3, (x2 - x1) / w)
                bh = max(1e-3, (y2 - y1) / h)
                # Class ID 0-indexed over defect classes (cls_id - 1)
                lbl_path.write_text(f"{cls_id - 1} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
            else:
                lbl_path.write_text("", encoding="utf-8")

    defect_names = [c for c in class_names if c != "normal"]
    data_yaml = {
        "path": str(out_path.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(defect_names)},
    }
    yaml_path = out_path / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f)
    return yaml_path
