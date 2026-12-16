"""Supervised garment/stitch defect detectors: YOLO11-s (+P2 ablation) & MobileNet StitchingNet + Grad-CAM."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.vision.preprocessing import load_rgb_tensor


class VisionManifestDataset(Dataset):
    """Dataset reading manifest paths and applying verified normalized transforms."""

    def __init__(self, manifest_df, indices: np.ndarray, transform) -> None:
        self.df = manifest_df.iloc[indices].reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        row = self.df.iloc[idx]
        x = load_rgb_tensor(row["image_path"], self.transform)
        return x, int(row["class_id"]), int(row["image_defect_label"])


class StitchingNetClassifier(nn.Module):
    """Paper 1 inspired MobileNetV3/MobileNetV1-style edge classifier with Grad-CAM support."""

    def __init__(self, num_classes: int = 5, backbone_name: str = "mobilenetv3_large_100", pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="")
        feat_dim = self.backbone.num_features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )
        self._last_feat: torch.Tensor | None = None
        self._last_grad: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, capture_gradcam: bool = False) -> torch.Tensor:
        feat = self.backbone.forward_features(x)
        if capture_gradcam and feat.requires_grad:
            self._last_feat = feat
            feat.register_hook(self._save_grad)
        pooled = self.pool(feat).flatten(1)
        return self.head(pooled)

    def _save_grad(self, grad: torch.Tensor) -> None:
        self._last_grad = grad

    def compute_gradcam(self, x: torch.Tensor, target_class: int | None = None) -> np.ndarray:
        """Compute spatial Grad-CAM localization heatmap [H, W] in [0, 1]."""
        self.eval()
        x = x.requires_grad_(True)
        logits = self.forward(x, capture_gradcam=True)
        cls = int(logits.argmax(dim=1)[0]) if target_class is None else target_class
        self.zero_grad()
        logits[0, cls].backward()
        assert self._last_feat is not None and self._last_grad is not None
        weights = self._last_grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._last_feat).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].detach().cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / max(1e-6, (cam_np.max() - cam_np.min()))
        return cam_np


def train_yolo11_detector(
    data_yaml: Path,
    project_dir: Path,
    run_name: str = "yolo11s_seam",
    weights: str = "yolo11s.pt",
    epochs: int = 25,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
) -> dict[str, Any]:
    """Train YOLO11-s (or custom P2 yaml) with color-preserving augmentations."""
    from ultralytics import YOLO

    model = YOLO(weights)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        hsv_h=0.015,
        hsv_s=0.20,
        hsv_v=0.30,
        mosaic=0.50,
        verbose=False,
    )
    metrics = getattr(results, "results_dict", {}) or {}
    return {
        "weights_best": str(project_dir / run_name / "weights" / "best.pt"),
        "map50": float(metrics.get("metrics/mAP50(B)", 0.0)),
        "map50_95": float(metrics.get("metrics/mAP50-95(B)", 0.0)),
        "precision": float(metrics.get("metrics/precision(B)", 0.0)),
        "recall": float(metrics.get("metrics/recall(B)", 0.0)),
    }
