"""Phase 4A Pipeline: Vision Detection (YOLO11-s, MobileNet StitchingNet + Grad-CAM) & Surface UAD (Dinomaly, PatchCore vs Paper 5 DSSIM-AE)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tracking.ledger import ExperimentLedger
from src.utils.config import ROOT_DIR, get_device, load_all_configs, set_global_seed
from src.vision.detectors import StitchingNetClassifier, VisionManifestDataset, train_yolo11_detector
from src.vision.preprocessing import (
    build_vision_eval_transform,
    build_vision_train_transform,
    export_yolo_dataset_yaml,
)
from src.vision.surface_uad import ConvAEDSSIMBaseline, DinomalyDetector, PatchCoreDINOv2


def main() -> None:
    cfgs = load_all_configs()
    set_global_seed(int(cfgs["base"]["project"]["seed"]))
    device = get_device(True)
    v_cfg = cfgs["vision_yolo_dinomaly"]["vision"]

    vis_df = pd.read_parquet(ROOT_DIR / "data" / "synthetic" / "stage3_vision_manifest.parquet")
    # Lot-safe split: 65% train, 15% val, 20% test
    lots = vis_df["lot_id"].unique()
    n_lots = len(lots)
    tr_lots = set(lots[: int(0.65 * n_lots)])
    val_lots = set(lots[int(0.65 * n_lots) : int(0.80 * n_lots)])
    te_lots = set(lots[int(0.80 * n_lots) :])

    tr_idx = np.where(vis_df["lot_id"].isin(tr_lots))[0]
    val_idx = np.where(vis_df["lot_id"].isin(val_lots))[0]
    te_idx = np.where(vis_df["lot_id"].isin(te_lots))[0]

    ledger = ExperimentLedger("phase4_vision", "06_vision_telemetry")
    vision_rows: list[dict[str, Any]] = []

    # 1. Supervised MobileNetV3 StitchingNet Classifier + Grad-CAM (Paper 1 benchmark)
    tr_ds = VisionManifestDataset(vis_df, tr_idx, build_vision_train_transform(224))
    val_ds = VisionManifestDataset(vis_df, val_idx, build_vision_eval_transform(224))
    te_ds = VisionManifestDataset(vis_df, te_idx, build_vision_eval_transform(224))

    tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=32, shuffle=False, num_workers=0)

    n_cls = int(vis_df["class_id"].max()) + 1
    clf = StitchingNetClassifier(num_classes=n_cls).to(device)
    opt_c = torch.optim.AdamW(clf.parameters(), lr=8e-4, weight_decay=1e-4)

    for ep in range(1, 13):
        clf.train()
        tot_l, steps = 0.0, 0
        for bx, by_cls, _ in tr_loader:
            bx, by_cls = bx.to(device), by_cls.to(device)
            opt_c.zero_grad()
            logits = clf(bx)
            loss = F.cross_entropy(logits, by_cls)
            loss.backward()
            opt_c.step()
            tot_l += float(loss.item())
            steps += 1
        ledger.log_epoch("StitchingNet_MobileNetV3", ep, ce_loss=tot_l / max(1, steps))

    clf.eval()
    preds_cls, probs_def, y_cls_te, y_def_te = [], [], [], []
    with torch.no_grad():
        for bx, by_c, by_d in te_loader:
            lg = clf(bx.to(device))
            pr = F.softmax(lg, dim=1).cpu().numpy()
            preds_cls.append(pr.argmax(axis=1))
            probs_def.append(1.0 - pr[:, 0])
            y_cls_te.append(by_c.numpy())
            y_def_te.append(by_d.numpy())

    preds_cls_arr = np.concatenate(preds_cls)
    probs_def_arr = np.concatenate(probs_def)
    y_cls_arr = np.concatenate(y_cls_te)
    y_def_arr = np.concatenate(y_def_te)

    vision_rows.append(
        {
            "model": "StitchingNet_MobileNetV3",
            "task": "supervised_cls",
            "macro_f1": round(float(f1_score(y_cls_arr, preds_cls_arr, average="macro")), 4),
            "defect_auroc": round(float(roc_auc_score(y_def_arr, probs_def_arr)), 4),
            "defect_pr_auc": round(float(average_precision_score(y_def_arr, probs_def_arr)), 4),
            "map50": None,
            "is_synthetic": True,
        }
    )
    torch.save(clf.state_dict(), ROOT_DIR / "artifacts" / "checkpoints" / "vision_stitchingnet.pt")

    # 2. Supervised YOLO11-s Detector
    yolo_dir = ROOT_DIR / "data" / "processed" / "yolo_seam"
    cls_names = ["normal", "skipped_stitch", "broken_stitch", "pinched_fabric", "stain_damage"]
    data_yaml = export_yolo_dataset_yaml(vis_df, tr_idx, val_idx, yolo_dir, cls_names)
    yolo_res = train_yolo11_detector(
        data_yaml=data_yaml,
        project_dir=ROOT_DIR / "artifacts" / "checkpoints",
        run_name="yolo11s_seam",
        weights="yolo11s.pt",
        epochs=15,
        imgsz=256,
        batch=16,
        device="0" if device == "cuda" else "cpu",
    )
    vision_rows.append(
        {
            "model": "YOLO11s_Seam",
            "task": "object_detection",
            "macro_f1": round(float(2 * yolo_res["precision"] * yolo_res["recall"] / max(1e-6, yolo_res["precision"] + yolo_res["recall"])), 4),
            "defect_auroc": None,
            "defect_pr_auc": None,
            "map50": round(float(yolo_res["map50"]), 4),
            "is_synthetic": True,
        }
    )

    # 3. Unsupervised Multi-Fabric Surface UAD: Dinomaly (DINOv2-S/14) & PatchCore vs Paper 5 Conv-AE (DSSIM)
    tr_norm_idx = tr_idx[vis_df.iloc[tr_idx]["image_defect_label"].to_numpy() == 0]
    din_tr_ds = VisionManifestDataset(vis_df, tr_norm_idx, build_vision_eval_transform(392))
    din_te_ds = VisionManifestDataset(vis_df, te_idx, build_vision_eval_transform(392))
    din_tr_loader = DataLoader(din_tr_ds, batch_size=16, shuffle=True, num_workers=0)
    din_te_loader = DataLoader(din_te_ds, batch_size=16, shuffle=False, num_workers=0)

    dinomaly = DinomalyDetector(
        backbone_name=v_cfg["dinomaly"]["backbone"],
        img_size=392,
        bottleneck_dropout=float(v_cfg["dinomaly"]["bottleneck_dropout"]),
        decoder_layers=int(v_cfg["dinomaly"]["decoder_layers"]),
    ).to(device)
    opt_d = torch.optim.AdamW(
        [p for p in dinomaly.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4
    )
    for ep in range(1, 16):
        dinomaly.train()
        tot_l, steps = 0.0, 0
        for bx, _, _ in din_tr_loader:
            bx = bx.to(device)
            opt_d.zero_grad()
            loss, _, _ = dinomaly.compute_loss_and_maps(bx)
            loss.backward()
            opt_d.step()
            tot_l += float(loss.item())
            steps += 1
        ledger.log_epoch("Dinomaly_DINOv2", ep, cosine_loss=tot_l / max(1, steps))

    dinomaly.eval()
    din_scores, din_maps = [], []
    with torch.no_grad():
        for bx, _, _ in din_te_loader:
            _, sc, mp = dinomaly.compute_loss_and_maps(bx.to(device))
            din_scores.append(sc.cpu().numpy())
            din_maps.append(mp.cpu().numpy())
    din_scores_arr = np.concatenate(din_scores)
    din_maps_arr = np.concatenate(din_maps)
    torch.save(dinomaly.state_dict(), ROOT_DIR / "artifacts" / "checkpoints" / "dinomaly_uad.pt")

    vision_rows.append(
        {
            "model": "Dinomaly_DINOv2_S14",
            "task": "unsupervised_surface_uad",
            "macro_f1": None,
            "defect_auroc": round(float(roc_auc_score(y_def_arr, din_scores_arr)), 4),
            "defect_pr_auc": round(float(average_precision_score(y_def_arr, din_scores_arr)), 4),
            "map50": None,
            "is_synthetic": True,
        }
    )

    # PatchCore DINOv2
    tr_norm_imgs = torch.cat([bx for bx, _, _ in din_tr_loader], dim=0)
    te_imgs = torch.cat([bx for bx, _, _ in din_te_loader], dim=0)
    patchcore = PatchCoreDINOv2(
        backbone_name=v_cfg["dinomaly"]["backbone"], img_size=392, device=device
    ).fit(tr_norm_imgs)
    pc_scores, _ = patchcore.predict(te_imgs)
    vision_rows.append(
        {
            "model": "PatchCore_DINOv2_S14",
            "task": "unsupervised_surface_uad",
            "macro_f1": None,
            "defect_auroc": round(float(roc_auc_score(y_def_arr, pc_scores)), 4),
            "defect_pr_auc": round(float(average_precision_score(y_def_arr, pc_scores)), 4),
            "map50": None,
            "is_synthetic": True,
        }
    )

    # Paper 5 Conv-AE + DSSIM baseline (128x128 grayscale)
    def _load_gray128(indices: np.ndarray) -> torch.Tensor:
        arrs = []
        for i in indices:
            with Image.open(vis_df.iloc[int(i)]["image_path"]) as im:
                g = im.convert("L").resize((128, 128))
                arrs.append(np.asarray(g, dtype=np.float32) / 255.0)
        return torch.tensor(np.stack(arrs, axis=0)).unsqueeze(1)

    g_tr = _load_gray128(tr_norm_idx)
    g_te = _load_gray128(te_idx)
    convae = ConvAEDSSIMBaseline(latent_dim=100).to(device)
    opt_ae = torch.optim.Adam(convae.parameters(), lr=2e-4)
    for ep in range(1, 21):
        convae.train()
        tot_l, steps = 0.0, 0
        for s in range(0, len(g_tr), 16):
            bx = g_tr[s : s + 16].to(device)
            opt_ae.zero_grad()
            rec = convae(bx)
            loss = convae.dssim_loss(bx, rec)
            loss.backward()
            opt_ae.step()
            tot_l += float(loss.item())
            steps += 1
        if ep % 2 == 0 or ep == 20:
            ledger.log_epoch("ConvAE_DSSIM_Paper5", ep, dssim_loss=tot_l / max(1, steps))

    ae_scores, ae_maps = convae.anomaly_map(g_te.to(device))
    vision_rows.append(
        {
            "model": "ConvAE_DSSIM_Paper5",
            "task": "unsupervised_surface_uad",
            "macro_f1": None,
            "defect_auroc": round(float(roc_auc_score(y_def_arr, ae_scores)), 4),
            "defect_pr_auc": round(float(average_precision_score(y_def_arr, ae_scores)), 4),
            "map50": None,
            "is_synthetic": True,
        }
    )

    # Save tables & qualitative comparisons
    df_vis = pd.DataFrame(vision_rows)
    ledger.save_table(df_vis, "vision_benchmark.csv")
    ledger.save_loss_history("phase4_vision")
    ledger.plot_loss_curves("vision_loss_curves.png", "Vision Training Losses (StitchingNet, Dinomaly, Conv-AE)")
    _plot_vision_qualitative(ledger.pres_dir, vis_df, te_idx, clf, din_maps_arr, ae_maps, device)
    ledger.update_master_ledger("phase4_vision", {"vision_rows": vision_rows})
    print("[Phase 4A Complete] Vision detection & UAD benchmarks exported.")


def _plot_vision_qualitative(
    pres_dir: Path,
    vis_df: pd.DataFrame,
    te_idx: np.ndarray,
    clf: StitchingNetClassifier,
    din_maps: np.ndarray,
    ae_maps: np.ndarray,
    device: str,
) -> None:
    def_positions = [pos for pos, i in enumerate(te_idx) if vis_df.iloc[int(i)]["image_defect_label"] == 1][:3]
    if not def_positions:
        return
    eval_tf = build_vision_eval_transform(224)
    fig, axes = plt.subplots(len(def_positions), 4, figsize=(13, 3.2 * len(def_positions)), squeeze=False)
    for r, pos in enumerate(def_positions):
        row = vis_df.iloc[int(te_idx[pos])]
        with Image.open(row["image_path"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        with Image.open(row["pixel_mask_path"]) as m_im:
            msk = np.asarray(m_im.convert("L"))
        x_t = eval_tf(Image.fromarray(rgb)).unsqueeze(0).to(device)
        cam = clf.compute_gradcam(x_t)

        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"Input: {row['class_name']} ({row['fabric_group']})", fontsize=9)
        axes[r, 1].imshow(rgb)
        axes[r, 1].imshow(cam, cmap="jet", alpha=0.45)
        axes[r, 1].set_title("StitchingNet Grad-CAM", fontsize=9)
        axes[r, 2].imshow(din_maps[pos], cmap="magma")
        axes[r, 2].set_title("Dinomaly (DINOv2-S/14)", fontsize=9)
        axes[r, 3].imshow(ae_maps[pos], cmap="magma")
        axes[r, 3].set_title("Paper 5 Conv-AE DSSIM", fontsize=9)
        for c in range(4):
            axes[r, c].axis("off")

    fig.suptitle("Qualitative Vision Localization: Grad-CAM vs Dinomaly vs Conv-AE DSSIM", fontweight="bold")
    fig.tight_layout()
    fig.savefig(pres_dir / "dinomaly_vs_dssim_organic.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
