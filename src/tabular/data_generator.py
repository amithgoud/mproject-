"""Physically grounded multi-modal garment manufacturing dataset generator.

Explicitly marks all generated records with `is_synthetic=True` and
`data_origin='synthetic_prior'` per Garment Defect Prevention.pdf Section 6.
Anchors defect priors to Paper 1 (StitchingNet Table 1) and tensile mechanics to Paper 7.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.schemas.data_contracts import validate_stage1_dataframe
from src.utils.config import ROOT_DIR


STYLE_CATALOG: list[dict[str, Any]] = [
    {"style_id": "STY-OXFORD-SHIRT", "garment_type": "shirt", "fabric_weave": "plain", "gsm": 135.0, "stretch": 2.5, "ply": 2, "seam": "SSa", "stitch": "301", "tex": 30.0},
    {"style_id": "STY-CHINO-PANT", "garment_type": "trouser", "fabric_weave": "twill", "gsm": 265.0, "stretch": 3.0, "ply": 2, "seam": "LSc", "stitch": "301", "tex": 50.0},
    {"style_id": "STY-TEE-JERSEY", "garment_type": "tshirt", "fabric_weave": "jersey", "gsm": 175.0, "stretch": 14.0, "ply": 2, "seam": "EFd", "stitch": "504", "tex": 27.0},
    {"style_id": "STY-ATHL-RIB", "garment_type": "activewear", "fabric_weave": "rib", "gsm": 210.0, "stretch": 22.0, "ply": 2, "seam": "BSa", "stitch": "401", "tex": 32.0},
    {"style_id": "STY-DENIM-JKT", "garment_type": "jacket", "fabric_weave": "denim", "gsm": 370.0, "stretch": 1.5, "ply": 3, "seam": "LSc", "stitch": "301", "tex": 60.0},
    {"style_id": "STY-SILK-BLOUSE", "garment_type": "blouse", "fabric_weave": "satin", "gsm": 95.0, "stretch": 2.0, "ply": 2, "seam": "SSa", "stitch": "301", "tex": 21.0},
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_stage1_dataset(
    n_rows: int = 12000,
    seed: int = 42,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Generate physically-grounded Stage 1 pre-sewing tabular records with realistic confounding & priors."""
    rng = np.random.default_rng(seed)
    n_lots = max(60, n_rows // 100)
    base_time = pd.Timestamp("2026-01-01 06:00:00")

    rows: list[dict[str, Any]] = []
    # Assign styles to lots chronologically so LOGO & Temporal splits stay clean
    lot_styles = [STYLE_CATALOG[i % len(STYLE_CATALOG)] for i in range(n_lots)]
    lot_starts = [base_time + pd.Timedelta(hours=10 * i) for i in range(n_lots)]
    shifts = ["Shift_A_Senior", "Shift_B_Standard", "Shift_C_Trainee"]

    for i in range(n_rows):
        lot_idx = i % n_lots
        st = lot_styles[lot_idx]
        shift = shifts[(lot_idx + (i // n_lots)) % len(shifts)]
        ts = lot_starts[lot_idx] + pd.Timedelta(minutes=int(rng.integers(0, 480)))

        gsm = float(np.clip(st["gsm"] + rng.normal(0.0, 6.0), 75.0, 450.0))
        stretch = float(np.clip(st["stretch"] + rng.normal(0.0, 1.0), 0.5, 32.0))
        tex = float(np.clip(st["tex"] + rng.normal(0.0, 2.0), 18.0, 80.0))
        ambient_t = float(np.clip(24.0 + 3.0 * np.sin(lot_idx / 8.0) + rng.normal(0.0, 1.2), 16.0, 34.0))
        ambient_rh = float(np.clip(55.0 + 10.0 * np.cos(lot_idx / 10.0) + rng.normal(0.0, 4.0), 30.0, 85.0))

        # Confounded operator behavior: senior shifts run faster on heavier fabrics
        shift_speed_bias = {"Shift_A_Senior": 320.0, "Shift_B_Standard": 0.0, "Shift_C_Trainee": -220.0}[shift]
        base_speed = 3500.0 - 1.8 * max(0.0, gsm - 180.0) - 25.0 * max(0.0, stretch - 10.0) + shift_speed_bias
        speed = float(np.clip(base_speed + rng.normal(0.0, 420.0), 1250.0, 4950.0))

        ideal_upper = 55.0 + 0.32 * gsm + 0.55 * tex
        upper_t = float(np.clip(ideal_upper + rng.normal(0.0, 18.0), 42.0, 238.0))
        ideal_bobbin = upper_t / 3.8
        bobbin_t = float(np.clip(ideal_bobbin + rng.normal(0.0, 5.5), 12.5, 64.0))

        ideal_spi = 14.5 - 0.018 * gsm
        spi = float(np.clip(ideal_spi + rng.normal(0.0, 1.5), 6.2, 17.8))

        ideal_foot = 20.0 + 0.08 * gsm + 0.25 * st["ply"]
        foot_p = float(np.clip(ideal_foot + rng.normal(0.0, 5.5), 15.5, 64.0))

        if gsm < 140:
            needle_nm = int(rng.choice([70, 80, 90], p=[0.45, 0.45, 0.10]))
        elif gsm < 260:
            needle_nm = int(rng.choice([80, 90, 100], p=[0.30, 0.55, 0.15]))
        else:
            needle_nm = int(rng.choice([90, 100, 110], p=[0.20, 0.55, 0.25]))

        if stretch >= 8.0:
            needle_pt = str(rng.choice(["SES_light_ball", "SUK_medium_ball", "R_round"], p=[0.45, 0.40, 0.15]))
        elif st["fabric_weave"] == "denim":
            needle_pt = str(rng.choice(["R_round", "SUK_medium_ball"], p=[0.80, 0.20]))
        else:
            needle_pt = str(rng.choice(["R_round", "SES_light_ball"], p=[0.82, 0.18]))

        needle_hrs = float(np.clip(rng.exponential(4.2), 0.1, 22.0))

        # Inject ~3.5% clear process anomalies for OOD / anomaly evaluation
        is_injected_fault = rng.random() < 0.035
        if is_injected_fault:
            fault_mode = int(rng.integers(0, 3))
            if fault_mode == 0:
                needle_hrs = float(rng.uniform(14.0, 23.0))
                speed = float(rng.uniform(4300.0, 4950.0))
            elif fault_mode == 1:
                upper_t = float(np.clip(upper_t + rng.choice([-65.0, 70.0]), 42.0, 238.0))
            else:
                foot_p = float(rng.uniform(15.2, 18.0)) if gsm > 240 else float(rng.uniform(54.0, 64.0))

        # Physical defect risk equations anchored to StitchingNet Table 1 priors
        tension_imbalance = abs(upper_t - 3.8 * bobbin_t)
        needle_undersized = max(0.0, (tex * 1.45 + 35.0) - needle_nm)
        needle_oversized = max(0.0, needle_nm - (82.0 + 0.09 * gsm))
        wrong_point_stretch = 1.0 if (stretch >= 8.0 and needle_pt == "R_round") else 0.0

        # 1. Skipped stitch (~7-9% prevalence; dominant defect class per Paper 1)
        logit_skip = (
            -3.45
            + 0.22 * max(0.0, needle_hrs - 7.5)
            + 0.0012 * max(0.0, speed - 3600.0)
            + 0.08 * needle_undersized
            + 0.95 * wrong_point_stretch
            + 0.06 * max(0.0, 24.0 - foot_p)
            + rng.normal(0.0, 0.35)
        )
        # 2. Open seam / broken thread (~5-6% prevalence)
        logit_open = (
            -3.75
            + 0.045 * max(0.0, tension_imbalance - 18.0)
            + 0.035 * max(0.0, upper_t - 185.0)
            + 0.32 * max(0.0, 9.5 - spi)
            + 0.05 * max(0.0, 32.0 - tex)
            + rng.normal(0.0, 0.35)
        )
        # 3. Fabric damage / pinching / puckering (~4% prevalence)
        logit_damage = (
            -4.10
            + 0.095 * needle_oversized
            + 1.15 * wrong_point_stretch
            + 0.08 * max(0.0, foot_p - 44.0)
            + 0.14 * max(0.0, needle_hrs - 10.0)
            + 0.025 * max(0.0, upper_t - 150.0) * (140.0 / gsm)
            + rng.normal(0.0, 0.35)
        )
        # 4. Uneven stitching (~4% prevalence)
        logit_uneven = (
            -3.95
            + 0.042 * max(0.0, tension_imbalance - 15.0)
            + 0.0011 * max(0.0, speed - 3750.0)
            + 0.07 * max(0.0, 22.0 - foot_p)
            + 0.12 * max(0.0, needle_hrs - 9.0)
            + rng.normal(0.0, 0.35)
        )

        p_skip = float(_sigmoid(np.array([logit_skip]))[0])
        p_open = float(_sigmoid(np.array([logit_open]))[0])
        p_damage = float(_sigmoid(np.array([logit_damage]))[0])
        p_uneven = float(_sigmoid(np.array([logit_uneven]))[0])

        y_skip = int(rng.random() < p_skip)
        y_open = int(rng.random() < p_open)
        y_damage = int(rng.random() < p_damage)
        y_uneven = int(rng.random() < p_uneven)

        # Paper 7 tensile physics: seam strength increases with Thread Tex, SPI, and Fabric GSM,
        # penalized by tension imbalance and LSc vs SSa factor
        seam_bonus = 185.0 if st["seam"] == "LSc" else (45.0 if st["seam"] == "EFd" else 0.0)
        seam_strength = (
            60.0
            + 4.4 * tex
            + 14.5 * spi
            + 0.55 * gsm
            + seam_bonus
            - 1.4 * tension_imbalance
            - 42.0 * y_open
            + rng.normal(0.0, 14.0)
        )
        seam_strength = float(np.clip(seam_strength, 110.0, 880.0))

        # Paper 6 inspired AQL proxy rate
        defect_sum = y_skip + y_open + y_damage + y_uneven
        aql_rate = float(np.clip(0.008 + 0.028 * defect_sum + 0.015 * (p_skip + p_open) + rng.normal(0.0, 0.004), 0.0, 0.35))

        rows.append(
            {
                "record_id": f"REC-{i:06d}",
                "lot_id": f"LOT-{lot_idx:04d}",
                "garment_id": f"GAR-{i:06d}",
                "style_id": st["style_id"],
                "operator_shift": shift,
                "timestamp": ts,
                "data_origin": "synthetic_prior",
                "is_synthetic": True,
                "garment_type": st["garment_type"],
                "seam_type": st["seam"],
                "stitch_type": st["stitch"],
                "fabric_weave": st["fabric_weave"],
                "fabric_gsm": round(gsm, 2),
                "fabric_stretch_pct": round(stretch, 2),
                "ply_count": int(st["ply"]),
                "thread_tex": round(tex, 2),
                "ambient_temp_c": round(ambient_t, 2),
                "ambient_rh_pct": round(ambient_rh, 2),
                "machine_speed_spm": round(speed, 1),
                "upper_tension_cn": round(upper_t, 2),
                "bobbin_tension_cn": round(bobbin_t, 2),
                "stitch_density_spi": round(spi, 2),
                "presser_foot_pressure_n": round(foot_p, 2),
                "needle_size_nm": needle_nm,
                "needle_point_type": needle_pt,
                "needle_hours_used": round(needle_hrs, 2),
                "y_skipped_stitch": y_skip,
                "y_open_seam": y_open,
                "y_fabric_damage": y_damage,
                "y_uneven_stitching": y_uneven,
                "y_seam_strength_n": round(seam_strength, 2),
                "y_aql_defect_rate": round(aql_rate, 4),
                "y_any_defect": int(defect_sum > 0),
                "is_injected_fault": bool(is_injected_fault),
            }
        )

    df = pd.DataFrame(rows)
    validate_stage1_dataframe(df)
    target_path = out_path or (ROOT_DIR / "data" / "synthetic" / "stage1_process.parquet")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(target_path, index=False)
    return df


def generate_stage2_telemetry(
    stage1_df: pd.DataFrame,
    n_short_seams: int = 2400,
    short_len: int = 86,
    seed: int = 42,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Generate 4-channel stitch-by-stitch telemetry linked via record_id (6% anomaly prevalence)."""
    rng = np.random.default_rng(seed + 101)
    sample_df = stage1_df.iloc[:n_short_seams].reset_index(drop=True)
    records: list[dict[str, Any]] = []

    for idx, row in sample_df.iterrows():
        seam_id = f"SEAM-{idx:05d}"
        t = np.arange(short_len, dtype=np.float32)
        bobbin_base = float(row["bobbin_tension_cn"]) * (1.0 + 0.08 * np.sin(0.35 * t))
        upper_base = float(row["upper_tension_cn"]) * (1.0 + 0.06 * np.cos(0.35 * t))
        current_base = 420.0 + 0.14 * float(row["machine_speed_spm"]) + 0.25 * float(row["fabric_gsm"])
        vib_base = 0.45 + 0.00025 * float(row["machine_speed_spm"]) + 0.03 * float(row["needle_hours_used"])

        bobbin = bobbin_base + rng.normal(0.0, 1.8, short_len)
        upper = upper_base + rng.normal(0.0, 4.5, short_len)
        current = current_base + 18.0 * np.sin(0.2 * t) + rng.normal(0.0, 8.0, short_len)
        vib = vib_base + 0.12 * np.sin(0.5 * t) + rng.normal(0.0, 0.05, short_len)

        # Realistic ~6% factory anomaly prevalence (or Stage 1 fault correlation)
        is_anom = int((rng.random() < 0.06) or (row["y_skipped_stitch"] == 1 and rng.random() < 0.35))
        anom_mask = np.zeros(short_len, dtype=int)
        if is_anom:
            start = int(rng.integers(14, short_len - 14))
            width = int(rng.integers(5, 11))
            anom_mask[start : start + width] = 1
            mode = int(rng.integers(0, 3))
            if mode == 0:  # Skipped stitch drop in bobbin tension + vib spike
                bobbin[start : start + width] *= 0.42
                vib[start : start + width] += 0.85
            elif mode == 1:  # Upper tension jam + motor current surge
                upper[start : start + width] += 55.0
                current[start : start + width] += 180.0
            else:  # Bobbin oscillation / runout warning
                bobbin[start : start + width] += rng.normal(14.0, 5.0, width)
                upper[start : start + width] -= 28.0

        for s in range(short_len):
            records.append(
                {
                    "seam_id": seam_id,
                    "record_id": row["record_id"],
                    "lot_id": row["lot_id"],
                    "style_id": row["style_id"],
                    "stitch_idx": s,
                    "bobbin_tension_raw": round(float(bobbin[s]), 3),
                    "upper_tension_raw": round(float(upper[s]), 3),
                    "motor_current_ma": round(float(current[s]), 2),
                    "needle_bar_vib_rms": round(float(vib[s]), 4),
                    "y_stitch_anomaly": int(anom_mask[s]),
                    "y_seam_anomaly": is_anom,
                    "is_synthetic": True,
                }
            )

    tel_df = pd.DataFrame(records)
    target_path = out_path or (ROOT_DIR / "data" / "synthetic" / "stage2_telemetry.parquet")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tel_df.to_parquet(target_path, index=False)
    return tel_df


def generate_stage3_vision_dataset(
    stage1_df: pd.DataFrame,
    n_images: int = 720,
    img_size: int = 256,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic RGB woven/knit fabric & stitched seam images with bboxes & pixel masks (is_synthetic=True)."""
    rng = np.random.default_rng(seed + 202)
    img_dir = ROOT_DIR / "data" / "synthetic" / "vision_images"
    mask_dir = ROOT_DIR / "data" / "synthetic" / "vision_masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    palette_by_weave = {
        "plain": (215, 222, 232),
        "twill": (182, 168, 146),
        "jersey": (195, 205, 210),
        "rib": (155, 165, 175),
        "denim": (62, 86, 128),
        "satin": (228, 210, 215),
    }
    defect_classes = ["normal", "skipped_stitch", "broken_stitch", "pinched_fabric", "stain_damage"]
    manifest_rows: list[dict[str, Any]] = []

    sub_df = stage1_df.iloc[:n_images].reset_index(drop=True)
    for i, row in sub_df.iterrows():
        weave = str(row["fabric_weave"])
        base_rgb = np.array(palette_by_weave.get(weave, (180, 180, 180)), dtype=np.float32)

        # Render directional fabric weave texture
        yy, xx = np.mgrid[0:img_size, 0:img_size]
        if weave in ("denim", "twill"):
            tex_wave = 10.0 * np.sin(0.55 * (xx + yy)) + 5.0 * np.cos(0.4 * xx)
        elif weave in ("jersey", "rib"):
            tex_wave = 11.0 * np.sin(0.45 * xx) + 4.0 * np.sin(0.35 * yy)
        else:
            tex_wave = 6.0 * np.sin(0.6 * xx) + 6.0 * np.sin(0.6 * yy)

        noise = rng.normal(0.0, 5.5, (img_size, img_size, 1))
        arr = np.clip(base_rgb[None, None, :] + tex_wave[:, :, None] + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        mask = Image.new("L", (img_size, img_size), 0)
        draw = ImageDraw.Draw(img)
        mdraw = ImageDraw.Draw(mask)

        # Pick defect class from Stage 1 outcome or ~35% defect ratio for balanced detector training
        if row["y_skipped_stitch"] == 1:
            cls_name = "skipped_stitch"
        elif row["y_open_seam"] == 1:
            cls_name = "broken_stitch"
        elif row["y_fabric_damage"] == 1:
            cls_name = "pinched_fabric"
        elif rng.random() < 0.15:
            cls_name = "stain_damage"
        else:
            cls_name = "normal"
        cls_id = defect_classes.index(cls_name)

        # Draw central seam stitch line
        seam_y = img_size // 2
        thread_col = (240, 236, 220) if weave == "denim" else (55, 58, 66)
        bbox_xyxy: list[float] = []

        for sx in range(14, img_size - 14, 16):
            if cls_name == "skipped_stitch" and 100 <= sx <= 156:
                continue
            if cls_name == "broken_stitch" and 112 <= sx <= 144:
                draw.line([(sx, seam_y), (sx + 6, seam_y - 12)], fill=thread_col, width=2)
                continue
            draw.line([(sx, seam_y), (sx + 10, seam_y)], fill=thread_col, width=2)

        if cls_name == "skipped_stitch":
            bbox_xyxy = [96.0, float(seam_y - 16), 164.0, float(seam_y + 16)]
            mdraw.rectangle(bbox_xyxy, fill=255)
        elif cls_name == "broken_stitch":
            bbox_xyxy = [108.0, float(seam_y - 18), 152.0, float(seam_y + 14)]
            mdraw.rectangle(bbox_xyxy, fill=255)
        elif cls_name == "pinched_fabric":
            cx, cy = int(rng.integers(70, 185)), int(rng.integers(95, 160))
            draw.polygon([(cx - 18, cy), (cx, cy - 14), (cx + 18, cy + 8)], fill=(90, 80, 85))
            bbox_xyxy = [float(cx - 22), float(cy - 18), float(cx + 22), float(cy + 14)]
            mdraw.rectangle(bbox_xyxy, fill=255)
        elif cls_name == "stain_damage":
            cx, cy = int(rng.integers(60, 196)), int(rng.integers(60, 196))
            r = int(rng.integers(12, 22))
            draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=(120, 74, 46))
            bbox_xyxy = [float(cx - r - 2), float(cy - r - 2), float(cx + r + 2), float(cy + r + 2)]
            mdraw.ellipse(bbox_xyxy, fill=255)

        img_path = img_dir / f"img_{i:05d}.png"
        mask_path = mask_dir / f"mask_{i:05d}.png"
        img.save(img_path)
        mask.save(mask_path)

        manifest_rows.append(
            {
                "image_id": f"IMG-{i:05d}",
                "record_id": row["record_id"],
                "lot_id": row["lot_id"],
                "fabric_group": weave,
                "dataset_source": "synthetic_prior",
                "image_path": str(img_path),
                "pixel_mask_path": str(mask_path),
                "class_name": cls_name,
                "class_id": cls_id,
                "image_defect_label": int(cls_id > 0),
                "bbox_xyxy": bbox_xyxy,
                "is_synthetic": True,
            }
        )

    vis_df = pd.DataFrame(manifest_rows)
    vis_df.to_parquet(ROOT_DIR / "data" / "synthetic" / "stage3_vision_manifest.parquet", index=False)
    return vis_df
