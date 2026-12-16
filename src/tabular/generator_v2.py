"""Generator v2: physics-flavoured synthetic sewing-line world with a KNOWN data-generating process.

Everything produced here is SYNTHETIC (is_synthetic=True, data_origin='synthetic_prior_v2').

Design (see docs/ML_CHANGELOG.md):
  * 18 styles; weave / gsm / garment are decoupled across styles (several styles share a weave, gsm ranges overlap),
    so leave-one-style-out (LOGO) and leave-one-weave-out (LOFO) are different experiments.
  * Style mix drifts over time (styles are introduced / retired) -> the temporal split is a real shift.
  * Hidden confounders: operator shift (affects speed, tension discipline, needle-change habits AND defect risk),
    machine setup offset (unobserved true tension), thread-lot lint, true needle wear (hours + residual).
  * Defect logits use smooth interactions (speed x wear, humidity x imbalance, stretch x spi, ...).
  * Measurement artefacts: quantised dials, missing values, asymmetric label noise (inspector misses).
  * Shared latent seam state: telemetry statistics and image defects are generated from the SAME latents / realised
    defects (noisy), not copied from the labels.
  * Oracle sidecar: true probabilities (full-latent and feature-level), do-effects. NEVER part of the feature frame.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import ROOT_DIR

DATA_ORIGIN = "synthetic_prior_v2"
HEADS = ("skipped_stitch", "open_seam", "fabric_damage", "uneven_stitching")
TARGET_PREVALENCE = {"skipped_stitch": 0.085, "open_seam": 0.055, "fabric_damage": 0.040, "uneven_stitching": 0.045}
LABEL_MISS_RATE = 0.08      # inspector misses a real defect
LABEL_FALSE_ALARM = 0.004   # inspector flags a non-defect
SHIFTS = ("Shift_A_Senior", "Shift_B_Standard", "Shift_C_Trainee")
SHIFT_SPEED_BIAS = {"Shift_A_Senior": 300.0, "Shift_B_Standard": 0.0, "Shift_C_Trainee": -220.0}
SHIFT_UPPER_SD = {"Shift_A_Senior": 11.0, "Shift_B_Standard": 18.0, "Shift_C_Trainee": 27.0}
SHIFT_HOURS_SCALE = {"Shift_A_Senior": 3.2, "Shift_B_Standard": 4.2, "Shift_C_Trainee": 5.6}
SHIFT_DEFECT_EFFECT = {"Shift_A_Senior": -0.35, "Shift_B_Standard": 0.0, "Shift_C_Trainee": 0.45}
SPEED_SD = 380.0
N_MACHINES = 8
TENS_OFF_SD = 7.0
SIGNAL_SCALE_DEFAULT = 0.7

# (style_id, garment, weave, gsm, gsm_sd, stretch, ply, seam, stitch, tex)
_STYLES = [
    ("STY-OXFORD-SHIRT", "shirt", "plain", 135, 12, 2.5, 2, "SSa", "301", 30),
    ("STY-POPLIN-SHIRT", "shirt", "plain", 110, 10, 2.0, 2, "SSa", "301", 24),
    ("STY-CANVAS-TOTE", "bag", "plain", 190, 14, 1.5, 2, "LSc", "301", 45),
    ("STY-LINEN-DRESS", "dress", "plain", 150, 14, 3.0, 2, "SSa", "301", 27),
    ("STY-CHINO-PANT", "trouser", "twill", 265, 14, 3.0, 2, "LSc", "301", 50),
    ("STY-WORK-TWILL", "workwear", "twill", 310, 16, 2.0, 3, "LSc", "301", 60),
    ("STY-GAB-SKIRT", "skirt", "twill", 215, 12, 3.5, 2, "SSa", "301", 40),
    ("STY-TEE-JERSEY", "tshirt", "jersey", 175, 12, 14.0, 2, "EFd", "504", 27),
    ("STY-POLO-JERSEY", "polo", "jersey", 205, 12, 12.0, 2, "EFd", "504", 30),
    ("STY-LEGGING", "activewear", "jersey", 235, 14, 24.0, 2, "BSa", "401", 32),
    ("STY-ATHL-RIB", "activewear", "rib", 210, 12, 22.0, 2, "BSa", "401", 32),
    ("STY-HOODIE-RIB", "hoodie", "rib", 285, 16, 16.0, 3, "EFd", "504", 40),
    ("STY-DENIM-JKT", "jacket", "denim", 370, 18, 1.5, 3, "LSc", "301", 60),
    ("STY-DENIM-JEAN", "trouser", "denim", 330, 16, 2.5, 3, "LSc", "301", 55),
    ("STY-DENIM-SHIRT", "shirt", "denim", 285, 14, 2.0, 2, "SSa", "301", 45),
    ("STY-SILK-BLOUSE", "blouse", "satin", 95, 8, 2.0, 2, "SSa", "301", 21),
    ("STY-SATIN-SLIP", "dress", "satin", 80, 7, 3.0, 2, "SSa", "301", 20),
    ("STY-SATIN-LINING", "jacket", "satin", 120, 9, 2.5, 2, "EFd", "301", 24),
]
STYLE_CATALOG_V2: list[dict[str, Any]] = [
    dict(style_id=s[0], garment_type=s[1], fabric_weave=s[2], gsm=float(s[3]), gsm_sd=float(s[4]), stretch=float(s[5]),
         ply=int(s[6]), seam=s[7], stitch=s[8], tex=float(s[9]))
    for s in _STYLES
]


def _sp(x: np.ndarray) -> np.ndarray:
    """softplus"""
    return np.logaddexp(0.0, x)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def defect_linear_parts(F: dict[str, np.ndarray], L: dict[str, np.ndarray], shift_eff: np.ndarray) -> dict[str, np.ndarray]:
    """Systematic (pre-intercept, pre-scale) logit contributions of each defect head.

    F: observed physical settings/context (true, unmasked). L: latents. shift_eff: per-row operator effect.
    Returns raw linear parts plus the noise-free latent contribution split: `<head>` (all) .
    """
    gsm, stretch, tex, rh = F["gsm"], F["stretch"], F["tex"], F["rh"]
    speed, upper, bobbin, spi, foot = F["speed"], F["upper"], F["bobbin"], F["spi"], F["foot"]
    nm, hours, ply = F["nm"], F["hours"], F["ply"]
    wrong_pt = F["wrong_point"]
    v = speed / 1000.0
    wear = hours * (0.65 + 0.75 * gsm / 300.0) + 1.4 * L["wear_resid"]
    imb = (upper + L["tens_off"]) - 3.8 * bobbin
    aimb = np.abs(imb)
    under = _sp((tex * 1.45 + 35.0 - nm) / 2.0) / 3.0
    over = _sp((nm - (82.0 + 0.09 * gsm)) / 6.0)
    light = _sp((140.0 - gsm) / 25.0)

    skip = (
        0.85 * _sp((wear - 7.5) / 1.6) + 0.9 * _sp((v - 3.5) / 0.35) + 0.9 * under + 1.1 * wrong_pt
        + 0.55 * _sp((24.0 - foot) / 4.0) + 0.8 * np.maximum(0.0, v - 3.0) * np.maximum(0.0, wear - 4.0) / 8.0
        + 0.55 * L["feed_slip"] + 0.45 * L["lint"] + shift_eff
    )
    opn = (
        0.95 * _sp((aimb - 14.0) / 7.0) + 0.7 * _sp((upper - 170.0) / 18.0) + 0.85 * _sp((9.5 - spi) / 1.1)
        + 0.6 * _sp((32.0 - tex) / 4.0) + 0.55 * L["lint"] + 0.012 * np.maximum(0.0, rh - 60.0) * np.maximum(0.0, aimb - 8.0) / 5.0
        + shift_eff
    )
    dmg = (
        0.9 * over + 1.2 * wrong_pt + 0.6 * _sp((foot - 44.0) / 5.0) * (1.0 + 0.25 * (ply - 2.0))
        + 0.6 * _sp((wear - 10.0) / 1.8) + 0.5 * _sp((upper - 150.0) / 15.0) * light + 0.8 * shift_eff
    )
    unev = (
        0.6 * _sp((aimb - 12.0) / 7.0) + 0.55 * _sp((v - 3.7) / 0.35) + 0.55 * _sp((22.0 - foot) / 3.5)
        + 0.7 * _sp((wear - 9.0) / 1.8) + 0.04 * stretch * _sp((11.0 - spi) / 1.2) + 0.5 * L["feed_slip"] + shift_eff
    )
    return {"skipped_stitch": skip, "open_seam": opn, "fabric_damage": dmg, "uneven_stitching": unev,
            "_wear": wear, "_imb": imb}


def _row_noise_sd() -> float:
    return 0.30


def full_logits(parts: dict[str, np.ndarray], intercepts: dict[str, float], scale: float, row_noise: np.ndarray | None = None) -> dict[str, np.ndarray]:
    out = {}
    for k, h in enumerate(HEADS):
        z = intercepts[h] + scale * parts[h]
        if row_noise is not None:
            z = z + row_noise[:, k]
        out[h] = z
    return out


def _obs_prob(p_true: np.ndarray) -> np.ndarray:
    return p_true * (1.0 - LABEL_MISS_RATE) + (1.0 - p_true) * LABEL_FALSE_ALARM


# ---------------------------------------------------------------------------------------------
def generate_stage1_v2(
    n_rows: int = 12000,
    seed: int = 42,
    signal_scale: float = SIGNAL_SCALE_DEFAULT,
    n_lots: int | None = None,
    out_dir: Path | None = None,
    write: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Return (stage1_df, oracle_df, meta). oracle_df holds true probs + latents keyed by record_id."""
    rng = np.random.default_rng(seed)
    n_lots = n_lots or max(60, n_rows // 50)
    rows_per_lot = int(np.ceil(n_rows / n_lots))
    base_time = pd.Timestamp("2026-01-01 06:00:00")

    # ---- lot-level structure: style schedule with introductions / retirements ----
    n_styles = len(STYLE_CATALOG_V2)
    starts = rng.uniform(0.0, 0.55, n_styles)
    lens = rng.uniform(0.35, 0.65, n_styles)
    late = [2, 9, 14]  # CANVAS-TOTE, LEGGING, DENIM-SHIRT first appear late -> temporal-test novelty (3 different weaves)
    starts[late] = [0.72, 0.78, 0.74]
    lens[late] = 0.5
    lot_pos = (np.arange(n_lots) + 0.5) / n_lots
    lot_style = np.zeros(n_lots, dtype=int)
    for li, pos in enumerate(lot_pos):
        active = [s for s in range(n_styles) if starts[s] <= pos <= starts[s] + lens[s]]
        if not active:
            active = list(range(n_styles))
        lot_style[li] = rng.choice(active)
    lot_shift = rng.integers(0, 3, n_lots)
    lot_machine = rng.integers(0, N_MACHINES, n_lots)
    lot_lint = rng.normal(0.0, 1.0, n_lots)
    lot_tens_off = rng.normal(0.0, TENS_OFF_SD, n_lots)
    lot_feed = rng.normal(0.0, 1.0, n_lots)
    lot_tex_off = rng.choice([-4.0, 0.0, 0.0, 4.0], n_lots)
    lot_time = np.array([base_time + pd.Timedelta(hours=8.5 * i) for i in range(n_lots)], dtype="datetime64[ns]")

    lot_of_row = np.repeat(np.arange(n_lots), rows_per_lot)[:n_rows]
    n = len(lot_of_row)
    sty = lot_style[lot_of_row]
    S = STYLE_CATALOG_V2
    gsm = np.clip(np.array([S[i]["gsm"] for i in sty]) + rng.normal(0, 1, n) * np.array([S[i]["gsm_sd"] for i in sty]), 60.0, 450.0)
    gsm = np.round(gsm)
    stretch = np.clip(np.array([S[i]["stretch"] for i in sty]) + rng.normal(0, 1.0, n), 0.5, 32.0)
    tex = np.clip(np.array([S[i]["tex"] for i in sty]) + lot_tex_off[lot_of_row] + rng.normal(0, 2.0, n), 18.0, 80.0)
    ply = np.array([S[i]["ply"] for i in sty], dtype=float)
    weave = np.array([S[i]["fabric_weave"] for i in sty])
    shift_idx = lot_shift[lot_of_row]
    shift_names = np.array(SHIFTS)[shift_idx]
    day = lot_of_row * 8.5 / 24.0
    amb_t = np.clip(23.0 + 4.0 * np.sin(2 * np.pi * day / 90.0) + rng.normal(0, 1.4, n), 16.0, 34.0)
    amb_rh = np.clip(58.0 + 12.0 * np.cos(2 * np.pi * day / 70.0) + rng.normal(0, 5.0, n), 30.0, 88.0)

    speed_bias = np.array([SHIFT_SPEED_BIAS[s] for s in shift_names])
    base_speed = 3450.0 - 1.6 * np.maximum(0.0, gsm - 180.0) - 22.0 * np.maximum(0.0, stretch - 10.0) + speed_bias + 60.0 * (lot_of_row / n_lots)
    speed = np.clip(base_speed + rng.normal(0, SPEED_SD, n), 1250.0, 4950.0)
    ideal_upper = 55.0 + 0.32 * gsm + 0.55 * tex
    upper_sd = np.array([SHIFT_UPPER_SD[s] for s in shift_names])
    upper = np.clip(ideal_upper + rng.normal(0, 1, n) * upper_sd, 42.0, 238.0)
    bobbin = np.clip(upper / 3.8 + rng.normal(0, 4.5, n), 12.5, 64.0)
    spi = np.clip(14.5 - 0.018 * gsm + rng.normal(0, 1.3, n), 6.2, 17.8)
    foot = np.clip(20.0 + 0.08 * gsm + 0.25 * ply + rng.normal(0, 5.0, n), 15.5, 64.0)

    nm = np.empty(n, dtype=int)
    for i in range(n):
        g = gsm[i]
        if g < 140:
            nm[i] = rng.choice([70, 80, 90], p=[0.45, 0.45, 0.10])
        elif g < 260:
            nm[i] = rng.choice([80, 90, 100], p=[0.30, 0.55, 0.15])
        else:
            nm[i] = rng.choice([90, 100, 110], p=[0.20, 0.55, 0.25])
    pt = np.empty(n, dtype=object)
    for i in range(n):
        if stretch[i] >= 8.0:
            pt[i] = rng.choice(["SES_light_ball", "SUK_medium_ball", "R_round"], p=[0.45, 0.40, 0.15])
        elif weave[i] == "denim":
            pt[i] = rng.choice(["R_round", "SUK_medium_ball"], p=[0.80, 0.20])
        else:
            pt[i] = rng.choice(["R_round", "SES_light_ball"], p=[0.82, 0.18])
    hours_scale = np.array([SHIFT_HOURS_SCALE[s] for s in shift_names])
    hours = np.clip(rng.exponential(hours_scale), 0.1, 22.0)

    is_fault = rng.random(n) < 0.035
    fm = rng.integers(0, 3, n)
    m0 = is_fault & (fm == 0)
    hours[m0] = rng.uniform(14.0, 23.0, m0.sum())
    speed[m0] = rng.uniform(4300.0, 4950.0, m0.sum())
    m1 = is_fault & (fm == 1)
    upper[m1] = np.clip(upper[m1] + rng.choice([-65.0, 70.0], m1.sum()), 42.0, 238.0)
    m2 = is_fault & (fm == 2)
    foot[m2] = np.where(gsm[m2] > 240, rng.uniform(15.2, 18.0, m2.sum()), rng.uniform(54.0, 64.0, m2.sum()))

    # ---- quantised dials (what the operator / sensor actually records) ----
    speed = np.round(speed / 50.0) * 50.0
    upper = np.round(upper)
    bobbin = np.round(bobbin * 2.0) / 2.0
    spi = np.round(spi * 2.0) / 2.0
    foot = np.round(foot * 2.0) / 2.0
    hours = np.round(hours, 1)
    tex = np.round(tex, 1)
    stretch = np.round(stretch, 1)
    amb_t = np.round(amb_t, 1)
    amb_rh = np.round(amb_rh)

    wrong_pt = ((stretch >= 8.0) & (pt == "R_round")).astype(float)
    F = dict(gsm=gsm, stretch=stretch, tex=tex, rh=amb_rh, speed=speed, upper=upper, bobbin=bobbin, spi=spi, foot=foot,
             nm=nm.astype(float), hours=hours, ply=ply, wrong_point=wrong_pt)
    L = dict(wear_resid=rng.normal(0, 1, n), tens_off=lot_tens_off[lot_of_row] + rng.normal(0, 2.0, n),
             feed_slip=lot_feed[lot_of_row] * 0.7 + rng.normal(0, 0.7, n), lint=lot_lint[lot_of_row])
    shift_eff = np.array([SHIFT_DEFECT_EFFECT[s] for s in shift_names])
    parts = defect_linear_parts(F, L, shift_eff)
    row_noise = rng.normal(0, _row_noise_sd(), (n, len(HEADS)))

    # ---- calibrate intercepts so OBSERVED prevalence hits the targets ----
    intercepts: dict[str, float] = {}
    for k, h in enumerate(HEADS):
        lo, hi = -15.0, 5.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            pr = _obs_prob(_sigmoid(mid + signal_scale * parts[h] + row_noise[:, k])).mean()
            lo, hi = (mid, hi) if pr < TARGET_PREVALENCE[h] else (lo, mid)
        intercepts[h] = 0.5 * (lo + hi)
    zl = full_logits(parts, intercepts, signal_scale, row_noise)
    p_true = {h: _sigmoid(zl[h]) for h in HEADS}
    y_true = {h: (rng.random(n) < p_true[h]).astype(int) for h in HEADS}
    y_obs = {}
    for h in HEADS:
        miss = rng.random(n) < LABEL_MISS_RATE
        fa = rng.random(n) < LABEL_FALSE_ALARM
        y_obs[h] = np.where(y_true[h] == 1, (~miss).astype(int), fa.astype(int))
    defect_sum_true = sum(y_true[h] for h in HEADS)
    defect_sum_obs = sum(y_obs[h] for h in HEADS)

    seam_bonus = np.array([185.0 if S[i]["seam"] == "LSc" else (45.0 if S[i]["seam"] == "EFd" else 0.0) for i in sty])
    sd_strength = 10.0 + 0.006 * np.maximum(0.0, speed - 2500.0)
    seam_strength = np.clip(
        60.0 + 4.4 * tex + 14.5 * spi + 0.55 * gsm + seam_bonus - 1.4 * np.abs(parts["_imb"]) - 42.0 * y_true["open_seam"]
        - 6.0 * _sp((parts["_wear"] - 9.0) / 2.0) + rng.normal(0, 1, n) * sd_strength, 110.0, 880.0)
    aql = np.clip(0.008 + 0.028 * defect_sum_true + 0.015 * (p_true["skipped_stitch"] + p_true["open_seam"]) + rng.normal(0, 0.004, n), 0.0, 0.35)

    # ---- missingness (MCAR on ambient sensors; MAR on needle hours for trainee shift) ----
    amb_t_obs = np.where(rng.random(n) < 0.04, np.nan, amb_t)
    amb_rh_obs = np.where(rng.random(n) < 0.04, np.nan, amb_rh)
    miss_h = rng.random(n) < np.where(shift_idx == 2, 0.04, 0.01)
    hours_obs = np.where(miss_h, np.nan, hours)

    ts = lot_time[lot_of_row] + (rng.integers(0, 480, n) * np.timedelta64(1, "m")).astype("timedelta64[ns]")
    rec = [f"REC-{i:06d}" for i in range(n)]
    df = pd.DataFrame({
        "record_id": rec,
        "lot_id": [f"LOT-{li:04d}" for li in lot_of_row],
        "garment_id": [f"GAR-{i:06d}" for i in range(n)],
        "style_id": [S[i]["style_id"] for i in sty],
        "operator_shift": shift_names,
        "timestamp": pd.to_datetime(ts),
        "data_origin": DATA_ORIGIN,
        "is_synthetic": True,
        "garment_type": [S[i]["garment_type"] for i in sty],
        "seam_type": [S[i]["seam"] for i in sty],
        "stitch_type": [S[i]["stitch"] for i in sty],
        "fabric_weave": weave,
        "fabric_gsm": gsm,
        "fabric_stretch_pct": stretch,
        "ply_count": ply.astype(int),
        "thread_tex": tex,
        "ambient_temp_c": amb_t_obs,
        "ambient_rh_pct": amb_rh_obs,
        "machine_speed_spm": speed,
        "upper_tension_cn": upper,
        "bobbin_tension_cn": bobbin,
        "stitch_density_spi": spi,
        "presser_foot_pressure_n": foot,
        "needle_size_nm": nm,
        "needle_point_type": pt,
        "needle_hours_used": hours_obs,
        "y_skipped_stitch": y_obs["skipped_stitch"],
        "y_open_seam": y_obs["open_seam"],
        "y_fabric_damage": y_obs["fabric_damage"],
        "y_uneven_stitching": y_obs["uneven_stitching"],
        "y_seam_strength_n": np.round(seam_strength, 2),
        "y_aql_defect_rate": np.round(aql, 4),
        "y_any_defect": (defect_sum_obs > 0).astype(int),
        "is_injected_fault": is_fault,
    })
    oracle = pd.DataFrame({
        "record_id": rec,
        **{f"p_true_{h}": p_true[h] for h in HEADS},
        **{f"y_true_{h}": y_true[h] for h in HEADS},
        "machine_id": lot_machine[lot_of_row],
        "wear_resid": L["wear_resid"], "tens_off": L["tens_off"], "feed_slip": L["feed_slip"], "lint": L["lint"],
        "hours_true": hours, "rh_true": amb_rh,
        "shift_idx": shift_idx, "wear_eff": parts["_wear"], "imb_true": parts["_imb"],
        **{f"rown_{k}": row_noise[:, k] for k in range(len(HEADS))},
    })
    # exact (full-latent) any-defect probability on the observed-label scale
    p_obs = [_obs_prob(p_true[h]) for h in HEADS]
    oracle["p_obs_any_full"] = 1.0 - np.prod([1.0 - p for p in p_obs], axis=0)
    meta = {"generator": "v2", "seed": seed, "n_rows": int(n), "n_lots": int(n_lots), "signal_scale": signal_scale,
            "intercepts": intercepts, "label_miss_rate": LABEL_MISS_RATE, "label_false_alarm": LABEL_FALSE_ALARM,
            "target_prevalence": TARGET_PREVALENCE, "n_styles": n_styles,
            "observed_prevalence": {h: float(y_obs[h].mean()) for h in HEADS},
            "true_prevalence": {h: float(y_true[h].mean()) for h in HEADS}}
    if write:
        out = out_dir or (ROOT_DIR / "data" / "synthetic")
        out.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / "stage1_process.parquet", index=False)
        oracle.to_parquet(out / "stage1_oracle.parquet", index=False)
        (out / "generator_v2_meta.json").write_text(json.dumps(meta, indent=2))
    return df, oracle, meta


# ---------------------------------------------------------------------------------------------
# Oracle utilities
def _feature_dict(df: pd.DataFrame, fill_from: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    def col(name: str) -> np.ndarray:
        return df[name].to_numpy(dtype=float)

    pt = df["needle_point_type"].astype(str).to_numpy()
    wrong = ((col("fabric_stretch_pct") >= 8.0) & (pt == "R_round")).astype(float)
    return dict(gsm=col("fabric_gsm"), stretch=col("fabric_stretch_pct"), tex=col("thread_tex"),
                rh=np.nan_to_num(col("ambient_rh_pct"), nan=58.0), speed=col("machine_speed_spm"),
                upper=col("upper_tension_cn"), bobbin=col("bobbin_tension_cn"), spi=col("stitch_density_spi"),
                foot=col("presser_foot_pressure_n"), nm=col("needle_size_nm"),
                hours=np.nan_to_num(col("needle_hours_used"), nan=4.2), ply=col("ply_count"), wrong_point=wrong)


def load_meta(path: Path | None = None) -> dict[str, Any]:
    p = path or (ROOT_DIR / "data" / "synthetic" / "generator_v2_meta.json")
    return json.loads(Path(p).read_text())


def oracle_feature_probs(df: pd.DataFrame, meta: dict[str, Any] | None = None, n_draws: int = 192, seed: int = 0,
                         oracle: pd.DataFrame | None = None) -> pd.DataFrame:
    """Feature-level Bayes oracle: P(y_obs=1 | observed Stage-1 features), marginalising all hidden latents
    (machine offset, wear residual, feed slip, lint, row noise) by Monte Carlo and the hidden operator shift by its exact
    posterior given (speed, upper-tension deviation, needle-hours).

    `oracle`: sidecar frame (hours_true / rh_true) used to un-mask missing sensor values; otherwise fallbacks are used.
    Returns DataFrame [p_feat_<head>, p_feat_any] on the OBSERVED-label scale.
    """
    meta = meta or load_meta()
    rng = np.random.default_rng(seed)
    F = _feature_dict(df)
    if oracle is not None:  # un-mask ONLY missing sensor values (modified settings in `df` are respected)
        o_ = oracle.set_index("record_id").loc[df["record_id"]]
        F["hours"] = np.where(df["needle_hours_used"].isna().to_numpy(), o_["hours_true"].to_numpy(dtype=float), F["hours"])
        F["rh"] = np.where(df["ambient_rh_pct"].isna().to_numpy(), o_["rh_true"].to_numpy(dtype=float), F["rh"])
    n = len(df)
    icpt = meta["intercepts"]
    scale = meta["signal_scale"]
    gsm, stretch, tex = F["gsm"], F["stretch"], F["tex"]
    # shift posterior
    base_speed = 3450.0 - 1.6 * np.maximum(0.0, gsm - 180.0) - 22.0 * np.maximum(0.0, stretch - 10.0)
    ideal_upper = 55.0 + 0.32 * gsm + 0.55 * tex
    logw = np.zeros((n, 3))
    for s, name in enumerate(SHIFTS):
        mu = base_speed + SHIFT_SPEED_BIAS[name]
        logw[:, s] = (-0.5 * ((F["speed"] - mu) / SPEED_SD) ** 2
                      - np.log(SHIFT_UPPER_SD[name]) - 0.5 * ((F["upper"] - ideal_upper) / SHIFT_UPPER_SD[name]) ** 2
                      - np.log(SHIFT_HOURS_SCALE[name]) - F["hours"] / SHIFT_HOURS_SCALE[name])
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(axis=1, keepdims=True)
    acc = {h: np.zeros(n) for h in HEADS}
    acc_any = np.zeros(n)
    tot_sd = np.sqrt(TENS_OFF_SD ** 2 + 2.0 ** 2)
    for s, name in enumerate(SHIFTS):
        se = np.full(n, SHIFT_DEFECT_EFFECT[name])
        ph = {h: np.zeros(n) for h in HEADS}
        pany = np.zeros(n)
        for _ in range(n_draws):
            Lm = dict(wear_resid=rng.normal(0, 1, n), tens_off=rng.normal(0, tot_sd, n),
                      feed_slip=rng.normal(0, np.sqrt(0.49 + 0.49), n), lint=rng.normal(0, 1, n))
            parts = defect_linear_parts(F, Lm, se)
            rn = rng.normal(0, _row_noise_sd(), (n, len(HEADS)))
            zl = full_logits(parts, icpt, scale, rn)
            q = np.ones(n)
            for h in HEADS:
                po = _obs_prob(_sigmoid(zl[h]))
                ph[h] += po
                q *= (1.0 - po)
            pany += 1.0 - q
        for h in HEADS:
            acc[h] += w[:, s] * ph[h] / n_draws
        acc_any += w[:, s] * pany / n_draws
    out = pd.DataFrame({f"p_feat_{h}": acc[h] for h in HEADS})
    out["p_feat_any"] = acc_any
    return out


def true_do_effect(df: pd.DataFrame, oracle: pd.DataFrame, treatment: str, delta_fn, meta: dict[str, Any] | None = None) -> dict[str, float]:
    """Oracle average treatment effect on P(any observed defect) of the intervention  T -> T + delta (rowwise).

    Hidden latents and operator shift are held at their TRUE per-row values (an actual do-intervention on the row).
    `treatment` in {speed, hours, imbalance, spi, foot, upper}; `delta_fn(df)->array of increments`.
    Intervening on `imbalance` changes the bobbin tension: bobbin' = bobbin - delta/3.8.
    """
    meta = meta or load_meta()
    o = oracle.set_index("record_id").loc[df["record_id"]].reset_index()
    base = _feature_dict(df)
    base["hours"] = o["hours_true"].to_numpy(dtype=float)
    base["rh"] = o["rh_true"].to_numpy(dtype=float)
    L = dict(wear_resid=o["wear_resid"].to_numpy(), tens_off=o["tens_off"].to_numpy(), feed_slip=o["feed_slip"].to_numpy(), lint=o["lint"].to_numpy())
    se = np.array([SHIFT_DEFECT_EFFECT[SHIFTS[i]] for i in o["shift_idx"].to_numpy()])
    rn = o[[f"rown_{k}" for k in range(len(HEADS))]].to_numpy()

    def p_any(Fm: dict[str, np.ndarray]) -> np.ndarray:
        z = full_logits(defect_linear_parts(Fm, L, se), meta["intercepts"], meta["signal_scale"], rn)
        q = np.ones(len(df))
        for h in HEADS:
            q *= 1.0 - _obs_prob(_sigmoid(z[h]))
        return 1.0 - q

    d = np.asarray(delta_fn(df), dtype=float)
    F1 = {k: v.copy() for k, v in base.items()}
    if treatment == "speed":
        F1["speed"] = np.clip(F1["speed"] + d, 1250.0, 4950.0)
    elif treatment == "hours":
        F1["hours"] = np.clip(F1["hours"] + d, 0.1, 22.0)
    elif treatment == "imbalance":
        F1["bobbin"] = np.clip(F1["bobbin"] - d / 3.8, 12.5, 64.0)
    elif treatment == "spi":
        F1["spi"] = np.clip(F1["spi"] + d, 6.2, 17.8)
    elif treatment == "foot":
        F1["foot"] = np.clip(F1["foot"] + d, 15.5, 64.0)
    elif treatment == "upper":
        F1["upper"] = np.clip(F1["upper"] + d, 42.0, 238.0)
    else:
        raise ValueError(treatment)
    eff = p_any(F1) - p_any(base)
    return {"ate": float(eff.mean()), "ate_se": float(eff.std() / np.sqrt(len(eff)))}


# ---------------------------------------------------------------------------------------------
# Stage 2 / Stage 3 generated from the SAME latent state
TEL_CHANNELS = ("bobbin_tension_raw", "upper_tension_raw", "motor_current_ma", "needle_bar_vib_rms")


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    x = np.zeros(n)
    x[0] = rng.normal(0, sd)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def generate_stage2_v2(stage1: pd.DataFrame, oracle: pd.DataFrame, frac: float = 0.34, short_len: int = 86, seed: int = 42,
                       out_path: Path | None = None) -> pd.DataFrame:
    """Telemetry for a machine-based subset (sensor-retrofitted machines ~ MNAR) conditioned on latent state.

    Channel statistics depend on the hidden latents (true tension offset, wear, feed slip, lint). Transient
    anomalies are caused by REALISED defects (skip / open / uneven) with partial amplitude (0.8-2.6 sigma), plus
    spurious process anomalies unrelated to Stage-1 outcomes. is_synthetic=True.
    """
    rng = np.random.default_rng(seed + 101)
    o = oracle.set_index("record_id").loc[stage1["record_id"]].reset_index()
    machines = np.sort(o["machine_id"].unique())
    n_sens = max(1, int(round(frac * len(machines))))
    sens_m = set(rng.choice(machines, n_sens, replace=False).tolist())
    sel = np.where(o["machine_id"].isin(sens_m).to_numpy())[0]
    recs: list[pd.DataFrame] = []
    t = np.arange(short_len, dtype=np.float32)
    sensor_bias = {m: rng.normal(0, 2.5) for m in range(N_MACHINES)}
    for idx, i in enumerate(sel):
        r = stage1.iloc[i]
        lat = o.iloc[i]
        mb = sensor_bias[int(lat["machine_id"])]
        up_true = r["upper_tension_cn"] + lat["tens_off"]
        wear = lat["wear_eff"]
        bobbin = r["bobbin_tension_cn"] * (1.0 + 0.07 * np.sin(0.35 * t)) + _ar1(rng, short_len, 0.6, 1.8 + 0.5 * max(0.0, lat["lint"]))
        upper = up_true * (1.0 + 0.05 * np.cos(0.35 * t)) + mb + _ar1(rng, short_len, 0.6, 4.5)
        cur = 420.0 + 0.14 * r["machine_speed_spm"] + 0.25 * r["fabric_gsm"] + 18.0 * np.sin(0.2 * t) + _ar1(rng, short_len, 0.5, 8.0 + 3.0 * abs(lat["feed_slip"]))
        vib = 0.45 + 0.00025 * r["machine_speed_spm"] + 0.022 * wear + 0.12 * np.sin(0.5 * t) + _ar1(rng, short_len, 0.5, 0.05)
        yt = {h: int(lat[f"y_true_{h}"]) for h in HEADS}
        p_anom = 0.03 + 0.62 * yt["skipped_stitch"] + 0.45 * yt["open_seam"] + 0.30 * yt["uneven_stitching"]
        is_anom = int(rng.random() < min(0.92, p_anom))
        mask = np.zeros(short_len, dtype=int)
        if is_anom:
            start = int(rng.integers(12, short_len - 14))
            width = int(rng.integers(4, 11))
            mask[start:start + width] = 1
            amp = rng.uniform(0.8, 2.6)
            if yt["skipped_stitch"]:
                mode = 0
            elif yt["open_seam"]:
                mode = 1
            elif yt["uneven_stitching"]:
                mode = 2
            else:
                mode = int(rng.integers(0, 3))
            sl = slice(start, start + width)
            if mode == 0:
                bobbin[sl] *= 1.0 - 0.10 * amp
                vib[sl] += 0.07 * amp
            elif mode == 1:
                upper[sl] += 6.5 * amp
                cur[sl] += 20.0 * amp
            else:
                bobbin[sl] += rng.normal(1.6 * amp, 1.2 * amp, width)
                upper[sl] -= 4.0 * amp
        seam_id = f"SEAM-{idx:05d}"
        recs.append(pd.DataFrame({
            "seam_id": seam_id, "record_id": r["record_id"], "lot_id": r["lot_id"], "style_id": r["style_id"],
            "stitch_idx": np.arange(short_len),
            "bobbin_tension_raw": np.round(bobbin, 3), "upper_tension_raw": np.round(upper, 3),
            "motor_current_ma": np.round(cur, 2), "needle_bar_vib_rms": np.round(vib, 4),
            "y_stitch_anomaly": mask, "y_seam_anomaly": is_anom, "is_synthetic": True,
        }))
    tel = pd.concat(recs, ignore_index=True)
    target = out_path or (ROOT_DIR / "data" / "synthetic" / "stage2_telemetry.parquet")
    target.parent.mkdir(parents=True, exist_ok=True)
    tel.to_parquet(target, index=False)
    return tel


def generate_stage3_v2(stage1: pd.DataFrame, oracle: pd.DataFrame, n_images: int = 1800, img_size: int = 256, seed: int = 42) -> pd.DataFrame:
    """Seam images for a random record subset. Defect class follows the REALISED (pre-label-noise) defect with
    visibility prob 0.85; random position/size/lighting/blur; 7% non-Stage-1 blemishes. is_synthetic=True."""
    from PIL import Image, ImageDraw, ImageFilter

    rng = np.random.default_rng(seed + 202)
    img_dir = ROOT_DIR / "data" / "synthetic" / "vision_images"
    mask_dir = ROOT_DIR / "data" / "synthetic" / "vision_masks"
    for d in (img_dir, mask_dir):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.png"):
            f.unlink()
    palette = {"plain": (215, 222, 232), "twill": (182, 168, 146), "jersey": (195, 205, 210), "rib": (155, 165, 175),
               "denim": (62, 86, 128), "satin": (228, 210, 215)}
    classes = ["normal", "skipped_stitch", "broken_stitch", "pinched_fabric", "stain_damage"]
    o = oracle.set_index("record_id").loc[stage1["record_id"]].reset_index()
    sel = np.sort(rng.choice(len(stage1), min(n_images, len(stage1)), replace=False))
    yy, xx = np.mgrid[0:img_size, 0:img_size]
    rows = []
    for j, i in enumerate(sel):
        r = stage1.iloc[i]
        lat = o.iloc[i]
        weave = str(r["fabric_weave"])
        base = np.array(palette.get(weave, (180, 180, 180)), dtype=np.float32) * rng.uniform(0.85, 1.12)
        f1, f2 = rng.uniform(0.35, 0.65), rng.uniform(0.3, 0.55)
        if weave in ("denim", "twill"):
            tw = 10 * np.sin(f1 * (xx + yy) + rng.uniform(0, 6)) + 5 * np.cos(f2 * xx)
        elif weave in ("jersey", "rib"):
            tw = 11 * np.sin(f1 * xx) + 4 * np.sin(f2 * yy)
        else:
            tw = 6 * np.sin(1.2 * f1 * xx) + 6 * np.sin(1.2 * f1 * yy)
        light = (rng.uniform(-14, 14) * (xx / img_size - 0.5) + rng.uniform(-14, 14) * (yy / img_size - 0.5))[:, :, None]
        arr = np.clip(base[None, None, :] + tw[:, :, None] + light + rng.normal(0, rng.uniform(4, 9), (img_size, img_size, 1)), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        mask = Image.new("L", (img_size, img_size), 0)
        dr, mdr = ImageDraw.Draw(img), ImageDraw.Draw(mask)
        if lat["y_true_skipped_stitch"] and rng.random() < 0.85:
            cls = "skipped_stitch"
        elif lat["y_true_open_seam"] and rng.random() < 0.85:
            cls = "broken_stitch"
        elif lat["y_true_fabric_damage"] and rng.random() < 0.85:
            cls = "pinched_fabric"
        elif rng.random() < 0.07:
            cls = "stain_damage"
        else:
            cls = "normal"
        seam_y = int(rng.integers(90, 170))
        thread = (240, 236, 220) if weave == "denim" else (55, 58, 66)
        thread = tuple(int(np.clip(c * rng.uniform(0.8, 1.15), 0, 255)) for c in thread)
        gx0 = int(rng.integers(70, 160))
        gw = int(rng.integers(30, 70))
        bbox: list[float] = []
        step = int(rng.integers(13, 19))
        for sx in range(int(rng.integers(8, 20)), img_size - 14, step):
            if cls == "skipped_stitch" and gx0 <= sx <= gx0 + gw:
                continue
            if cls == "broken_stitch" and gx0 <= sx <= gx0 + gw // 2:
                dr.line([(sx, seam_y), (sx + 6, seam_y - int(rng.integers(8, 15)))], fill=thread, width=2)
                continue
            dr.line([(sx, seam_y), (sx + step - 6, seam_y + int(rng.integers(-1, 2)))], fill=thread, width=2)
        if cls == "skipped_stitch":
            bbox = [float(gx0 - 4), float(seam_y - 14), float(gx0 + gw + 4), float(seam_y + 14)]
        elif cls == "broken_stitch":
            bbox = [float(gx0 - 4), float(seam_y - 18), float(gx0 + gw // 2 + 6), float(seam_y + 10)]
        elif cls == "pinched_fabric":
            cx, cy = int(rng.integers(60, 195)), int(seam_y + rng.integers(-18, 18))
            s = int(rng.integers(12, 24))
            dr.polygon([(cx - s, cy), (cx, cy - int(0.8 * s)), (cx + s, cy + int(0.5 * s))], fill=tuple(int(c) for c in (base * 0.55)))
            bbox = [float(cx - s - 4), float(cy - 0.8 * s - 4), float(cx + s + 4), float(cy + 0.5 * s + 4)]
        elif cls == "stain_damage":
            cx, cy = int(rng.integers(50, 206)), int(rng.integers(50, 206))
            rr = int(rng.integers(9, 24))
            dr.ellipse([(cx - rr, cy - rr), (cx + rr, cy + rr)], fill=(int(rng.integers(100, 140)), int(rng.integers(60, 90)), int(rng.integers(35, 60))))
            bbox = [float(cx - rr - 2), float(cy - rr - 2), float(cx + rr + 2), float(cy + rr + 2)]
        if bbox:
            mdr.rectangle(bbox, fill=255)
        blur = rng.uniform(0, 1.3)
        if blur > 0.3:
            img = img.filter(ImageFilter.GaussianBlur(blur))
        ip, mp = img_dir / f"img_{j:05d}.png", mask_dir / f"mask_{j:05d}.png"
        img.save(ip)
        mask.save(mp)
        cid = classes.index(cls)
        rows.append({"image_id": f"IMG-{j:05d}", "record_id": r["record_id"], "lot_id": r["lot_id"], "fabric_group": weave,
                     "dataset_source": "synthetic_prior_v2", "image_path": str(ip), "pixel_mask_path": str(mp),
                     "class_name": cls, "class_id": cid, "image_defect_label": int(cid > 0), "bbox_xyxy": bbox, "is_synthetic": True})
    vis = pd.DataFrame(rows)
    vis.to_parquet(ROOT_DIR / "data" / "synthetic" / "stage3_vision_manifest.parquet", index=False)
    return vis
