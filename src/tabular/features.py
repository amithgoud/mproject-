"""Domain-knowledge feature engineering (Stage-1 columns only; no labels, no oracle, no identifiers).

These features encode generic sewing-physics priors (tension balance 1:3.8, needle/thread/fabric pairing, wear-speed
interaction ...). NOTE: they were written by the same team that wrote the synthetic generator, so gains of `*_eng`
models over raw-feature models are an upper bound of what domain knowledge buys on real data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.tabular.preprocessing import CATEGORICAL_COLS, NUMERIC_COLS

CAT_LEVELS = {
    "fabric_weave": ["plain", "twill", "jersey", "rib", "denim", "satin"],
    "seam_type": ["SSa", "LSc", "EFd", "BSa"],
    "stitch_type": ["301", "401", "504"],
    "needle_point_type": ["R_round", "SES_light_ball", "SUK_medium_ball", "LR_leather_wedge"],
    "garment_type": ["shirt", "trouser", "tshirt", "activewear", "jacket", "blouse", "bag", "dress", "workwear", "skirt",
                     "polo", "hoodie"],
}
GBDT_CAT_COLS = ["garment_type", "seam_type", "stitch_type", "fabric_weave", "needle_point_type"]


def engineered_numeric(df: pd.DataFrame) -> pd.DataFrame:
    g = lambda c: df[c].astype(float)  # noqa: E731
    gsm, tex, stretch = g("fabric_gsm"), g("thread_tex"), g("fabric_stretch_pct")
    speed, upper, bobbin = g("machine_speed_spm"), g("upper_tension_cn"), g("bobbin_tension_cn")
    spi, foot, nm, hours = g("stitch_density_spi"), g("presser_foot_pressure_n"), g("needle_size_nm"), g("needle_hours_used")
    rh, ply = g("ambient_rh_pct"), g("ply_count")
    imb = upper - 3.8 * bobbin
    aimb = imb.abs()
    wear = hours * (0.65 + 0.75 * gsm / 300.0)
    wrong = ((stretch >= 8.0) & (df["needle_point_type"].astype(str) == "R_round")).astype(float)
    out = pd.DataFrame({c: g(c) for c in NUMERIC_COLS})
    relu = lambda s: s.clip(lower=0.0)  # noqa: E731
    out["tension_ratio"] = upper / bobbin
    out["tension_imbalance"] = imb
    out["tension_abs_imbalance"] = aimb
    out["speed_k"] = speed / 1000.0
    out["wear_eff"] = wear
    out["speed_x_wear"] = (speed / 1000.0 - 3.0).clip(lower=0.0) * (wear - 4.0).clip(lower=0.0)
    out["needle_ideal_gap"] = nm - (82.0 + 0.09 * gsm)
    out["needle_undersize"] = tex * 1.45 + 35.0 - nm
    out["wrong_point_stretch"] = wrong
    out["upper_dev_ideal"] = upper - (55.0 + 0.32 * gsm + 0.55 * tex)
    out["spi_dev_ideal"] = spi - (14.5 - 0.018 * gsm)
    out["foot_dev_ideal"] = foot - (20.0 + 0.08 * gsm + 0.25 * ply)
    out["stretch_x_lowspi"] = stretch * relu(11.0 - spi)
    out["rh_x_imb"] = relu(rh - 60.0) * relu(aimb - 8.0)
    out["h_hours"] = relu(hours - 7.5)
    out["h_speed"] = relu(speed - 3500.0)
    out["h_foot_low"] = relu(24.0 - foot)
    out["h_foot_high"] = relu(foot - 44.0)
    out["h_spi_low"] = relu(9.5 - spi)
    out["h_aimb"] = relu(aimb - 14.0)
    out["h_upper_high"] = relu(upper - 170.0)
    out["h_tex_low"] = relu(32.0 - tex)
    out["light_fabric"] = relu(140.0 - gsm)
    return out


def gbdt_frame(df: pd.DataFrame, as_category: bool) -> pd.DataFrame:
    X = engineered_numeric(df)
    for c in GBDT_CAT_COLS:
        s = df[c].astype(str)
        X[c] = pd.Categorical(s, categories=CAT_LEVELS[c]) if as_category else s.to_numpy()
    return X


def flat_matrix(df: pd.DataFrame, engineered: bool) -> pd.DataFrame:
    X = engineered_numeric(df) if engineered else pd.DataFrame({c: df[c].astype(float) for c in NUMERIC_COLS})
    X["needle_size_nm"] = df["needle_size_nm"].astype(float)
    for c in GBDT_CAT_COLS:
        for lv in CAT_LEVELS[c]:
            X[f"{c}__{lv}"] = (df[c].astype(str) == lv).astype(float).to_numpy()
    return X.loc[:, ~X.columns.duplicated()]
