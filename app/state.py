"""Session state, lever definitions, cached scoring."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import backend as be

_STYLES_FALLBACK = {
    "STY-OXFORD-SHIRT": dict(garment_type="shirt", fabric_weave="plain", fabric_gsm=135.0, fabric_stretch_pct=2.5, ply_count=2, seam_type="SSa", stitch_type="301", thread_tex=30.0),
    "STY-CHINO-PANT": dict(garment_type="trouser", fabric_weave="twill", fabric_gsm=265.0, fabric_stretch_pct=3.0, ply_count=2, seam_type="LSc", stitch_type="301", thread_tex=50.0),
    "STY-TEE-JERSEY": dict(garment_type="tshirt", fabric_weave="jersey", fabric_gsm=175.0, fabric_stretch_pct=14.0, ply_count=2, seam_type="EFd", stitch_type="504", thread_tex=27.0),
    "STY-ATHL-RIB": dict(garment_type="activewear", fabric_weave="rib", fabric_gsm=210.0, fabric_stretch_pct=22.0, ply_count=2, seam_type="BSa", stitch_type="401", thread_tex=32.0),
    "STY-DENIM-JKT": dict(garment_type="jacket", fabric_weave="denim", fabric_gsm=370.0, fabric_stretch_pct=1.5, ply_count=3, seam_type="LSc", stitch_type="301", thread_tex=60.0),
    "STY-SILK-BLOUSE": dict(garment_type="blouse", fabric_weave="satin", fabric_gsm=95.0, fabric_stretch_pct=2.0, ply_count=2, seam_type="SSa", stitch_type="301", thread_tex=21.0),
}
def styles() -> dict:
    cat = be.style_catalog()
    if not cat:
        return _STYLES_FALLBACK
    return {c["style_id"]: dict(garment_type=c["garment_type"], fabric_weave=c["fabric_weave"], fabric_gsm=float(c["gsm"]),
                                fabric_stretch_pct=float(c["stretch"]), ply_count=int(c["ply"]), seam_type=c["seam"],
                                stitch_type=str(c["stitch"]), thread_tex=float(c["tex"])) for c in cat}


# key, label, unit, global lo, hi, step
LEVERS = [
    ("machine_speed_spm", "Machine speed", "spm", 1200.0, 5000.0, 50.0),
    ("upper_tension_cn", "Upper thread tension", "cN", 40.0, 240.0, 2.0),
    ("bobbin_tension_cn", "Bobbin tension", "cN", 12.0, 65.0, 1.0),
    ("stitch_density_spi", "Stitch density", "spi", 6.0, 18.0, 0.5),
    ("presser_foot_pressure_n", "Presser foot pressure", "N", 15.0, 65.0, 1.0),
    ("needle_hours_used", "Needle hours used", "h", 0.0, 24.0, 0.5),
]
LEVER_KEYS = [l[0] for l in LEVERS]
NEEDLES = [70, 80, 90, 100, 110]
POINTS = ["R_round", "SES_light_ball", "SUK_medium_ball", "LR_leather_wedge"]
SCALE = 0.40  # full scale of risk meters


def style_defaults(style: str) -> dict:
    d = dict(styles()[style])
    d["style_id"] = style
    d.update(ambient_temp_c=24.0, ambient_rh_pct=55.0, needle_size_nm=80, needle_point_type="R_round", needle_hours_used=4.0)
    b = be.oem_bounds(d) or {l[0]: (l[3], l[4]) for l in LEVERS}
    pos = dict(machine_speed_spm=0.55, upper_tension_cn=0.45, bobbin_tension_cn=0.45, stitch_density_spi=0.5, presser_foot_pressure_n=0.5)
    for k, f in pos.items():
        lo, hi = b.get(k, (dict((l[0], (l[3], l[4])) for l in LEVERS)[k]))
        step = dict((l[0], l[5]) for l in LEVERS)[k]
        d[k] = round((lo + f * (hi - lo)) / step) * step
    d["bobbin_tension_cn"] = float(min(max(round(d["upper_tension_cn"] / 3.8), b["bobbin_tension_cn"][0]), b["bobbin_tension_cn"][1]))
    for nm in NEEDLES:
        for pt in (["SES_light_ball"] if d["fabric_weave"] in ("jersey", "rib") else ["R_round"]):
            if be.oem_validate(dict(d, needle_size_nm=nm, needle_point_type=pt))["valid"]:
                d.update(needle_size_nm=nm, needle_point_type=pt)
                return d
    return d


def init() -> None:
    ss = st.session_state
    if "S" not in ss:
        ss.S = style_defaults("STY-TEE-JERSEY" if "STY-TEE-JERSEY" in styles() else next(iter(styles())))
    if "L" not in ss:
        ss.L = dict(ss.S)
    ss.setdefault("mode", 1)
    ss.setdefault("nav", "Line Console")
    ss.setdefault("tel", None)      # telemetry result for mode 2
    ss.setdefault("vis", None)      # vision result for mode 3
    ss.setdefault("rec", None)      # recourse result
    ss.setdefault("chat", [])


def baseline_row() -> dict:
    return dict(st.session_state.S)


def lab_row() -> dict:
    return dict(st.session_state.L)


def reset_style(style: str) -> None:
    st.session_state.S = style_defaults(style)
    st.session_state.L = dict(st.session_state.S)
    for k in [k for k in st.session_state if k.startswith(("b_", "l_"))]:
        del st.session_state[k]
    st.session_state.rec = None


def apply_to_lab(params: dict, source: str) -> None:
    L = dict(st.session_state.S)
    L.update({k: v for k, v in params.items() if k in L})
    st.session_state.L = L
    st.session_state.lab_source = source
    for k in [k for k in st.session_state if k.startswith("l_")]:
        del st.session_state[k]
    st.session_state.nav = "What-If Lab"


def key_of(row: dict) -> tuple:
    return tuple(sorted((k, str(v)) for k, v in row.items()))


@st.cache_data(show_spinner=False, ttl=900, max_entries=512)
def _score(key: tuple, row: dict) -> dict:
    return be.predict_stage1(row)


def score(row: dict) -> dict:
    return _score(key_of(row), row)


@st.cache_data(show_spinner=False, ttl=900, max_entries=64)
def _sweep(key: tuple, row: dict, param: str, vals: tuple) -> dict:
    return be.sweep(row, param, list(vals))


def sweep(row: dict, param: str, vals) -> dict:
    return _sweep(key_of(row), row, param, tuple(float(v) for v in vals))


def widget_slider(store: str, prefix: str, name: str, label: str, lo: float, hi: float, step: float, help: str | None = None, fmt: str | None = None):
    ss = st.session_state
    k = f"{prefix}_{name}"
    if k not in ss:
        ss[k] = type(step)(ss[store][name]) if isinstance(step, int) else float(ss[store][name])
    v = st.slider(label, lo, hi, step=step, key=k, help=help, **({'format': fmt} if fmt else {}))
    ss[store][name] = v
    return v


def widget_select(store: str, prefix: str, name: str, label: str, options: list):
    ss = st.session_state
    k = f"{prefix}_{name}"
    if k not in ss:
        ss[k] = ss[store][name]
    v = st.selectbox(label, options, key=k)
    ss[store][name] = v
    return v
