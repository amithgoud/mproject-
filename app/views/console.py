from __future__ import annotations

import streamlit as st

import backend as be
import state as S
import ui
from ui import esc, pct
from views.common import backend_error, hitl, risk_rows, strip


@st.fragment
def render() -> None:
    strip("Line Console", "Machine setup and live risk before the seam is sewn")
    ui.provenance_banner()
    ss = st.session_state
    left, right = st.columns([5, 7], gap="large")

    with left:
        ui.panel_head("ctx", "Setup", "edits re-score immediately")
        style = st.selectbox("Style (sets fabric, seam and thread context)", list(S.styles()), key="b_style_sel",
                             index=list(S.styles()).index(ss.S["style_id"]))
        if style != ss.S["style_id"]:
            S.reset_style(style)
            st.rerun()
        c = ss.S
        st.markdown(
            "".join(ui.pill(f"{k} {v}") for k, v in [("weave", c["fabric_weave"]), ("garment", c["garment_type"]),
                                                      ("seam", c["seam_type"]), ("stitch", c["stitch_type"])]),
            unsafe_allow_html=True)
        st.markdown('<div class="grp">Fabric and thread</div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            S.widget_slider("S", "b", "fabric_gsm", "Fabric weight (g/m2)", 60.0, 450.0, 5.0)
            S.widget_slider("S", "b", "thread_tex", "Thread (tex)", 15.0, 95.0, 1.0)
        with b:
            S.widget_slider("S", "b", "fabric_stretch_pct", "Fabric stretch (%)", 1.0, 30.0, 0.5)
            S.widget_slider("S", "b", "ply_count", "Plies", 1, 4, 1)
        st.markdown('<div class="grp">Machine</div>', unsafe_allow_html=True)
        bounds = be.oem_bounds(S.baseline_row())
        for k, lab, unit, glo, ghi, step in S.LEVERS:
            lo, hi = bounds.get(k, (glo, ghi))
            v = S.widget_slider("S", "b", k, f"{lab} ({unit})", glo, ghi, step, fmt="%.0f" if step >= 1 else "%.1f")
            st.markdown(ui.rail("OEM window", glo, ghi, lo, hi, v, v, unit), unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            S.widget_select("S", "b", "needle_size_nm", "Needle (Nm)", S.NEEDLES)
        with b:
            S.widget_select("S", "b", "needle_point_type", "Needle point", S.POINTS)
        st.markdown('<div class="grp">Floor conditions</div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            S.widget_slider("S", "b", "ambient_temp_c", "Ambient (C)", 10.0, 40.0, 0.5)
        with b:
            S.widget_slider("S", "b", "ambient_rh_pct", "Humidity (% RH)", 20.0, 90.0, 1.0)

    with right:
        row = S.baseline_row()
        res = S.score(row)
        ui.panel_head("pred", "Defect risk", "calibrated probability, TabM k=32 + conformal sets")
        if backend_error(res, "Risk model unavailable"):
            return
        st.markdown(risk_rows(res), unsafe_allow_html=True)
        s = res["strength"]
        n_ab = sum(res["abstain"])
        a, b, c = st.columns(3)
        a.markdown(ui.stat("Seam strength", f"{s['point']:.0f}", "N", f"90% CQR {s['lo']:.0f} to {s['hi']:.0f}"), unsafe_allow_html=True)
        top = max(range(4), key=lambda i: res["probs"][i])
        b.markdown(ui.stat("Highest head", pct(res["probs"][top]), "%", be.DEFECTS[top]), unsafe_allow_html=True)
        c.markdown(ui.stat("Review flags", f"{n_ab}/4", "", "set is not a single label"), unsafe_allow_html=True)
        st.caption("Conformal sets are class-conditional at 90% recall of defects, so most rows stay undecided. "
                   "Read the ranked risk and spread, not the flag count alone.")

        ui.panel_head("ood", "Process state and OEM limits", "is this setup familiar and allowed?")
        o, m = res["ood"], res["oem"]
        a, b = st.columns(2)
        if o["process_fault"]:
            a.markdown(ui.stat("Process state", "FAULT", "", f"conformal p = {o['p_ood']:.3f} below 0.05", "bad"), unsafe_allow_html=True)
        elif o["unfamiliar_style"]:
            a.markdown(ui.stat("Process state", "UNFAMILIAR", "", f"context p = {o['p_context']:.4f}; treat risk as indicative", "warn"), unsafe_allow_html=True)
        else:
            a.markdown(ui.stat("Process state", "IN RANGE", "", f"conformal p = {o['p_ood']:.3f}", "ok"), unsafe_allow_html=True)
        if m["valid"]:
            b.markdown(ui.stat("OEM limits", "WITHIN", "", f"profile {m['profile']}", "ok"), unsafe_allow_html=True)
        else:
            b.markdown(ui.stat("OEM limits", f"{len(m['violations'])} OUT", "", f"profile {m['profile']}", "bad"), unsafe_allow_html=True)
            for v in m["violations"]:
                st.markdown(f'<div class="mono" style="color:#E5534B;font-size:.76rem">{esc(v)}</div>', unsafe_allow_html=True)

        ui.panel_head("pred", "In-situ evidence", f"Mode {ss.mode}")
        _modality_cards()
        hitl()


def _modality_cards() -> None:
    ss = st.session_state
    a, b = st.columns(2)
    with a:
        if ss.mode < 2:
            st.markdown('<div class="locked"><b>Telemetry</b><br>Locked in Mode 1. Switch to Mode 2 in the left rail.</div>', unsafe_allow_html=True)
        elif not ss.tel or not ss.tel.get("ok"):
            ui.empty_state("Telemetry", "No seam loaded. Open Telemetry and Vision to pick a sample or upload a CSV.")
        else:
            p = ss.tel["p_seam"]
            a.markdown(ui.stat("Telemetry seam anomaly", pct(p), "%", f"{ss.tel['label']} (TCN, stand-alone)", "bad" if p > .5 else "ok"), unsafe_allow_html=True)
    with b:
        if ss.mode < 3:
            st.markdown('<div class="locked"><b>Image</b><br>Locked below Mode 3.</div>', unsafe_allow_html=True)
        elif not ss.vis or not ss.vis.get("ok"):
            ui.empty_state("Image", "No seam image loaded. Open Telemetry and Vision.")
        else:
            cp = ss.vis["class_probs"]
            k = max(cp, key=cp.get)
            area = "Crop" if ss.vis.get("crop") else "Image"
            b.markdown(ui.stat(f"{area} · manual review", ss.vis.get("review", {}).get("status", "Unresolved"), "",
                               f"Top candidate {k.replace('_', ' ')} · {cp[k]:.1%}"), unsafe_allow_html=True)
    if ss.mode >= 2:
        st.caption("Telemetry and image scores sit beside the tabular risk; they are not fused into it. "
                   "The stored fusion benchmark shows no reliable gain over Mode 1 (see Model Ledger).")
