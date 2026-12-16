from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import backend as be
import state as S
import ui
from ui import DEFECT_LABEL, P, esc, pct, style_fig
from views.common import backend_error, hitl, strip

DCOL = {"skipped_stitch": "#FF6A1A", "open_seam": "#7FA7C9", "fabric_damage": "#D9C7A0", "uneven_stitching": "#5FB3A6"}


def _reset() -> None:
    st.session_state.L = dict(st.session_state.S)
    st.session_state.lab_source = None
    for k in [k for k in st.session_state if k.startswith("l_")]:
        del st.session_state[k]


@st.fragment
def render() -> None:
    strip("What-If Lab", "Move a lever, see all four defect heads re-score against the Console baseline")
    ss = st.session_state
    base_row, lab_row = S.baseline_row(), ss.L
    src = ss.get("lab_source")
    if src:
        st.markdown(f'<div class="hitl">Scenario loaded from <b>{esc(src)}</b>. This is a simulation input only; '
                    'it has not been sent anywhere.</div>', unsafe_allow_html=True)

    left, right = st.columns([4, 7], gap="large")
    with left:
        ui.panel_head("sim", "Levers", "orange marker = scenario, grey tick = baseline")
        bounds = be.oem_bounds(lab_row)
        for k, lab, unit, glo, ghi, step in S.LEVERS:
            lo, hi = bounds.get(k, (glo, ghi))
            v = S.widget_slider("L", "l", k, f"{lab} ({unit})", glo, ghi, step, fmt="%.0f" if step >= 1 else "%.1f")
            st.markdown(ui.rail("OEM window", glo, ghi, lo, hi, base_row[k], v, unit), unsafe_allow_html=True)
        a, b = st.columns(2)
        with a:
            S.widget_select("L", "l", "needle_size_nm", "Needle (Nm)", S.NEEDLES)
        with b:
            S.widget_select("L", "l", "needle_point_type", "Needle point", S.POINTS)
        st.button("Reset to baseline", on_click=_reset)

    with right:
        base = S.score(base_row)
        sc = S.score(dict(ss.L))
        if backend_error(base, "Baseline scoring failed") or backend_error(sc, "Scenario scoring failed"):
            return
        ui.panel_head("sim", "Scenario vs baseline", "calibrated risk, whiskers = uncertainty interval")
        names = [DEFECT_LABEL[d] for d in be.DEFECTS][::-1]
        fig = go.Figure()
        for lbl, r, colr in (("Baseline", base, P["base"]), ("Scenario", sc, P["accent"])):
            fig.add_bar(y=names, x=[100 * p for p in r["probs"]][::-1], orientation="h", name=lbl, marker_color=colr,
                        error_x=dict(type="data", symmetric=False, array=[100 * (h - p) for h, p in zip(r["hi"], r["probs"])][::-1], arrayminus=[100 * (p - l) for l, p in zip(r["lo"], r["probs"])][::-1], color=P["text"], thickness=1.2, width=4),
                        text=[f"{100 * p:.1f}" for p in r["probs"]][::-1], textposition="outside",
                        textfont=dict(family=ui.MONO, size=11, color=P["text"]), cliponaxis=False,
                        hovertemplate="%{y}: %{x:.2f} %<extra>" + lbl + "</extra>")
        fig.update_layout(barmode="group", bargap=.35, bargroupgap=.08)
        fig.update_xaxes(title="risk (%)", range=[0, max(30, 100 * max(max(base["probs"]), max(sc["probs"])) + 12)])
        st.plotly_chart(style_fig(fig, 270), width="stretch", config=ui.PCFG)

        cols = st.columns(4)
        for i, d in enumerate(be.DEFECTS):
            dp = 100 * (sc["probs"][i] - base["probs"][i])
            cls = "fl" if abs(dp) < 0.05 else ("up" if dp > 0 else "dn")
            arrow = "" if cls == "fl" else ("+" if dp > 0 else "")
            cols[i].markdown(
                f'<div class="stat"><div class="lb">{DEFECT_LABEL[d]}</div><div class="vl">{pct(sc["probs"][i])}<span class="un">%</span></div>'
                f'<div class="sb"><span class="dl {cls}" key="{dp:.2f}">{arrow}{dp:.2f} pt vs baseline</span></div></div>', unsafe_allow_html=True)
        ds = sc["strength"]["point"] - base["strength"]["point"]
        a, b, c = st.columns(3)
        a.markdown(ui.stat("Seam strength", f"{sc['strength']['point']:.0f}", "N", f"{ds:+.1f} N vs baseline"), unsafe_allow_html=True)
        o, m = sc["ood"], sc["oem"]
        ostate = ("FAULT", "bad") if o["process_fault"] else (("UNFAMILIAR", "warn") if o["unfamiliar_style"] else ("IN RANGE", "ok"))
        b.markdown(ui.stat("Process state", ostate[0], "", f"p = {o['p_ood']:.3f}", ostate[1]), unsafe_allow_html=True)
        c.markdown(ui.stat("OEM limits", "WITHIN" if m["valid"] else f"{len(m['violations'])} OUT", "", m["profile"], "ok" if m["valid"] else "bad"), unsafe_allow_html=True)
        for v in m["violations"]:
            st.markdown(f'<div class="mono" style="color:#E5534B;font-size:.76rem">{esc(v)}</div>', unsafe_allow_html=True)
        if not m["valid"]:
            st.caption("This scenario leaves the OEM window. Model risk outside the window is extrapolation.")

        ui.panel_head("sim", "Sensitivity sweep", "one lever across its range, other levers as set above")
        lv = {l[0]: l for l in S.LEVERS}
        pick = st.selectbox("Lever", S.LEVER_KEYS, format_func=lambda k: lv[k][1], key="sweep_lever")
        _, lab, unit, glo, ghi, step = lv[pick]
        vals = np.linspace(glo, ghi, 41)
        sw = S.sweep(dict(ss.L), pick, vals)
        if backend_error(sw, "Sweep failed"):
            return
        lo, hi = bounds.get(pick, (glo, ghi))
        fig = go.Figure()
        fig.add_vrect(x0=lo, x1=hi, fillcolor="rgba(134,179,107,.12)", line_width=0,
                      annotation_text="OEM window", annotation_position="top left", annotation_font=dict(size=10, color="#7C9E66"))
        for i, d in enumerate(be.DEFECTS):
            y = 100 * sw["probs"][:, i]
            fig.add_scatter(x=vals, y=100 * sw["hi"][:, i], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
            fig.add_scatter(x=vals, y=100 * sw["lo"][:, i], mode="lines", line=dict(width=0), fill="tonexty",
                            fillcolor=_alpha(DCOL[d]), hoverinfo="skip", showlegend=False)
            fig.add_scatter(x=vals, y=y, mode="lines", name=DEFECT_LABEL[d], line=dict(color=DCOL[d], width=2),
                            hovertemplate="%{x:g} " + unit + ": %{y:.2f} %<extra>" + DEFECT_LABEL[d] + "</extra>")
        fig.add_vline(x=base_row[pick], line=dict(color=P["base"], width=1, dash="dot"))
        fig.add_vline(x=ss.L[pick], line=dict(color=P["accent"], width=1.5))
        fig.update_xaxes(title=f"{lab} ({unit})")
        fig.update_yaxes(title="risk (%)", rangemode="tozero")
        st.plotly_chart(style_fig(fig, 300), width="stretch", config=ui.PCFG)
        hitl()


def _alpha(hexc: str, a: float = .16) -> str:
    h = hexc.lstrip("#")
    r, g, b = int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16)
    return f"rgba({r},{g},{b},{a})"
