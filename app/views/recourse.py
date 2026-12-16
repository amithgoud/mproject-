from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backend as be
import state as S
import ui
from ui import P, esc, style_fig
from views.common import backend_error, hitl, strip

LABELS = {k: l for k, l, *_ in S.LEVERS}
LABELS.update(needle_size_nm="Needle size", needle_point_type="Needle point")


def _pareto_mask(Y: np.ndarray) -> np.ndarray:
    """Y columns are all 'higher is better' (as returned by the BO). Non-dominated mask."""
    n = len(Y)
    m = np.ones(n, bool)
    for i in range(n):
        dom = np.all(Y >= Y[i], axis=1) & np.any(Y > Y[i], axis=1)
        if dom.any():
            m[i] = False
    return m


def _run(row: dict, pareto_trials: int | None) -> None:
    ss = st.session_state
    with st.status("Searching (simulation)", expanded=False) as stt:
        r = be.recourse(row)
        r["row_key"] = S.key_of(row)
        ss.rec = r
        if pareto_trials:
            stt.update(label="Running Pareto search (20 to 60 s)")
            p = be.pareto(row, pareto_trials)
            p["row_key"] = S.key_of(row)
            ss.pareto = p
        stt.update(label="Search finished" if r.get("ok") else "Search failed", state="complete" if r.get("ok") else "error")


def _changes_df(ch: dict, row: dict) -> pd.DataFrame:
    rows = []
    for k, v in ch.items():
        frm, to = (v.get("before"), v.get("after")) if isinstance(v, dict) else (row.get(k), v)
        rows.append({"Lever": LABELS.get(k, k), "From": frm, "To": to})
    return pd.DataFrame(rows)


def _lever_vals(pr: dict) -> dict:
    return {k: pr[k] for k in [*S.LEVER_KEYS, "needle_size_nm", "needle_point_type"] if k in pr}


def render() -> None:
    strip("Recourse Studio", "Simulated setting changes that lower modelled risk inside OEM limits")
    ss = st.session_state
    ss.setdefault("pareto", None)
    row = S.baseline_row()
    st.markdown('<div class="hitl"><b>Simulation only.</b> Suggestions come from the risk model, not from sewing trials. '
                'Load one into the What-If Lab to inspect it; applying to a machine is a manual decision outside this tool.</div>', unsafe_allow_html=True)
    a, b, c = st.columns([2, 2, 2])
    trials = a.select_slider("Pareto iterations", [4, 8, 12, 16], value=8, help="Each iteration proposes 2 candidate setups.")
    if b.button("Find counterfactuals", type="primary"):
        _run(row, None)
    if c.button("Counterfactuals + Pareto front"):
        _run(row, trials)
    rec, par = ss.rec, ss.pareto
    if rec is None and par is None:
        ui.empty_state("No search run for this setup", "Counterfactuals: smallest OEM-legal lever changes that lower modelled peak risk (a few seconds). "
                       "Pareto front: multi-objective search over risk, cost and throughput (20 to 60 s).")
        return
    left, right = st.columns([5, 7], gap="large")
    with left:
        if rec is not None:
            if backend_error(rec, "Counterfactual search failed"):
                pass
            else:
                if rec.get("row_key") != S.key_of(row):
                    st.warning("Baseline changed since this search ran. Re-run to refresh.")
                ui.panel_head("rec", "Counterfactual candidates", rec.get("method", ""))
                cands = rec["candidates"]
                for n in rec.get("notes", []):
                    st.caption(n)
                if not cands:
                    ui.empty_state("No candidate found", "No OEM-legal change within the lever budget lowered the modelled risk. Try a different baseline.")
                for i, cd in enumerate(cands):
                    rb, ra = cd["risk_before"], cd["risk_after"]
                    x, y = st.columns(2)
                    x.markdown(ui.stat(f"Candidate {i + 1}: peak risk before", f"{100 * rb:.1f}", "%"), unsafe_allow_html=True)
                    up = cd.get("risk_after_upper")
                    y.markdown(ui.stat("after", f"{100 * ra:.1f}", "%", f"{100 * (ra - rb):+.1f} pt" + (f", upper {100 * up:.1f}" if up else ""), "ok" if ra < rb - 1e-4 else ""), unsafe_allow_html=True)
                    st.markdown(ui.pill("OEM valid" if cd["oem_valid"] else "OEM violation", "ok" if cd["oem_valid"] else "bad")
                                + ui.pill(f"{cd['sparsity']} levers") + (ui.pill("needle change", "warn") if cd.get("needle_replacement") else "")
                                + (ui.pill("plausible", "ok") if cd.get("plausible") else ""), unsafe_allow_html=True)
                    if cd["changes"]:
                        st.dataframe(_changes_df(cd["changes"], row), hide_index=True, width="stretch")
                    st.button("Load into What-If Lab", key=f"apply_cf{i}", on_click=S.apply_to_lab,
                              args=(_lever_vals(cd["proposed_row"]), f"Recourse Studio candidate {i + 1}"))
        if par is not None and par.get("ok"):
            ui.panel_head("rec", "Pareto pick", "lowest risk found by BO")
            p = par["best_params"]
            st.dataframe(pd.DataFrame([{"Lever": LABELS.get(k, k), "Baseline": row.get(k), "Proposed": v} for k, v in p.items()]), hide_index=True, width="stretch")
            st.markdown(ui.pill(f"OEM violation rate {100 * par['oem_violation_rate']:.0f}%", "ok" if par["oem_violation_rate"] == 0 else "bad"), unsafe_allow_html=True)
            st.button("Load Pareto pick into What-If Lab", key="apply_bo", on_click=S.apply_to_lab, args=(dict(p), "Recourse Studio Pareto pick"))

    with right:
        if par is None:
            ui.empty_state("Pareto front not run", "Use the second button to search risk, cost and throughput together.")
            return
        if backend_error(par, "Pareto search failed"):
            return
        ui.panel_head("rec", "Pareto front", "every evaluated setup; ringed = non-dominated")
        Y = np.array(par["all_Y"])  # [-risk, -adj_cost, throughput], higher is better
        risk, cost, thr = -Y[:, 0], -Y[:, 1], Y[:, 2]
        nd = _pareto_mask(Y)
        best = int(np.argmin(risk))
        fig = go.Figure()
        fig.add_scatter(x=100 * risk, y=thr, mode="markers", name="evaluated",
                        marker=dict(size=9, color=cost, colorscale=[[0, "#3A2A1C"], [1, "#FF6A1A"]], line=dict(color=P["s1"], width=1.5),
                                    colorbar=dict(title=dict(text="adj. cost", font=dict(size=10)), thickness=8, len=.7, tickfont=dict(family=ui.MONO, size=10))),
                        customdata=np.c_[cost, np.arange(len(Y))],
                        hovertemplate="risk %{x:.1f} %<br>throughput %{y:.3f}<br>cost %{customdata[0]:.3f}<br>#%{customdata[1]:.0f}<extra></extra>")
        fig.add_scatter(x=100 * risk[nd], y=thr[nd], mode="markers", name="non-dominated", marker=dict(size=15, color="rgba(0,0,0,0)", line=dict(color=P["text"], width=1.5)), hoverinfo="skip")
        fig.add_scatter(x=[100 * risk[best]], y=[thr[best]], mode="markers+text", name="lowest risk", text=["pick"], textposition="top center",
                        marker=dict(size=12, color=P["accent"], symbol="diamond", line=dict(color=P["text"], width=1.5)), textfont=dict(color=P["text"], size=11), hoverinfo="skip")
        fig.update_xaxes(title="modelled peak risk, raw score (%)")
        fig.update_yaxes(title="normalised throughput")
        st.plotly_chart(style_fig(fig, 340), width="stretch", config=ui.PCFG)
        ui.panel_head("rec", "Search progress", "hypervolume, higher is better")
        hv = go.Figure()
        hv.add_scatter(y=par["bo_hypervolume_curve"], name="Bayesian optimisation", line=dict(color=P["accent"], width=2), mode="lines+markers")
        hv.add_scatter(y=par["random_hypervolume_curve"], name="Random search", line=dict(color=P["base"], width=2, dash="dot"), mode="lines+markers")
        hv.update_xaxes(title="iteration")
        hv.update_yaxes(title="hypervolume")
        st.plotly_chart(style_fig(hv, 230), width="stretch", config=ui.PCFG)
        st.caption("Pareto scores come from the raw (uncalibrated) surrogate, so risks read higher than on the Console. One baseline, one seed, few iterations: "
                   "the gap to random search is not statistically established.")
    hitl()
