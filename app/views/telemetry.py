from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import backend as be
import ui
from ui import P, esc, pct, style_fig
from views.common import backend_error, strip

CH_LABEL = ["Bobbin tension (raw)", "Upper tension (raw)", "Motor current (mA)", "Needle-bar vibration (rms)"]


@st.cache_data(show_spinner=False)
def _samples():
    return be.telemetry_samples()


@st.cache_data(show_spinner=False)
def _vsamples():
    return be.vision_samples()


def render() -> None:
    strip("Telemetry and Vision", "Mid-seam machine signals and the finished-seam image")
    ss = st.session_state
    st.markdown('<div class="prov"><b>SAMPLE DATA.</b> Built-in seams and images are generated (is_synthetic=True): anomalies are injected '
                'at 10 to 30 sigma and images are templated, so detection here is easy by construction. Uploads are scored with the same checkpoints.</div>', unsafe_allow_html=True)
    if ss.mode < 2:
        st.markdown('<div class="locked"><b>Locked in Mode 1.</b> Mode 1 scores the setup only. Choose Mode 2 in the left rail to add a telemetry trace, '
                    'Mode 3 to add a seam image.</div>', unsafe_allow_html=True)
        return
    _telemetry()
    st.markdown("<hr>", unsafe_allow_html=True)
    if ss.mode < 3:
        st.markdown('<div class="locked"><b>Image analysis locked below Mode 3.</b></div>', unsafe_allow_html=True)
    else:
        _vision()


def _telemetry() -> None:
    ss = st.session_state
    ui.panel_head("pred", "Seam telemetry", "causal TCN, 4 channels, scored on growing prefixes")
    src = st.segmented_control("Source", ["Sample seam", "Upload CSV"], default="Sample seam", key="tel_src")
    seq, truth, label = None, None, ""
    if src == "Upload CSV":
        up = st.file_uploader("CSV with one row per stitch", type=["csv"], key="tel_up")
        st.caption("Columns " + ", ".join(be.CHANNELS) + " (or any 4 numeric columns in that order), at least 12 rows.")
        if up is not None:
            try:
                df = pd.read_csv(io.BytesIO(up.getvalue()))
                cols = be.CHANNELS if all(c in df for c in be.CHANNELS) else list(df.select_dtypes("number").columns[:4])
                seq, label = df[cols].to_numpy(np.float32), f"upload {up.name}"
            except Exception as e:
                ui.error_state("Could not read the CSV", str(e)[:200])
    else:
        sm = _samples()
        if backend_error(sm, "Sample telemetry unavailable"):
            return
        items = sm["items"]
        pick = st.selectbox("Seam", items, format_func=lambda t: f"{t[0]}  {t[2]}  ({'anomalous' if t[1] else 'normal'} per generator)", key="tel_pick")
        seq, truth, label = be.telemetry_seam(pick[0]), be.telemetry_stitch_labels(pick[0]), pick[0]
    if seq is None:
        ui.empty_state("No seam selected", "Pick a sample seam or upload a CSV.")
        return
    res = be.score_telemetry(seq)
    if backend_error(res, "Telemetry scoring failed"):
        return
    ss.tel = {**res, "label": label}
    thr = 0.5
    cross = next((L for L, p in res["prefix"] if p >= thr), None)
    a, b, c = st.columns(3)
    a.markdown(ui.stat("Seam anomaly score", pct(res["p_seam"]), "%", label, "bad" if res["p_seam"] >= thr else "ok"), unsafe_allow_html=True)
    b.markdown(ui.stat("First alert", f"stitch {cross}" if cross else "none", "", f"prefix score >= {int(thr * 100)}%", "bad" if cross else "ok"), unsafe_allow_html=True)
    c.markdown(ui.stat("Stitches", f"{len(seq)}", "", "scored in 2-stitch steps from 12"), unsafe_allow_html=True)

    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=.03, row_heights=[1, 1, 1, 1, 1.25])
    x = np.arange(len(seq))
    for i in range(4):
        fig.add_scatter(x=x, y=seq[:, i], mode="lines", line=dict(color=P["text"], width=1.3), name=CH_LABEL[i], showlegend=False,
                        hovertemplate="stitch %{x}: %{y:.2f}<extra>" + CH_LABEL[i] + "</extra>", row=i + 1, col=1)
        fig.update_yaxes(title=dict(text=CH_LABEL[i].split(" (")[0], font=dict(size=9)), row=i + 1, col=1)
    px_, py_ = zip(*res["prefix"])
    fig.add_scatter(x=px_, y=py_, mode="lines", line=dict(color=P["accent"], width=2.2), name="prefix score", showlegend=False,
                    hovertemplate="after %{x} stitches: %{y:.2f}<extra>anomaly score</extra>", row=5, col=1)
    fig.add_hline(y=thr, line=dict(color=P["base"], dash="dot", width=1), row=5, col=1)
    fig.update_yaxes(range=[0, 1.02], title=dict(text="score", font=dict(size=9)), row=5, col=1)
    fig.update_xaxes(title="stitch index", row=5, col=1)
    if truth is not None and truth.any():
        idx = np.flatnonzero(truth)
        for r in range(1, 6):
            fig.add_vrect(x0=idx.min() - .5, x1=idx.max() + .5, fillcolor="rgba(229,83,75,.12)", line_width=0, row=r, col=1)
        fig.add_annotation(x=idx.min(), y=1.0, yref="y5 domain", text="generator-labelled anomaly (synthetic)", showarrow=False, xanchor="left",
                           font=dict(size=10, color=P["bad"]))
    st.plotly_chart(style_fig(fig, 560, legend=False), width="stretch", config=ui.PCFG)
    st.caption("Score is a seam-level probability from a causal model; it is re-evaluated on each prefix, so the curve shows how early the alert could have fired. "
               "Real-ASM benchmark numbers live in Model Ledger.")


def _vision() -> None:
    ss = st.session_state
    ss.vis = None
    crop = None
    ui.panel_head("pred", "Seam image", "defect classifier, Grad-CAM, YOLO11-s boxes, Dinomaly anomaly map")
    src = st.segmented_control("Image source", ["Sample image", "Upload image"], default="Sample image", key="vis_src")
    path = None
    label = ""
    if src == "Upload image":
        up = st.file_uploader("PNG or JPG", type=["png", "jpg", "jpeg"], key="vis_up")
        if up is not None:
            path = up.getvalue()
            label = up.name
            if st.checkbox("Inspect a seam close-up", key="vis_crop"):
                st.caption("Trim borders or background by selecting a region of the original. Results apply only to this region.")
                left, right = st.slider("Horizontal extent (%)", 0, 100, (10, 90))
                top, bottom = st.slider("Vertical extent (%)", 0, 100, (10, 90))
                crop = (left, top, right, bottom)
    else:
        sm = _vsamples()
        if backend_error(sm, "Sample images unavailable"):
            return
        pick = st.selectbox("Image", sm["items"], format_func=lambda t: f"{t[0]}  generator class: {t[1].replace('_', ' ')}", key="vis_pick")
        path, label = pick[2], pick[0]
    if not path:
        ui.empty_state("No image selected", "Pick a sample or upload one. Models expect a close-up of a seam on fabric.")
        return
    with st.spinner("Scoring image"):
        r = _analyse(path, crop)
    if backend_error(r, "Image analysis failed"):
        return
    ss.vis = {**r, "label": label, "crop": crop}
    review = r["review"]
    st.warning(f"Manual review required · {review['status']}. " + " ".join(review["reasons"]))
    st.caption("This five-class demo was trained on synthetic seams. Holes, tears and open seams have no separate labels. "
               "A normal score or an empty detection list cannot clear a garment.")
    left, right = st.columns([6, 5], gap="large")
    layers = ["Detections", "Grad-CAM", "Dinomaly map"]
    with left:
        on = st.segmented_control("Overlay", layers, selection_mode="multi", default=["Detections"], key="vis_layers") or []
        img = r["image"]
        fig = go.Figure(go.Image(z=img, hoverinfo="skip"))
        for key, name, scale, show in (("cam", "Grad-CAM", "Inferno", "Grad-CAM" in on), ("uad_map", "Dinomaly map", "Viridis", "Dinomaly map" in on)):
            if show and key in r:
                m = np.asarray(r[key], float)
                m = (m - m.min()) / max(m.max() - m.min(), 1e-6)
                import cv2
                m = cv2.resize(m, (img.shape[1], img.shape[0]))
                fig.add_heatmap(z=m, opacity=.5, colorscale=scale, showscale=False, hovertemplate=name + " %{z:.2f}<extra></extra>")
        boxes = r.get("boxes", [])
        if "Detections" in on:
            for index, b in enumerate(boxes, 1):
                x0, y0, x1, y1 = b["xyxy"]
                fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color=P["accent"], width=2))
                fig.add_annotation(x=x0, y=y0, text=f"#{index} {b['cls']} {b['conf']:.2f}", showarrow=False, xanchor="left", yanchor="bottom",
                                   font=dict(size=10, color="#1A0E05", family=ui.MONO), bgcolor=P["accent"])
        fig.update_yaxes(autorange="reversed", visible=False, scaleanchor="x")
        fig.update_xaxes(visible=False)
        st.plotly_chart(style_fig(fig, 380, legend=False), width="stretch", config=ui.PCFG)
        if boxes:
            st.dataframe([{"Region": i, "Candidate": b["cls"], "Detector score": round(b["conf"], 3),
                           "Box in displayed pixels (left, top, right, bottom)": ", ".join(str(round(x)) for x in b["xyxy"])}
                          for i,b in enumerate(boxes,1)], hide_index=True, width="stretch")
        if "Grad-CAM" in on or "Dinomaly map" in on:
            st.caption("Colours are scaled separately for each map. Grad-CAM explains the highest class score. Neither map outlines confirmed damage.")
        notes = [f"{k}: {r[k]}" for k in ("cam_error", "yolo_error", "uad_error") if k in r]
        if notes:
            st.caption("Unavailable layers: " + " | ".join(notes))
        elif "Detections" in on and not r.get("boxes"):
            st.caption("No box above confidence 0.15.")
    with right:
        cp = r["class_probs"]
        fig = go.Figure(go.Bar(y=[k.replace("_", " ") for k in cp][::-1], x=[100 * v for v in cp.values()][::-1], orientation="h",
                               marker_color=[P["accent"] if v == max(cp.values()) else P["base"] for v in cp.values()][::-1],
                               text=[f"{100 * v:.1f}" for v in cp.values()][::-1], textposition="outside", cliponaxis=False,
                               textfont=dict(family=ui.MONO, size=11, color=P["text"])))
        fig.update_xaxes(range=[0, 115], title="Uncalibrated class score (%)")
        st.plotly_chart(style_fig(fig, 250, legend=False), width="stretch", config=ui.PCFG)
        if "uad_score" in r:
            st.markdown(ui.stat("Dinomaly image score", f"{r['uad_score']:.3f}", "", "cosine distance, top 2% patches; no calibrated threshold"), unsafe_allow_html=True)
        st.caption(f"Top-two gap {review['margin']:.1%}. A top score below 60% or a gap below 15 points triggers an uncertainty warning. These are provisional display rules.")
    with st.expander("Inspector feedback and report"):
        import hashlib
        key = hashlib.sha256(img.tobytes()).hexdigest()
        findings = st.multiselect("What do you see in the selected image?", [
            "No visible defect", "Hole", "Fabric tear", "Open seam", "Seam separation",
            "Skipped stitch", "Broken stitch", "Loose thread", "Pinched fabric",
            "Stain or damage", "Other", "Cannot tell"], key="findings_"+key)
        notes = st.text_area("Inspection notes", max_chars=1500, key="notes_"+key)
        st.caption("The report includes model scores, region coordinates and your observations. The photo and filename stay out of the report. Feedback does not trigger retraining.")
        try:
            report = be.inspection_report(r, src, crop, findings, notes)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            st.download_button("Download inspection report", report, file_name=f"inspection-{key[:12]}.json",
                               mime="application/json", key="report_"+key)


@st.cache_data(show_spinner=False, max_entries=16)
def _analyse(path: str | bytes, crop=None) -> dict:
    return be.analyse_image(path, crop)
