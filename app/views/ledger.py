from __future__ import annotations

import ast
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backend as be
import ui
from ui import P, style_fig
from views.common import backend_error, strip

# Oracle (Bayes) reference on the temporal test split, from the engineer audit; used only when the result
# tables carry no oracle column of their own.
AUDIT_ORACLE = {"macro": 0.208, "macro_ci": (0.178, 0.242), "heads": [0.410, 0.210, 0.047, 0.163]}
AUDIT_PRIOR_BRIER = [0.092, 0.054, 0.024, 0.034]
HEADS = ["Skipped stitch", "Open seam", "Fabric damage", "Uneven stitching"]


@st.cache_data(show_spinner=False, ttl=600)
def _tables():
    r = be.list_results()
    return r


def _find(df: pd.DataFrame, pat: str) -> str | None:
    for c in df.columns:
        if re.search(pat, c, re.I):
            return c
    return None


def _banner(real: bool, text: str) -> None:
    if real:
        st.markdown(f'<div class="prov" style="border-left-color:#86B36B;background:#1C2418;border-color:#3C4F30;color:#C9DDB9"><b>REAL DATA.</b> {text}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="prov"><b>SYNTHETIC DATA.</b> {text}</div>', unsafe_allow_html=True)


def render() -> None:
    strip("Model Ledger", "Benchmarks behind the numbers shown elsewhere, with their ceilings and provenance")
    r = _tables()
    if backend_error(r, "Result tables unavailable"):
        return
    T = r["tables"]
    if not T:
        ui.empty_state("No result tables found", "Expected CSV files under artifacts/presentation.")
        return
    sec = st.segmented_control("Section", ["Tabular", "Vision V3", "Vision V2", "Calibration", "Telemetry", "Fusion", "Recourse", "Manual QA", "Runtime"], default="Tabular", key="led_sec")
    {"Tabular": _tabular, "Vision V3": _vision_v3, "Vision V2": _vision_v2, "Calibration": _calib, "Telemetry": _tel, "Fusion": _fusion, "Recourse": _recourse, "Manual QA": _rag, "Runtime": _runtime}.get(sec, _tabular)(T)
    with st.expander("All result tables"):
        k = st.selectbox("Table", sorted(T), key="led_all")
        st.dataframe(T[k], hide_index=True, width="stretch")


def _vision_v3(_):
    base = be.ROOT / "docs" / "vision_v3"
    _banner(True, "Real seam crops on six development fabrics. These experimental classifiers are separate from the upload demo.")
    if not (base / "summary.csv").exists():
        return ui.empty_state("Vision V3 evaluation pending", "The comparison will appear after verification.")
    df = pd.read_csv(base / "summary.csv").set_index("method")
    names = {"baseline":"Previous combined head", "dino2":"DINOv2", "dino3":"DINOv3 with mask supervision",
             "dino2_tta":"DINOv2 + flip", "dino3_tta":"DINOv3 + flip", "mean_tta":"Mean of both + flip",
             "linear":"Centered logistic regression", "centroid":"Nearest centroid",
             "validation_blend":"Validation-weighted ensemble", "hybrid":"Previous + logistic + mean",
             "new_mean":"Logistic + mean","mean_screen":"Mean + normal threshold",
             "dino2_screen":"DINOv2 + normal threshold","two_stage":"Logistic normal score + DINO defect types",
             "mixed_gate":"Mixed normal score + averaged defect types"}
    choice = st.selectbox("Compare against the previous combined head", list(df.index.drop("baseline")),
                          format_func=lambda k: names.get(k,k), key="vision3_choice")
    for col,(key,label) in zip(st.columns(4),[("accuracy","Exact accuracy"),("macro_f1","Macro F1"),
                                             ("recall","Defect recall"),("fpr","False alarms")]):
        score = df.at[choice,key]
        col.metric(label, f"{score:.2%}", f"{100*(score-df.at['baseline',key]):+.2f} pp",
                   delta_color="inverse" if key=="fpr" else "normal")
    st.caption("Deltas are percentage points. Accuracy measures the exact class. Recall counts any non-normal prediction on a defective image.")
    fabric = pd.read_csv(base / "by_fabric.csv")
    fig = go.Figure()
    for method in ("baseline",choice):
        rows = fabric[fabric.method==method].sort_values("fabric")
        fig.add_bar(name=names.get(method,method), x=rows.fabric, y=rows.accuracy,
                    hovertemplate="Fabric %{x} · %{y:.2%}")
    fig.update_yaxes(range=[0,1], tickformat=".0%")
    st.plotly_chart(style_fig(fig,340), width="stretch", config=ui.PCFG)
    st.dataframe(df.rename(index=names).style.format("{:.2%}"), width="stretch")
    st.caption("4,089 fixed queries. Reference-based methods use 25 normal images per fabric across 30 draws. Direct predictors use no references. Draws reuse the queries.")
    st.download_button("Download Vision V3 results", (base/"summary.csv").read_bytes(),
                       file_name="vision_v3.csv", mime="text/csv")


def _vision_v2(_):
    base = be.ROOT / "docs" / "vision_v2"
    _banner(True, "StitchingNet-Seg development folds. Experimental models are separate from the five-class upload demo.")
    options = {"Classification": "repeat", "Detection": "detector", "Anomaly": "anomaly"}
    task = st.radio("Experiment", list(options), horizontal=True)
    path = base / (options[task] + "_summary.csv")
    if not path.exists():
        return ui.empty_state("Missing results", path.name)
    st.caption({
        "Classification": "Eight classes · six fabrics · 30 draws of 25 verified normal references. Concat joins DINO features. Mean averages class scores.",
        "Detection": "1,152 real seam crops · any non-normal box counts as a flag, independent of location. Demo uses synthetic training. Real uses fold-specific training. Old denotes swapped channels.",
        "Anomaly": "Dinomaly thresholds fitted on normal validation seams. Alpha is the target false-alarm rate."
    }[task])
    frame = pd.read_csv(path).rename(columns={"method":"Model / setting","accuracy":"Accuracy","macro_f1":"Macro F1",
                                              "recall":"Defect recall","fpr":"False alarms"})
    fig = go.Figure()
    for col in frame.columns[1:]:
        fig.add_bar(name=col, x=frame.iloc[:,0], y=frame[col], hovertemplate="%{x} · %{y:.2%}")
    fig.update_yaxes(range=[0,1], tickformat=".0%")
    st.plotly_chart(style_fig(fig, 410), width="stretch", config=ui.PCFG)
    st.dataframe(frame.style.format({c:"{:.2%}" for c in frame.columns[1:]}), hide_index=True, width="stretch")
    st.caption("False alarms are the fraction of normal images incorrectly flagged. Lower is better.")
    st.download_button("Download scores", path.read_bytes(), file_name=path.name, mime="text/csv")


def _tabular(T):
    df = T.get("tabular_benchmark_results")
    if df is None:
        return ui.empty_state("tabular_benchmark_results missing", "")
    _banner(False, "Labels come from a generator whose logits are hinge terms plus noise. Scores are bounded by the Bayes ceiling drawn below; "
                   "differences between models are inside the noise of a 60 to 250 positive test set.")
    split = st.segmented_control("Split", list(df.split.unique()), default=df.split.unique()[0], key="led_split")
    d = df[df.split == split].sort_values("macro_pr_auc")
    oc = _find(df, r"oracle|ceiling")
    lo, hi = _find(df, r"pr_auc.*(_lo|low)"), _find(df, r"pr_auc.*(_hi|high|up)")
    ceiling = float(d[oc].iloc[0]) if oc else (AUDIT_ORACLE["macro"] if split == "temporal" else None)
    ci = (d[lo].iloc[0], d[hi].iloc[0]) if lo and hi else None
    fig = go.Figure()
    fig.add_bar(y=d.model, x=d.macro_pr_auc, orientation="h", marker_color=P["accent"], name="macro PR-AUC",
                error_x=dict(type="data", symmetric=False, array=(d[hi] - d.macro_pr_auc) if lo and hi else None,
                             arrayminus=(d.macro_pr_auc - d[lo]) if lo and hi else None, color=P["text"]) if lo and hi else None,
                text=[f"{v:.3f}" for v in d.macro_pr_auc], textposition="outside", textfont=dict(family=ui.MONO, size=11, color=P["text"]), cliponaxis=False,
                hovertemplate="%{y}: %{x:.4f}<extra></extra>")
    if ceiling is not None:
        if not oc and split == "temporal":
            fig.add_vrect(x0=AUDIT_ORACLE["macro_ci"][0], x1=AUDIT_ORACLE["macro_ci"][1], fillcolor="rgba(127,167,201,.15)", line_width=0)
        fig.add_vline(x=ceiling, line=dict(color=P["info"], dash="dash", width=1.5),
                      annotation_text=f"Bayes ceiling {ceiling:.3f}", annotation_font=dict(size=10, color=P["info"]), annotation_position="top")
    fig.update_xaxes(title="macro PR-AUC (4 heads)", range=[0, max(.3, float(d.macro_pr_auc.max()) + .06)])
    st.plotly_chart(style_fig(fig, 60 + 34 * len(d), legend=False), width="stretch", config=ui.PCFG)
    if not oc:
        st.caption("Ceiling = PR-AUC of the true generator probabilities on this split (engineer audit; band = bootstrap 95% CI). "
                   + ("" if split == "temporal" else "No ceiling stored for this split. ") + "Result CSVs carry no CI columns yet.")
    d = d.assign(**{"pct of ceiling": (100 * d.macro_pr_auc / ceiling).round(0)}) if ceiling else d
    cols = [c for c in ["model", "macro_pr_auc", "pct of ceiling", "macro_roc_auc", "recall_at_5pct_fpr"] if c in d]
    st.dataframe(d[cols].iloc[::-1], hide_index=True, width="stretch")

    ui.panel_head("ctx", "Per head", "PR-AUC; diamond = Bayes ceiling")
    fig = go.Figure()
    for _, rw in d.iterrows():
        try:
            v = ast.literal_eval(rw.per_task_pr_auc)
            fig.add_scatter(x=v, y=HEADS, mode="markers", name=rw.model, marker=dict(size=9, line=dict(color=P["s1"], width=1.5)))
        except Exception:
            pass
    if split == "temporal":
        fig.add_scatter(x=AUDIT_ORACLE["heads"], y=HEADS, mode="markers", name="Bayes ceiling", marker=dict(symbol="diamond", size=12, color=P["text"]))
    fig.update_xaxes(title="PR-AUC")
    st.plotly_chart(style_fig(fig, 300), width="stretch", config=ui.PCFG)


def _calib(T):
    df = T.get("calibration_conformal_metrics")
    if df is None:
        return ui.empty_state("calibration_conformal_metrics missing", "")
    _banner(False, "Calibration and conformal metrics on the synthetic temporal calibration split.")
    fig = go.Figure()
    for stage, col in (("uncalibrated_tabm", P["base"]), ("temp_scaled_tabm", P["accent"])):
        d = df[df.stage == stage]
        fig.add_bar(x=HEADS, y=d.brier, name=stage.replace("_", " "), marker_color=col, text=[f"{v:.3f}" for v in d.brier], textposition="outside",
                    textfont=dict(family=ui.MONO, size=10, color=P["text"]))
    fig.add_scatter(x=HEADS, y=AUDIT_PRIOR_BRIER, mode="markers", name="constant-prior Brier", marker=dict(symbol="line-ew", size=26, line=dict(color=P["info"], width=2.5)))
    fig.update_yaxes(title="Brier score (lower is better)")
    st.plotly_chart(style_fig(fig, 320), width="stretch", config=ui.PCFG)
    st.caption("A model above the blue mark is worse than always predicting the base rate. Temperature scaling cannot fix an intercept shift; "
               "treat absolute risks as ordinal. Mondrian abstention (about 74%) is a property of the class-conditional design.")
    st.dataframe(df, hide_index=True, width="stretch")


def _tel(T):
    real, syn = T.get("telemetry_real_asm_benchmark"), T.get("telemetry_benchmark")
    if real is not None:
        _banner(True, "Liersch 506 ASM recordings (Paper 8), single channel, random seam split, one seed, 46 validation positives. Only external-reality number in the project.")
        d = real.sort_values("pr_auc")
        fig = go.Figure()
        for c, col in (("pr_auc", P["accent"]), ("roc_auc", P["base"])):
            fig.add_bar(y=d.model, x=d[c], orientation="h", name=c.replace("_", "-").upper(), marker_color=col, text=[f"{v:.3f}" for v in d[c]], textposition="outside",
                        textfont=dict(family=ui.MONO, size=10, color=P["text"]), cliponaxis=False)
        fig.update_layout(barmode="group")
        fig.update_xaxes(range=[0, 1.1])
        st.plotly_chart(style_fig(fig, 260), width="stretch", config=ui.PCFG)
    if syn is not None:
        _banner(False, "Injected anomalies sit 10 to 30 sigma from normal; perfect scores here describe the simulator, not the models.")
        st.dataframe(syn, hide_index=True, width="stretch")


def _fusion(T):
    df = T.get("fusion_modes_eval")
    if df is None:
        return ui.empty_state("fusion_modes_eval missing", "")
    _banner(False, "Fusion evaluated on all test rows although only 20% have telemetry and 6% images, so Modes 2 and 3 are scored on inputs the stacker never saw in training. Read as 'no demonstrated gain', not 'no gain'.")
    fig = go.Figure(go.Bar(x=df["mode"].str.replace("_", " "), y=df.macro_pr_auc, marker_color=[P["base"], P["accent"], P["accent"]][:len(df)],
                           text=[f"{v:.4f}" for v in df.macro_pr_auc], textposition="outside", textfont=dict(family=ui.MONO, size=11, color=P["text"])))
    fig.update_yaxes(title="macro PR-AUC", range=[0, float(df.macro_pr_auc.max()) * 1.3])
    st.plotly_chart(style_fig(fig, 280, legend=False), width="stretch", config=ui.PCFG)
    st.dataframe(df, hide_index=True, width="stretch")


def _recourse(T):
    _banner(False, "Evaluated on the same TabM that proposes the change, on raw (uncalibrated) scores.")
    for k in ("bo_optimization_benchmark", "xai_counterfactual_eval", "dml_causal_audit"):
        if k in T:
            st.markdown(f"**{k.replace('_', ' ')}**")
            st.dataframe(T[k], hide_index=True, width="stretch")


def _rag(T):
    df = T.get("rag_4gate_eval")
    if df is None:
        return ui.empty_state("rag_4gate_eval missing", "")
    _banner(False, "Five hand-written cases against a nine-passage generated corpus.")
    st.dataframe(df, hide_index=True, width="stretch")


def _runtime(T):
    df = T.get("master_scorecard")
    if df is None:
        return ui.empty_state("master_scorecard missing", "")
    fig = go.Figure(go.Bar(y=df.phase, x=df.peak_vram_mb / 1024, orientation="h", marker_color=P["accent"],
                           hovertemplate="%{y}: %{x:.1f} GB<extra></extra>"))
    fig.update_xaxes(title="peak VRAM (GB)")
    st.plotly_chart(style_fig(fig, 60 + 28 * len(df), legend=False), width="stretch", config=ui.PCFG)
    st.dataframe(df, hide_index=True, width="stretch")
