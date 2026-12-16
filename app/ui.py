"""Design system: CSS, plotly template, small HTML components."""
from __future__ import annotations

import html
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

P = {
    "bg": "#13110E", "s1": "#1B1814", "s2": "#242018", "line": "#383128", "grid": "#2A251E",
    "text": "#E8E1D4", "mute": "#9C9385", "dim": "#6E675B",
    "accent": "#FF6A1A", "accent_dim": "#7A3510",
    "ok": "#86B36B", "warn": "#E3B341", "bad": "#E5534B", "info": "#7FA7C9",
    "base": "#8A8274",
}
MONO = "Cascadia Mono, Consolas, ui-monospace, monospace"
SANS = "Bahnschrift, 'Segoe UI Variable Text', 'Segoe UI', system-ui, sans-serif"
DEFECT_LABEL = {
    "skipped_stitch": "Skipped stitch", "open_seam": "Open seam",
    "fabric_damage": "Fabric damage", "uneven_stitching": "Uneven stitching",
}


def inject_css() -> None:
    css = (Path(__file__).parent / "assets" / "theme.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def pct(p: float, d: int = 1) -> str:
    return f"{100 * p:.{d}f}"


def panel_head(kind: str, title: str, sub: str = "") -> None:
    """kind in pred|ood|rec|evi - gives each evidence class its own edge color and tag."""
    tag = {"pred": "PREDICTION", "ood": "OOD / GUARDRAIL", "rec": "SIMULATED RECOURSE", "evi": "MANUAL EVIDENCE",
           "ctx": "CONTEXT", "sim": "SCENARIO"}[kind]
    st.markdown(
        f'<div class="ph ph-{kind}"><span class="tag">{tag}</span><span class="ttl">{esc(title)}</span>'
        f'<span class="sub">{esc(sub)}</span></div>', unsafe_allow_html=True)


def pill(text: str, tone: str = "mute") -> str:
    return f'<span class="pill pill-{tone}">{esc(text)}</span>'


def stat(label: str, value: str, unit: str = "", sub: str = "", tone: str = "") -> str:
    return (f'<div class="stat {tone}"><div class="lb">{esc(label)}</div>'
            f'<div class="vl">{value}<span class="un">{esc(unit)}</span></div><div class="sb">{sub}</div></div>')


def rail(label: str, lo: float, hi: float, ok_lo: float, ok_hi: float, base: float, cur: float, unit: str) -> str:
    """Range rail: full lever range, OEM-allowed segment, baseline tick, current marker."""
    span = max(hi - lo, 1e-9)
    f = lambda v: max(0.0, min(100.0, 100 * (v - lo) / span))
    inside = ok_lo - 1e-6 <= cur <= ok_hi + 1e-6
    tone = "ok" if inside else "bad"
    return (
        f'<div class="rail"><div class="rl"><span>{esc(label)}</span>'
        f'<span class="rv {tone}">{cur:g} {esc(unit)}</span></div>'
        f'<div class="rt"><div class="ra" style="left:{f(ok_lo):.1f}%;width:{f(ok_hi) - f(ok_lo):.1f}%"></div>'
        f'<div class="rb" style="left:{f(base):.1f}%"></div>'
        f'<div class="rc {tone}" style="left:{f(cur):.1f}%"></div></div>'
        f'<div class="rr"><span>{lo:g}</span><span class="oem">OEM {ok_lo:g} to {ok_hi:g}</span><span>{hi:g}</span></div></div>')


def meter(p: float, lo: float | None, hi: float | None, scale: float, ref: float | None = None, cls: str = "") -> str:
    """Horizontal risk bar with optional uncertainty band and baseline reference tick."""
    w = min(100.0, 100 * p / scale)
    band = ""
    if lo is not None and hi is not None:
        a, b = max(0, 100 * lo / scale), min(100, 100 * hi / scale)
        band = f'<div class="mband" style="left:{a:.1f}%;width:{max(b - a, 0.6):.1f}%"></div>'
    tick = f'<div class="mref" style="left:{min(100, 100 * ref / scale):.1f}%"></div>' if ref is not None else ""
    return f'<div class="meter {cls}"><div class="mfill" style="width:{w:.1f}%"></div>{band}{tick}</div>'


def empty_state(title: str, body: str) -> None:
    st.markdown(f'<div class="empty"><div class="et">{esc(title)}</div><div class="eb">{esc(body)}</div></div>',
                unsafe_allow_html=True)


def error_state(what: str, detail: str) -> None:
    st.markdown(
        f'<div class="empty err"><div class="et">{esc(what)}</div><div class="eb">{esc(detail)}</div></div>',
        unsafe_allow_html=True)


def style_fig(fig: go.Figure, h: int = 320, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=h, margin=dict(l=8, r=8, t=28, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=P["s1"],
        font=dict(family=SANS, size=12, color=P["text"]),
        hoverlabel=dict(bgcolor=P["s2"], bordercolor=P["line"], font=dict(family=MONO, size=12, color=P["text"])),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11, color=P["mute"]), bgcolor="rgba(0,0,0,0)")
        if legend else dict(visible=False),
        colorway=[P["accent"], P["info"], P["ok"], P["warn"], P["mute"]],
    )
    fig.update_xaxes(gridcolor=P["grid"], zerolinecolor=P["line"], linecolor=P["line"], tickfont=dict(family=MONO, size=11, color=P["mute"]),
                     title_font=dict(size=11, color=P["mute"]))
    fig.update_yaxes(gridcolor=P["grid"], zerolinecolor=P["line"], linecolor=P["line"], tickfont=dict(family=MONO, size=11, color=P["mute"]),
                     title_font=dict(size=11, color=P["mute"]))
    return fig


PCFG = {"displayModeBar": False, "scrollZoom": False}


def provenance_banner(is_synth: bool = True) -> None:
    st.markdown(
        '<div class="prov"><b>SYNTHETIC-TRAINED.</b> Tabular, telemetry and image models were trained and scored on '
        'generated data (is_synthetic=True), except the real-ASM telemetry benchmark. Risks are decision support, '
        'not validated on factory output. Settings are never written to a machine.</div>', unsafe_allow_html=True)
