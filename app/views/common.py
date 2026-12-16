from __future__ import annotations

import streamlit as st

import ui
from ui import DEFECT_LABEL, esc, meter, pct
import backend as be

SETLABEL = {(True, True): ("{0,1} undecided", "warn"), (False, True): ("{1} flag", "bad"),
            (True, False): ("{0} clear", "ok"), (False, False): ("{ } empty", "warn")}
MODE_NAME = {1: "Mode 1  Tabular", 2: "Mode 2  Tabular + telemetry", 3: "Mode 3  Full omni"}


def strip(title: str, sub: str) -> None:
    m = st.session_state.mode
    s = st.session_state.S
    st.markdown(
        f'<div class="strip"><div class="vt">{esc(title)}<small>{esc(sub)}</small></div>'
        f'{ui.pill(s["style_id"], "mute")}{ui.pill(MODE_NAME[m], "ac")}{ui.pill("synthetic-trained", "warn")}'
        f'{ui.pill("advisory only", "info")}</div>', unsafe_allow_html=True)


def hitl() -> None:
    st.markdown('<div class="hitl">Human-in-the-loop: every value on this screen is advice for a mechanic or '
                'process engineer. Nothing here changes a machine setting.</div>', unsafe_allow_html=True)


def risk_rows(res: dict, ref: dict | None = None) -> str:
    """HTML table of the 4 defect heads: calibrated risk, ensemble spread band, conformal call."""
    out = ['<div class="rhead"><span>Defect head</span><span style="text-align:right">Risk %</span>'
           '<span>Bar = 0 to 40 %, white band = uncertainty interval</span><span style="text-align:right">90% conformal call</span></div>']
    from state import SCALE
    for i, d in enumerate(be.DEFECTS):
        p = res["probs"][i]
        prev = (res.get("prevalence") or [None] * 4)[i]
        lift = f'<small style="display:block;color:#6E675B">x{p / prev:.1f} base</small>' if prev else ""
        lab, tone = SETLABEL[tuple(res["sets"][i])]
        refp = ref["probs"][i] if ref else None
        out.append(
            f'<div class="rrow"><div class="nm">{DEFECT_LABEL[d]}<small>y_{d}</small></div>'
            f'<div class="num">{pct(p)}<small> %</small>{lift}</div>'
            f'{meter(p, res["lo"][i], res["hi"][i], SCALE, refp)}'
            f'<div class="cs">{ui.pill(lab, tone)}</div></div>')
    return "".join(out)


def backend_error(res: dict, what: str = "Model call failed") -> bool:
    if res.get("ok", True):
        return False
    ui.error_state(what, res.get("error", "unknown error") + " Setup values are kept; adjust and retry.")
    return True
