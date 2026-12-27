"""SeamGuard-Omni floor console. Run:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

st.set_page_config(page_title="SeamGuard-Omni | Line Console", page_icon="app/assets/favicon.png" if (Path(__file__).parent / "assets" / "favicon.png").exists() else None,
                   layout="wide", initial_sidebar_state="expanded")

import backend as be
import state as S
import ui
from views import console, copilot, lab, ledger, recourse, telemetry, photos

VIEWS = {
    "Line Console": console.render,
    "What-If Lab": lab.render,
    "Recourse Studio": recourse.render,
    "Telemetry and Vision": telemetry.render,
    "Garment Photos": photos.render,
    "Manual Copilot": copilot.render,
    "Model Ledger": ledger.render,
}
MODES = {1: "1  Setup only", 2: "2  + Telemetry", 3: "3  + Image"}


@st.cache_resource(show_spinner="Loading models")
def _boot():
    return be.load_assets()


def main() -> None:
    ui.inject_css()
    S.init()
    ss = st.session_state
    boot = _boot()
    with st.sidebar:
        st.markdown('<div class="brand"><div class="mark"></div><div><div class="nm">SEAMGUARD</div>'
                    '<div class="ver">OMNI / floor console</div></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="railsec">View</div>', unsafe_allow_html=True)
        st.radio("View", list(VIEWS), key="nav", label_visibility="collapsed")
        st.markdown('<div class="railsec">Inference mode</div>', unsafe_allow_html=True)
        m = st.radio("Mode", list(MODES), format_func=MODES.get, index=ss.mode - 1, label_visibility="collapsed", key="mode_radio")
        ss.mode = m
        st.markdown(
            f'<div class="railfoot">Mode 1 scores the setup. Mode 2 adds a telemetry trace, Mode 3 an image.<br><br>'
            f'Backend: {be.facade_status()}<br>Data: {"real garment photos" if ss.nav=="Garment Photos" else "synthetic demo"}<br>Output: advisory, no machine write</div>',
            unsafe_allow_html=True)
    if not boot.get("ok"):
        ui.error_state("Models could not be loaded", boot.get("error", "") + " Check artifacts/checkpoints and the venv.")
        return
    try:
        VIEWS[ss.nav]()
    except Exception as e:  # last-resort guard: never show a raw traceback
        ui.error_state("This view hit an unexpected error", f"{type(e).__name__}: {str(e)[:240]}")


main()
