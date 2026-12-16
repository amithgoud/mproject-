from __future__ import annotations

import streamlit as st

import backend as be
import state as S
import ui
from ui import esc
from views.common import hitl, strip

SUGGEST = [
    "How do I prevent skipped stitches on stretch jersey at this speed?",
    "What upper tension range does the manual allow for lightweight satin?",
    "What is the maximum machine speed for delicate fabric?",
    "Which needle point should I use for rib knit?",
]
# status -> (index of first failing gate or None)
GATES = ["Retrieval", "Conflict check", "OEM limits", "Entailment", "Release"]
FAIL_AT = {"ABSTAINED_INSUFFICIENT_EVIDENCE": 0, "ABSTAINED_MANUAL_CONFLICT": 1, "ABSTAINED_OEM_LIMIT_VIOLATION": 2,
           "ABSTAINED_LOW_ENTAILMENT": 3}
EXPLAIN = {
    "ABSTAINED_INSUFFICIENT_EVIDENCE": "No manual passage scored above the relevance threshold, so there is nothing to cite.",
    "ABSTAINED_MANUAL_CONFLICT": "Two manuals give different numbers for the same parameter. The tool will not pick one; ask an engineer which document is current.",
    "ABSTAINED_OEM_LIMIT_VIOLATION": "The numbers involved fall outside the OEM window for this fabric and needle. The answer is blocked rather than shown.",
    "ABSTAINED_LOW_ENTAILMENT": "The drafted answer is not supported by the cited text strongly enough, so it is withheld.",
}


def _gates(status: str, ent: float) -> str:
    fail = FAIL_AT.get(status)
    cells = []
    for i, g in enumerate(GATES):
        if fail is None:
            cls, note = "pass", ("score %.2f" % ent if g == "Entailment" else "pass")
        elif i < fail:
            cls, note = "pass", "pass"
        elif i == fail:
            cls, note = "fail", "stopped here"
        else:
            cls, note = "skip", "not reached"
        cells.append(f'<div class="gate {cls}"><b>GATE {i}</b>{esc(g)}<br>{note}</div>')
    return '<div class="gates">' + "".join(cells) + "</div>"


def _render_answer(r: dict) -> None:
    if not r.get("ok", True):
        ui.error_state("Copilot could not answer", r.get("error", "") + " Retrieval and verification models may not be loaded.")
        return
    st_ = r.get("status", "?")
    abst = bool(r.get("abstained"))
    cls = "abst" if abst else "a"
    head = ui.pill(st_, "warn" if abst else "ok")
    st.markdown(f'<div class="msg {cls}">{head}<div style="margin-top:.5rem">{esc(r.get("answer", ""))}</div></div>', unsafe_allow_html=True)
    st.markdown(_gates(st_, float(r.get("entailment_score") or 0)), unsafe_allow_html=True)
    if abst:
        st.markdown(f'<div class="hitl" style="border-left-color:#E3B341"><b>Why no answer.</b> {esc(EXPLAIN.get(st_, r.get("reason", "")))}'
                    f'<br><span class="mono" style="font-size:.72rem">{esc(r.get("reason", ""))}</span></div>', unsafe_allow_html=True)
    cites = r.get("citations") or []
    if cites:
        st.markdown("".join(f'<span class="cite">{esc(c)}</span>' for c in cites), unsafe_allow_html=True)
    if r.get("conflicts"):
        with st.expander(f"{len(r['conflicts'])} conflicting specification(s)"):
            st.write(r["conflicts"])
    if r.get("oem_validation"):
        v = r["oem_validation"]
        st.caption(f"OEM check ({v.get('applied_profile')}): " + ("within limits" if v.get("is_valid") else "; ".join(v.get("violations", []))))
    if r.get("llm_backend"):
        st.caption(f"Generator: {r['llm_backend']}")


def render() -> None:
    strip("Manual Copilot", "Questions answered only from the indexed OEM and ISO manuals, with citations")
    ss = st.session_state
    ui.panel_head("evi", "Cited manual evidence", "four gates before an answer is shown")
    st.markdown('<div class="prov" style="border-left-color:#86B36B;background:#1C2418;border-color:#3C4F30;color:#C9DDB9"><b>SMALL CORPUS.</b> '
                'The index holds 9 passages from 3 generated manuals, including one deliberately superseded bulletin. '
                'The 5-case gate test passes by construction; it is a unit test, not a field accuracy figure.</div>', unsafe_allow_html=True)
    if not be.rag_available() and be.facade_status() == "legacy":
        ui.empty_state("Manual index not found", "Expected data/vector_store/dense.faiss. Build it with the RAG ingest pipeline.")
        return
    cols = st.columns(len(SUGGEST))
    pick = None
    for c, q in zip(cols, SUGGEST):
        if c.button(q, key=f"sg_{q[:12]}", width="stretch"):
            pick = q
    q = st.chat_input("Ask about a setting, limit or procedure") or pick
    for m in ss.chat:
        st.markdown(f'<div class="msg q"><span class="pill">QUESTION</span> {esc(m["q"])}</div>', unsafe_allow_html=True)
        _render_answer(m["r"])
    if q:
        st.markdown(f'<div class="msg q"><span class="pill">QUESTION</span> {esc(q)}</div>', unsafe_allow_html=True)
        with st.spinner("Retrieving, drafting and verifying (first question loads the models, can take a minute)"):
            r = be.rag_answer(q, S.baseline_row())
        ss.chat.append({"q": q, "r": r})
        _render_answer(r)
    if not ss.chat and not q:
        ui.empty_state("No questions yet", "The setup on the Console is passed along as context; its numbers are checked against OEM limits before any answer is released.")
    if ss.chat and st.button("Clear thread"):
        ss.chat = []
        st.rerun()
    hitl()
