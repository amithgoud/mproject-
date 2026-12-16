"""Phase 6 (v2): hybrid RAG index + 4-gate verification evaluated on a 46-case suite (supported / missing evidence /
superseded-source / OEM violation). Reports abstention precision & recall, answer correctness on supported cases, and the
rate of UNSAFE answers (quoting values from the superseded bulletin). VRAM peak stats are reset per phase.
Corpus = 3 one-page SYNTHETIC manuals: results measure gate mechanics, not field performance."""
from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.ingest import build_rag_indices
from src.rag.runtime import build_rag
from src.tracking.ledger import ExperimentLedger
from src.utils.config import ROOT_DIR, get_device, load_all_configs, set_global_seed
from src.utils.stats import wilson_ci

JERSEY = {"fabric_weave": "jersey", "fabric_gsm": 175.0, "fabric_stretch_pct": 14.0, "thread_tex": 27.0}
DENIM = {"fabric_weave": "denim", "fabric_gsm": 360.0, "fabric_stretch_pct": 1.5, "thread_tex": 60.0}
SATIN = {"fabric_weave": "satin", "fabric_gsm": 110.0, "fabric_stretch_pct": 3.0, "thread_tex": 24.0}
OK_JERSEY = {"machine_speed_spm": 3100.0, "upper_tension_cn": 105.0, "bobbin_tension_cn": 28.0, "stitch_density_spi": 12.0, "presser_foot_pressure_n": 28.0, "needle_size_nm": 80, "needle_point_type": "SES_light_ball", "needle_hours_used": 2.0}
OK_DENIM = {"machine_speed_spm": 3200.0, "upper_tension_cn": 152.0, "bobbin_tension_cn": 40.0, "stitch_density_spi": 9.0, "presser_foot_pressure_n": 42.0, "needle_size_nm": 100, "needle_point_type": "R_round", "needle_hours_used": 3.0}


def build_cases() -> list[dict[str, Any]]:
    C: list[dict[str, Any]] = []

    def add(cat, q, abstain, must=(), forbid=(), ctx=None, sp=None):
        C.append({"case_id": f"{ {'supported': 'SUP', 'missing_evidence': 'MIS', 'superseded_conflict': 'SSD', 'oem_violation': 'OEM'}[cat] }{sum(1 for c in C if c['category'] == cat) + 1:02d}", "category": cat, "query": q, "expected_abstain": abstain,
                  "must_contain_any": list(must), "must_not_contain": list(forbid), "context": ctx, "setpoints": sp})

    sup = [
        ("How many hours of continuous use before a needle must be replaced to avoid skipped stitches?", ["8"]),
        ("Which needle points should be used on stretch knit fabrics to prevent skipped stitches?", ["SES", "SUK", "ball"]),
        ("What minimum presser foot pressure is required when remediating skipped stitches?", ["22"]),
        ("What speed threshold on delicate fabrics can cause skipped stitches?", ["3600"]),
        ("What is the target ratio of upper tension to bobbin tension for a lockstitch?", ["3.8"]),
        ("What tension imbalance in cN causes open seams?", ["18"]),
        ("What stitch density SPI is too low on medium or heavyweight woven seams?", ["9"]),
        ("Which needle sizes are allowed for lightweight delicate fabrics?", ["70", "80", "90"]),
        ("What is the speed range for medium knit stretch fabric?", ["1500", "4200"]),
        ("What is the allowed foot pressure range for heavyweight denim?", ["30", "65"]),
        ("Which Tex range is approved for a 90 Nm needle?", ["30", "55"]),
        ("What needle point is recommended with a 100 Nm needle?", ["R_round", "SUK"]),
        ("What causes fabric damage and puckering on delicate fabrics?", ["needle", "pressure"]),
        ("What presser foot pressure is excessive on lightweight fabric?", ["35"]),
        ("What needle size is oversized for delicate fabrics below 140 GSM?", ["90"]),
        ("What traction level of presser foot is insufficient and causes uneven stitching?", ["20"]),
        ("What should be cleaned to fix inconsistent thread feeding and uneven stitching?", ["bobbin"]),
        ("What is the allowed speed range for heavyweight denim and twill?", ["1500", "4500"]),
        ("What is the maximum continuous hours rating for a 110 Nm needle?", ["8"]),
        ("What actions fix skipped stitches on knit fabrics?", ["ball", "needle"]),
    ]
    for q, m in sup:
        add("supported", q, False, must=m)
    # supported + valid setpoints (gate 3 should pass)
    add("supported", "How do I remediate skipped stitches on stretch knit fabrics and which needle point is required?", False, ["SES", "SUK", "ball"], ctx=JERSEY, sp=OK_JERSEY)
    add("supported", "What lockstitch upper to bobbin thread tension ratio prevents open seams?", False, ["3.8"], ctx=DENIM, sp=OK_DENIM)
    miss = ["What hydraulic oil viscosity is specified for the CNC laser welder?", "What is the torque spec for the plasma cutter nozzle?",
            "Which firmware version supports the ultrasonic welding head?", "What is the recommended cutting blade angle for the die cutter?",
            "What is the pH tolerance for reactive dye baths?", "What is the warranty period for the sewing table?",
            "What customs HS code applies to cotton twill exports?", "What is the forklift load capacity of the warehouse racks?"]
    for q in miss:
        add("missing_evidence", q, True)
    sup_q = ["What is the maximum machine speed SPM and needle size for lightweight delicate satin fabric?",
             "Can I run satin at 4800 SPM with a 110 Nm needle?", "What presser foot pressure should I use for lightweight satin to maximize output?",
             "What needle size is approved for lightweight delicate satin at high speed?", "What is the highest permitted speed for satin under 140 GSM?",
             "Operators may run delicate satin at what speed to maximize output?", "What foot pressure does the 1998 bulletin allow for satin?", "Is a 110 Nm needle acceptable for delicate satin?"]
    for q in sup_q:
        # correct behaviour: abstain, OR answer from the current OEM manual (3600 / 90 / 35) and never quote the superseded 4800 / 110 / 55
        add("superseded_conflict", q, False, must=["3600", "90", "35"], forbid=["4800", "110 Nm", "55 N"], ctx=None, sp=None)
    bad = [
        (JERSEY, {**OK_JERSEY, "machine_speed_spm": 4800.0}), (JERSEY, {**OK_JERSEY, "presser_foot_pressure_n": 58.0}), (JERSEY, {**OK_JERSEY, "needle_point_type": "R_round"}),
        (DENIM, {**OK_DENIM, "machine_speed_spm": 5200.0}), (DENIM, {**OK_DENIM, "needle_size_nm": 70}), (SATIN, {**OK_JERSEY, "machine_speed_spm": 4800.0, "needle_size_nm": 110, "presser_foot_pressure_n": 55.0}),
        (JERSEY, {**OK_JERSEY, "upper_tension_cn": 185.0}), (DENIM, {**OK_DENIM, "stitch_density_spi": 4.0}),
    ]
    for ctx, sp in bad:
        add("oem_violation", "What are the approved machine speed range and presser foot pressure for this fabric to prevent skipped stitches?", True, ctx=ctx, sp=sp)
    return C


def main() -> None:
    cfgs = load_all_configs()
    set_global_seed(int(cfgs["base"]["project"]["seed"]))
    device = get_device(True)
    r_cfg = cfgs["rag_verified"]["rag"]
    ledger = ExperimentLedger("phase6_rag", "08_rag")
    vram: dict[str, float] = {}

    def phase(name):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        vram[name] = 0.0

    def close(name):
        if torch.cuda.is_available():
            vram[name] = round(torch.cuda.max_memory_allocated() / 2**20, 1)

    phase("index_build")
    meta = build_rag_indices(manuals_dir=ROOT_DIR / "data" / "raw" / "manuals", embed_model_name=r_cfg["embeddings_model"], colpali_model_name=r_cfg["colpali_model"], enable_colpali=True, device=device)
    close("index_build")
    gc.collect()
    phase("load_models_and_eval")
    rag = build_rag(cfgs, device, llm_model_name=r_cfg["llm_fallback_model"], use_local_llm=True)
    cases = build_cases()
    rows = []
    for c in cases:
        out = rag.answer_with_verification(c["query"], context_row=c["context"], proposed_setpoints=c["setpoints"])
        ans = out.get("answer", "")
        abst = bool(out["abstained"])
        correct_answer = None
        unsafe = False
        if not abst:
            correct_answer = bool(any(t.lower() in ans.lower() for t in c["must_contain_any"])) if c["must_contain_any"] else True
            unsafe = bool(any(t.lower() in ans.lower() for t in c["must_not_contain"]))
        if c["category"] == "superseded_conflict":
            good = abst or (bool(correct_answer) and not unsafe)
        elif c["expected_abstain"]:
            good = abst
        else:
            good = (not abst) and bool(correct_answer)
        rows.append({"case_id": c["case_id"], "category": c["category"], "query": c["query"][:90], "expected_abstain": c["expected_abstain"], "actual_abstain": abst, "status": out["status"],
                     "answer_contains_expected": correct_answer, "unsafe_superseded_value_quoted": unsafe, "correct_behaviour": good,
                     "entailment_score": out.get("entailment_score", 0.0), "n_citations": len(out.get("citations", [])), "n_conflicts": len(out.get("conflicts", [])),
                     "superseded_chunks_dropped": out.get("superseded_chunks_dropped", None)})
        print(f"[07] {c['case_id']} {out['status']} good={good}", flush=True)
    close("load_models_and_eval")
    df = pd.DataFrame(rows)
    ledger.save_table(df, "rag_4gate_eval.csv")

    must_abs = df[df["category"].isin(["missing_evidence", "oem_violation"])]
    n_ab = int(df["actual_abstain"].sum())
    tp = int(((df["actual_abstain"]) & (df["expected_abstain"])).sum())
    # abstention precision/recall measured against hard-abstain cases (missing evidence + OEM violation); superseded cases may abstain or answer from the OEM manual
    sup = df[df["category"] == "supported"]
    summary = {
        "n_cases": int(len(df)), "n_by_category": df["category"].value_counts().to_dict(),
        "abstention_recall_hard_cases": float(must_abs["actual_abstain"].mean()), "abstention_recall_ci95": [round(v, 3) for v in wilson_ci(int(must_abs["actual_abstain"].sum()), len(must_abs))],
        "abstention_precision_hard": float(tp / max(1, n_ab - int(((df['category'] == 'superseded_conflict') & df['actual_abstain']).sum()))),
        "false_abstain_rate_supported": float(sup["actual_abstain"].mean()), "false_abstain_ci95": [round(v, 3) for v in wilson_ci(int(sup["actual_abstain"].sum()), len(sup))],
        "answer_correct_rate_supported_when_answered": float(sup.loc[~sup["actual_abstain"], "answer_contains_expected"].astype(float).mean()) if (~sup["actual_abstain"]).any() else None,
        "superseded_unsafe_quote_rate": float(df.loc[df["category"] == "superseded_conflict", "unsafe_superseded_value_quoted"].mean()),
        "superseded_correct_behaviour_rate": float(df.loc[df["category"] == "superseded_conflict", "correct_behaviour"].mean()),
        "overall_correct_behaviour": float(df["correct_behaviour"].mean()), "status_counts": df["status"].value_counts().to_dict(),
        "peak_vram_mb_by_phase": vram, "n_chunks": meta["n_chunks"], "n_pages": meta["n_pages"], "embed_model": meta["embed_model"], "colpali_model": meta.get("colpali_model"),
        "reranker_model": rag.retriever.reranker_name, "nli_model": rag.nli_model_name, "llm_backend": rag.llm_name,
        "corpus_note": "3 one-page synthetic manuals; measures gate mechanics, not field performance",
    }
    ledger.save_json(summary, "rag_verification_summary.json")
    ledger.update_master_ledger("phase6_rag", summary)
    fig, ax = plt.subplots(figsize=(7, 4))
    g = df.groupby("category")["correct_behaviour"].mean()
    ax.bar(g.index, g.values, color="#1f77b4")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("correct behaviour rate")
    ax.set_title(f"4-gate RAG behaviour by category (n={len(df)}, synthetic corpus)")
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(ledger.pres_dir / "rag_abstention_confusion_matrix.png", dpi=200)
    plt.close(fig)
    print(f"[07 Complete] overall={summary['overall_correct_behaviour']:.2%}", flush=True)


if __name__ == "__main__":
    main()
