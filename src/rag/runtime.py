"""Builds the verified-RAG stack from config (shared by facade, pipeline 07 and the UI)."""
from __future__ import annotations

from typing import Any


def build_rag(cfgs: dict[str, Any], device: str, **overrides: Any):
    from src.rag.retriever import HybridMultimodalRetriever
    from src.rag.verifier import VerifiedEvidenceRAG

    r_cfg = cfgs["rag_verified"]["rag"]
    retriever = HybridMultimodalRetriever(reranker_model_name=r_cfg["reranker_model"], device=device)
    kw = dict(
        retriever=retriever,
        nli_model_name=r_cfg["nli_model"],
        min_rerank_score=float(r_cfg["thresholds"]["min_rerank_score"]),
        max_pre_nli_contradiction=float(r_cfg["thresholds"]["max_pre_nli_contradiction"]),
        min_post_nli_entailment=float(r_cfg["thresholds"]["min_post_nli_entailment"]),
        device=0 if device == "cuda" else -1,
    )
    kw.update(overrides)
    return VerifiedEvidenceRAG(**kw)
