"""Hybrid Multimodal Retriever: BM25 + BGE-M3 + ColPali-v1.3 Visual MaxSim RRF + BGE-Reranker-v2-m3."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.rag.ingest import _tokenize_bm25
from src.utils.config import ROOT_DIR


class HybridMultimodalRetriever:
    """Retrieves top-k evidence chunks via RRF(BM25, Dense, ColPali Visual MaxSim) + CrossEncoder reranker."""

    def __init__(
        self,
        store_dir: Path | None = None,
        reranker_model_name: str = "BAAI/bge-reranker-v2-m3",
        use_colpali: bool = True,
        device: str = "cuda",
    ) -> None:
        self.device = device
        self.store_dir = store_dir or (ROOT_DIR / "data" / "vector_store")
        with open(self.store_dir / "corpus_meta.json", "r", encoding="utf-8") as f:
            self.meta: dict[str, Any] = json.load(f)
        self.chunks: list[dict[str, Any]] = self.meta["chunks"]
        self.pages: list[dict[str, Any]] = self.meta["pages"]
        for row in self.chunks + self.pages:
            if row.get("image_path"):
                row["image_path"] = str(ROOT_DIR / row["image_path"])

        with open(self.store_dir / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        self.dense_idx = faiss.read_index(str(self.store_dir / "dense.faiss"))
        self.page_idx = faiss.read_index(str(self.store_dir / "pages_visual.faiss"))

        self.embedder = SentenceTransformer(self.meta["embed_model"], device=device)
        try:
            self.reranker = CrossEncoder(reranker_model_name, device=device)
            self.reranker_name = reranker_model_name
        except Exception:
            self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)
            self.reranker_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"

        self.colpali_model = None
        self.colpali_proc = None
        self.colpali_page_embs = None
        colpali_pt = self.store_dir / "colpali_page_embs.pt"
        if use_colpali and self.meta.get("colpali_enabled") and colpali_pt.exists():
            try:
                from colpali_engine.models import ColPali, ColPaliProcessor

                cp_name = self.meta["colpali_model"]
                self.colpali_model = ColPali.from_pretrained(
                    cp_name, torch_dtype=torch.bfloat16, device_map=device
                ).eval()
                self.colpali_proc = ColPaliProcessor.from_pretrained(cp_name)
                self.colpali_page_embs = [e.to(self.colpali_model.device) for e in torch.load(colpali_pt, map_location="cpu")]
            except Exception as exc:
                print(f"[RAG Retriever] ColPali runtime fallback ({exc})")

    def _visual_page_ranking(self, query: str, q_emb: np.ndarray) -> tuple[list[tuple[str, int]], dict[tuple[str, int], float]]:
        """Score visual pages using ColPali MaxSim when loaded, else fallback FAISS."""
        if self.colpali_model is not None and self.colpali_proc is not None and self.colpali_page_embs is not None:
            batch_q = self.colpali_proc.process_queries(texts=[query]).to(self.colpali_model.device)
            with torch.no_grad():
                q_mv = self.colpali_model(**batch_q)
            scores = self.colpali_proc.score_multi_vector(q_mv, self.colpali_page_embs)[0].cpu().numpy()
            order = np.argsort(-scores)
            ranked_keys = [(self.pages[int(i)]["doc_id"], self.pages[int(i)]["page_num"]) for i in order]
            score_map = {
                (self.pages[int(i)]["doc_id"], self.pages[int(i)]["page_num"]): float(scores[int(i)])
                for i in order
            }
            return ranked_keys, score_map

        _, p_indices = self.page_idx.search(q_emb, min(5, len(self.pages)))
        ranked_keys = [(self.pages[int(i)]["doc_id"], self.pages[int(i)]["page_num"]) for i in p_indices[0] if i >= 0]
        return ranked_keys, {k: 1.0 / (r + 1) for r, k in enumerate(ranked_keys)}

    def retrieve(self, query: str, top_k_rrf: int = 12, top_k_rerank: int = 5) -> list[dict[str, Any]]:
        """Run hybrid retrieval + RRF + CrossEncoder reranking."""
        n_chunks = len(self.chunks)
        bm25_scores = self.bm25.get_scores(_tokenize_bm25(query))
        bm25_order = np.argsort(-bm25_scores)[:top_k_rrf]

        q_emb = self.embedder.encode([query], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        _, d_indices = self.dense_idx.search(q_emb, min(top_k_rrf, n_chunks))
        dense_order = d_indices[0]

        vis_ranked_keys, vis_score_map = self._visual_page_ranking(query, q_emb)
        vis_rank_lookup = {k: rank for rank, k in enumerate(vis_ranked_keys)}

        rrf_scores = np.zeros(n_chunks, dtype=np.float64)
        for rank, idx in enumerate(bm25_order):
            rrf_scores[int(idx)] += 1.0 / (60.0 + rank + 1)
        for rank, idx in enumerate(dense_order):
            if idx >= 0:
                rrf_scores[int(idx)] += 1.0 / (60.0 + rank + 1)
        for idx, ch in enumerate(self.chunks):
            pk = (ch["doc_id"], ch["page_num"])
            if pk in vis_rank_lookup:
                rrf_scores[idx] += 1.0 / (60.0 + vis_rank_lookup[pk] + 1)

        cand_indices = np.argsort(-rrf_scores)[: min(top_k_rrf, n_chunks)]
        pairs = [[query, self.chunks[int(i)]["text"]] for i in cand_indices]
        ce_raw = np.asarray(self.reranker.predict(pairs), dtype=np.float64)
        if (ce_raw < 0.0).any() or (ce_raw > 1.0).any():
            ce_probs = 1.0 / (1.0 + np.exp(-np.clip(ce_raw, -15.0, 15.0)))
        else:
            ce_probs = np.clip(ce_raw, 0.0, 1.0)

        ranked = []
        for idx, rr, ce_p in zip(cand_indices, rrf_scores[cand_indices], ce_probs):
            ch = dict(self.chunks[int(idx)])
            pk = (ch["doc_id"], ch["page_num"])
            ch["rrf_score"] = round(float(rr), 5)
            ch["rerank_score"] = round(float(ce_p), 4)
            ch["colpali_page_score"] = round(float(vis_score_map.get(pk, 0.0)), 3)
            ranked.append(ch)

        ranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k_rerank]
