"""Multimodal Manual Ingestion: Layout-aware PDF table/text extraction + ColPali-v1.3 Visual Page Indexing."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pymupdf
import torch
from PIL import Image
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.utils.config import ROOT_DIR


def _tokenize_bm25(text: str) -> list[str]:
    return [t for t in text.lower().replace("/", " ").replace("-", " ").split() if len(t) > 1]


def parse_manuals_corpus(manuals_dir: Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse PDFs into section-aligned text/table chunks AND render page images for ColPali."""
    src_dir = manuals_dir or (ROOT_DIR / "data" / "raw" / "manuals")
    page_img_dir = ROOT_DIR / "data" / "vector_store" / "page_images"
    page_img_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[dict[str, Any]] = []
    pages_meta: list[dict[str, Any]] = []

    try:
        import pymupdf4llm
        has_mupdf4llm = True
    except ImportError:
        has_mupdf4llm = False

    for pdf_path in sorted(src_dir.glob("*.pdf")):
        doc = pymupdf.open(pdf_path)
        for p_idx in range(len(doc)):
            page = doc[p_idx]
            page_num = p_idx + 1
            pix = page.get_pixmap(dpi=140)
            img_path = page_img_dir / f"{pdf_path.stem}_p{page_num:03d}.png"
            pix.save(str(img_path))

            if has_mupdf4llm:
                md_text = pymupdf4llm.to_markdown(str(pdf_path), pages=[p_idx])
            else:
                md_text = page.get_text("text")

            has_table = "|" in md_text or "Table" in md_text or len(page.get_drawings()) > 3
            pages_meta.append(
                {
                    "doc_id": pdf_path.name,
                    "page_num": page_num,
                    "image_path": str(img_path),
                    "has_table_or_diagram": bool(has_table),
                    "text": md_text.strip(),
                }
            )

            clean_lines = [
                ln for ln in md_text.splitlines()
                if not (ln.strip().startswith("|") and set(ln.replace("|", "").replace("-", "").replace(":", "").strip()) == set())
            ]
            md_clean = "\n".join(clean_lines)
            raw_blocks = [blk.strip() for blk in md_clean.split("\n\n") if blk.strip()]
            paragraphs: list[str] = []
            for blk in raw_blocks:
                if len(blk) > 550 and "|" not in blk:
                    paragraphs.extend([ln.strip() for ln in blk.split("\n") if ln.strip()])
                else:
                    paragraphs.append(blk)

            buf = ""
            for blk in paragraphs:
                is_buf_heading_only = bool(buf) and all(
                    ln.strip().startswith("#") for ln in buf.splitlines() if ln.strip()
                )
                is_blk_heading = blk.lstrip().startswith("#")
                if is_buf_heading_only or (not is_blk_heading and len(buf) + len(blk) < 550):
                    buf = (buf + "\n\n" + blk).strip()
                else:
                    if buf:
                        chunks.append(
                            {
                                "chunk_id": f"{pdf_path.name}::p{page_num}::c{len(chunks)}",
                                "doc_id": pdf_path.name,
                                "page_num": page_num,
                                "image_path": str(img_path),
                                "has_table_or_diagram": bool(has_table),
                                "text": buf,
                            }
                        )
                    buf = blk
            if buf:
                chunks.append(
                    {
                        "chunk_id": f"{pdf_path.name}::p{page_num}::c{len(chunks)}",
                        "doc_id": pdf_path.name,
                        "page_num": page_num,
                        "image_path": str(img_path),
                        "has_table_or_diagram": bool(has_table),
                        "text": buf,
                    }
                )
    return chunks, pages_meta


def build_rag_indices(
    manuals_dir: Path | None = None,
    embed_model_name: str = "BAAI/bge-m3",
    colpali_model_name: str = "vidore/colpali-v1.3",
    enable_colpali: bool = True,
    device: str = "cuda",
) -> dict[str, Any]:
    """Build BM25 + BGE-M3 Dense FAISS + ColPali-v1.3 Visual Page Embeddings in data/vector_store/."""
    store_dir = ROOT_DIR / "data" / "vector_store"
    store_dir.mkdir(parents=True, exist_ok=True)

    chunks, pages_meta = parse_manuals_corpus(manuals_dir)
    texts = [c["text"] for c in chunks]

    # 1. BM25 sparse index
    tokenized = [_tokenize_bm25(t) for t in texts]
    bm25 = BM25Okapi(tokenized)
    with open(store_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)

    # 2. Dense text embeddings (BGE-M3)
    used_embed_model = embed_model_name
    try:
        st = SentenceTransformer(embed_model_name, device=device)
    except Exception:
        used_embed_model = "sentence-transformers/all-MiniLM-L6-v2"
        st = SentenceTransformer(used_embed_model, device=device)

    embs = st.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embs = np.asarray(embs, dtype=np.float32)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    faiss.write_index(index, str(store_dir / "dense.faiss"))

    # 3. Text-based page fallback FAISS
    page_texts = [f"[VISUAL_PAGE {p['doc_id']} p.{p['page_num']}] {p['text']}" for p in pages_meta]
    page_embs = st.encode(page_texts, normalize_embeddings=True, show_progress_bar=False)
    page_embs = np.asarray(page_embs, dtype=np.float32)
    p_index = faiss.IndexFlatIP(page_embs.shape[1])
    p_index.add(page_embs)
    faiss.write_index(p_index, str(store_dir / "pages_visual.faiss"))

    del st
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Real ColPali-v1.3 OCR-free visual multi-vector page indexing
    colpali_enabled = False
    if enable_colpali and pages_meta:
        try:
            from colpali_engine.models import ColPali, ColPaliProcessor

            cp_model = ColPali.from_pretrained(
                colpali_model_name,
                torch_dtype=torch.bfloat16,
                device_map=device,
            ).eval()
            cp_proc = ColPaliProcessor.from_pretrained(colpali_model_name)

            pil_pages = [Image.open(p["image_path"]).convert("RGB") for p in pages_meta]
            batch_imgs = cp_proc.process_images(pil_pages).to(cp_model.device)
            with torch.no_grad():
                img_embs = cp_model(**batch_imgs)
            torch.save([e.detach().cpu() for e in img_embs], store_dir / "colpali_page_embs.pt")
            colpali_enabled = True
            del cp_model, cp_proc, batch_imgs, img_embs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[RAG Ingest] ColPali visual indexing fallback ({exc})")

    meta_payload = {
        "embed_model": used_embed_model,
        "colpali_model": colpali_model_name if colpali_enabled else "text_page_fallback",
        "colpali_enabled": colpali_enabled,
        "n_chunks": len(chunks),
        "n_pages": len(pages_meta),
        "chunks": chunks,
        "pages": pages_meta,
    }
    with open(store_dir / "corpus_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)
    return meta_payload
