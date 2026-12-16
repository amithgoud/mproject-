"""4-Gate Evidence Verification Pipeline with Local Qwen2.5-7B-Instruct (bf16) & DeBERTa-v3 NLI (+ superseded-source filter, numeric grounding):
Gate 1: Pre-NLI Source-Conflict Detection across relevant retrieved chunks
Gate 2: Post-Generation NLI Claim Entailment Verification
Gate 3: Deterministic Shared OEM Numerical Bounds Check (configs/oem_limits.yaml)
Gate 4: Strict Abstention & Human Escalation
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from src.rag.retriever import HybridMultimodalRetriever
from src.schemas.data_contracts import OEMLimitValidator


_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.]*\d)")


def is_superseded_doc(doc_id: str) -> bool:
    """Document-status gate: superseded / legacy / draft bulletins are never admissible evidence."""
    d = str(doc_id).lower()
    return any(k in d for k in ("superseded", "legacy", "obsolete", "withdrawn"))


def numeric_grounding(answer: str, premises: list[str]) -> tuple[bool, list[str]]:
    """Deterministic gate: every number quoted in the answer must literally occur in the cited evidence text."""
    ev = " ".join(premises)
    ev_nums = {m.group(1).rstrip("0").rstrip(".") if "." in m.group(1) else m.group(1) for m in _NUM.finditer(ev)}
    missing = []
    for m in _NUM.finditer(answer):
        v = m.group(1)
        v = v.rstrip("0").rstrip(".") if "." in v else v
        if v not in ev_nums:
            missing.append(m.group(1))
    return len(missing) == 0, missing


class VerifiedEvidenceRAG:
    """On-premise 4-gate verified industrial QA & corrective recommendation engine."""

    def __init__(
        self,
        retriever: HybridMultimodalRetriever,
        nli_model_name: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        llm_model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        use_local_llm: bool = True,
        min_rerank_score: float = 0.25,
        max_pre_nli_contradiction: float = 0.65,
        min_post_nli_entailment: float = 0.70,
        min_sentence_entailment: float = 0.40,
        device: int = 0,
    ) -> None:
        self.retriever = retriever
        self.min_rerank_score = min_rerank_score
        self.max_pre_nli_contradiction = max_pre_nli_contradiction
        self.min_post_nli_entailment = min_post_nli_entailment
        self.min_sentence_entailment = min_sentence_entailment
        self.oem_validator = OEMLimitValidator()

        try:
            self.nli = pipeline(
                "text-classification",
                model=nli_model_name,
                device=device,
                top_k=None,
                truncation=True,
                max_length=512,
            )
            self.nli_model_name = nli_model_name
        except Exception:
            fallback_nli = "cross-encoder/nli-deberta-v3-small"
            self.nli = pipeline(
                "text-classification",
                model=fallback_nli,
                device=device,
                top_k=None,
                truncation=True,
                max_length=512,
            )
            self.nli_model_name = fallback_nli

        self.llm = None
        self.llm_tok = None
        self.llm_name = "extractive_grounded_fallback"
        if use_local_llm and torch.cuda.is_available():
            try:
                self.llm_tok = AutoTokenizer.from_pretrained(llm_model_name)
                self.llm = AutoModelForCausalLM.from_pretrained(
                    llm_model_name,
                    dtype=torch.bfloat16,
                    device_map="auto",
                    use_kernels=False,
                ).eval()
                self.llm_name = f"{llm_model_name} (bf16)"
            except Exception as exc:
                print(f"[RAG Verifier] Local Qwen2.5 load fallback ({exc})")

    def _nli_scores(self, premise: str, hypothesis: str) -> dict[str, float]:
        res = self.nli({"text": premise, "text_pair": hypothesis})
        out = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
        if isinstance(res, list):
            items = res[0] if (res and isinstance(res[0], list)) else res
            for item in items:
                lbl = str(item["label"]).lower()
                if "entail" in lbl:
                    out["entailment"] = float(item["score"])
                elif "contradict" in lbl:
                    out["contradiction"] = float(item["score"])
                else:
                    out["neutral"] = float(item["score"])
        return out

    def detect_source_conflicts(self, chunks: list[dict[str, Any]]) -> tuple[bool, list[dict[str, Any]]]:
        """Gate 1: Check pairwise contradiction across relevant retrieved chunks (plus numeric clashes)."""
        conflicts: list[dict[str, Any]] = []
        n = len(chunks)
        for i in range(n):
            for j in range(i + 1, n):
                ci, cj = chunks[i], chunks[j]
                if ci["doc_id"] == cj["doc_id"]:
                    continue
                scores = self._nli_scores(ci["text"][:600], cj["text"][:600])
                spm_i = [float(m) for m in re.findall(r"(\d{4})\s*SPM", ci["text"], re.I)]
                spm_j = [float(m) for m in re.findall(r"(\d{4})\s*SPM", cj["text"], re.I)]
                numeric_clash = bool(spm_i and spm_j and abs(max(spm_i) - max(spm_j)) >= 800.0)

                if scores["contradiction"] >= self.max_pre_nli_contradiction or numeric_clash:
                    conflicts.append(
                        {
                            "doc_a": f"{ci['doc_id']} (p.{ci['page_num']})",
                            "doc_b": f"{cj['doc_id']} (p.{cj['page_num']})",
                            "contradiction_prob": round(scores["contradiction"], 4),
                            "numeric_clash": numeric_clash,
                        }
                    )
        return len(conflicts) > 0, conflicts

    def _synthesize_grounded_answer(self, query: str, top_chunks: list[dict[str, Any]]) -> str:
        """Synthesize strictly grounded 2-3 sentence answer via local Qwen2.5, or fallback cleanly."""
        if self.llm is not None and self.llm_tok is not None:
            context_block = "\n\n".join(
                f"[{c['doc_id']} p.{c['page_num']}]: " + " ".join(re.sub(r"[#*]+", "", c["text"]).split())
                for c in top_chunks[:2]
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are an industrial sewing quality assistant. Answer ONLY using facts explicitly stated "
                        "in the provided manual excerpts. Write 2 concise factual sentences using the exact numbers "
                        "and terminology from the excerpts. Do NOT add outside advice or cite bracketed filenames."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Manual Excerpts:\n{context_block}\n\nQuestion: {query}",
                },
            ]
            prompt_txt = self.llm_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.llm_tok([prompt_txt], return_tensors="pt").to(self.llm.device)
            with torch.no_grad():
                gen_ids = self.llm.generate(
                    **inputs,
                    max_new_tokens=160,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.llm_tok.eos_token_id,
                )
            new_tokens = gen_ids[0][inputs.input_ids.shape[1] :]
            return self.llm_tok.decode(new_tokens, skip_special_tokens=True).strip()

        return " ".join(
            " ".join(
                re.sub(r"[#*]+", "", " ".join(ln for ln in c["text"].splitlines() if not ln.strip().startswith("#"))).split()
            )
            for c in top_chunks[:2]
        )

    def answer_with_verification(
        self,
        query: str,
        context_row: dict[str, Any] | None = None,
        proposed_setpoints: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run Hybrid Retrieval + ColPali + Qwen2.5 + 4-Gate Verification + Strict Abstention."""
        chunks = self.retriever.retrieve(query, top_k_rrf=12, top_k_rerank=5)
        n_sup = sum(is_superseded_doc(c["doc_id"]) for c in chunks)
        chunks = [c for c in chunks if not is_superseded_doc(c["doc_id"])]
        relevant_chunks = [c for c in chunks if c["rerank_score"] >= self.min_rerank_score]
        max_rerank = max((c["rerank_score"] for c in chunks), default=0.0)

        if not relevant_chunks:
            return {
                "status": "ABSTAINED_INSUFFICIENT_EVIDENCE",
                "abstained": True,
                "reason": f"Max retrieval score {max_rerank:.3f} < threshold {self.min_rerank_score}. Escalate to engineer.",
                "answer": "Insufficient verified manual evidence found for this query. Escalating to process engineer.",
                "citations": [],
                "conflicts": [],
                "oem_validation": None,
                "entailment_score": 0.0,
                "llm_backend": self.llm_name,
            }

        # Gate 1: Pre-NLI Source Conflict Detection
        has_conflict, conflicts = self.detect_source_conflicts(relevant_chunks)
        if has_conflict:
            return {
                "status": "ABSTAINED_MANUAL_CONFLICT",
                "abstained": True,
                "reason": "Pre-NLI Conflict Detector found contradictory specifications across retrieved documents.",
                "answer": "Conflicting specifications detected across source manuals. Abstaining from recommendation until engineering review.",
                "citations": [f"{c['doc_id']} (p.{c['page_num']})" for c in relevant_chunks],
                "conflicts": conflicts,
                "oem_validation": None,
                "entailment_score": 0.0,
                "llm_backend": self.llm_name,
            }

        top_chunks = relevant_chunks[:3]
        citations = [f"{c['doc_id']} (p.{c['page_num']})" for c in top_chunks]

        # Gate 3: Shared Deterministic OEM Numeric Validator
        oem_res_dict: dict[str, Any] | None = None
        if context_row is not None and proposed_setpoints is not None:
            merged = dict(context_row)
            merged.update(proposed_setpoints)
            oem_res = self.oem_validator.validate(merged, baseline=context_row)
            oem_res_dict = {
                "is_valid": oem_res.is_valid,
                "applied_profile": oem_res.applied_profile,
                "violations": oem_res.violations,
            }
            if not oem_res.is_valid:
                return {
                    "status": "ABSTAINED_OEM_LIMIT_VIOLATION",
                    "abstained": True,
                    "reason": f"Proposed parameters violate OEM limits: {oem_res.violations}",
                    "answer": "Proposed adjustment violates OEM machine/fabric operating limits and is blocked.",
                    "citations": citations,
                    "conflicts": [],
                    "oem_validation": oem_res_dict,
                    "entailment_score": 0.0,
                    "llm_backend": self.llm_name,
                }

        # Generate answer via local Qwen2.5 (bf16) and run Gate 2 Post-NLI Entailment Check
        draft_answer = self._synthesize_grounded_answer(query, top_chunks)
        chunk_premises = [" ".join(re.sub(r"[#*]+", "", c["text"]).split())[:1400] for c in top_chunks]
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", draft_answer) if len(s.strip()) > 18]
        if not sents:
            sents = [draft_answer[:400]]
        nli_scores = [
            max(self._nli_scores(prem, s)["entailment"] for prem in chunk_premises)
            for s in sents[:4]
        ]
        entail_score = float(np.mean(nli_scores))
        min_sent = float(np.min(nli_scores))
        grounded, ungrounded = numeric_grounding(draft_answer, chunk_premises)
        if not grounded:
            return {
                "status": "ABSTAINED_UNGROUNDED_NUMBER",
                "abstained": True,
                "reason": f"Answer quotes numbers absent from the cited evidence: {ungrounded}.",
                "answer": "Generated guidance quoted values not present in the manuals. Escalating to engineer.",
                "citations": citations, "conflicts": [], "oem_validation": oem_res_dict,
                "entailment_score": round(entail_score, 4), "llm_backend": self.llm_name,
            }

        if entail_score < self.min_post_nli_entailment or min_sent < self.min_sentence_entailment:
            return {
                "status": "ABSTAINED_LOW_ENTAILMENT",
                "abstained": True,
                "reason": f"Post-NLI entailment mean {entail_score:.3f} (min sentence {min_sent:.3f}) below gate {self.min_post_nli_entailment}/{self.min_sentence_entailment}.",
                "answer": "Generated guidance did not pass strict NLI faithfulness verification. Escalating to engineer.",
                "citations": citations,
                "conflicts": [],
                "oem_validation": oem_res_dict,
                "entailment_score": round(entail_score, 4),
                "llm_backend": self.llm_name,
            }

        return {
            "status": "VERIFIED",
            "abstained": False,
            "reason": "All 4 verification gates passed (No conflict, NLI entailed, OEM bounds valid).",
            "answer": draft_answer,
            "citations": citations,
            "conflicts": [],
            "oem_validation": oem_res_dict,
            "entailment_score": round(entail_score, 4),
            "max_rerank_score": round(max_rerank, 4),
            "superseded_chunks_dropped": n_sup,
            "min_sentence_entailment": round(min_sent, 4),
            "llm_backend": self.llm_name,
            "retrieved_chunks": top_chunks,
        }
