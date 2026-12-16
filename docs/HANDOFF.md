# SeamGuard-Omni — Handoff (v2 review & improvement pass)

Read this first, then `docs/ML_CHANGELOG.md` (file-by-file ML changes) and `docs/UI_NOTES.md` (UI design system and adapter contract). The original spec is `SEAMGUARD_OMNI_PROJECT_BLUEPRINT.md`; where this file and the blueprint disagree, this file reflects what the code actually does.

## 1. What the project is
Decision-support system for garment sewing defects: Stage 1 tabular risk (pre-sewing machine/fabric settings) -> Stage 2 telemetry anomaly -> Stage 3 vision, plus calibration/conformal triage, OOD detection, causal DML, counterfactual recourse, constrained BO, and a verified manual RAG. It never writes to machines. All tabular/vision/telemetry data except the Paper-8 ASM telemetry is **synthetic (`is_synthetic=True`)**; synthetic results measure the simulator, not the factory.

## 2. How this pass was done
1. Senior-ML-engineer audit of code + results (found D1–D14 defects).
2. Researcher pass over Papers 1–10, the proposal PDF, and 2024–26 literature (abstracts/intros of the local papers only; per-paper flaws come from the blueprint audit and were not re-verified; web items marked verified/unverified in the researcher notes).
3. Implementation of the ML plan (retrained, artifacts regenerated) and a full UI rebuild, in parallel.
Audit and research notes were scratch files and are not in the repo; their conclusions are below.

## 3. Key findings that drove the changes
- v1 tabular macro PR-AUC ~0.14 was a **data ceiling**, not weak models: the Bayes-optimal PR-AUC on the v1 test split was only 0.208. Model differences were within noise (60–246 positives/head).
- v1 conformal abstention (74%) was **forced by the class-conditional Mondrian rule**, even with true probabilities.
- v1 calibration was worse than a constant predictor on 3 of 4 heads (temperature scaling cannot fix an intercept shift; loss mixed pos_weight + focal + learned log-variance).
- v1 fusion evaluation had a mask bug (mask=1 for every row though only ~20% had telemetry, ~6% images); stacker not truly OOF.
- v1 synthetic telemetry/vision (PR-AUC 1.0) was trivial (10–30 sigma anomalies, oracle-like vision labels). v1 OOD detector trained using fault labels; its "unseen style" audit was invalid; `fpr_at_95tpr` column was mislabeled. v1 DML tested a linear slope on hinge-shaped effects. LOFO == LOGO (one weave per style). TabPFN silently fell back to logistic regression.

## 4. What changed (summary; details in ML_CHANGELOG.md / UI_NOTES.md)
- **Data:** `src/tabular/generator_v2.py` — 18 styles, weave decoupled from style, hidden confounders, label noise, missing values, quantised dials, shared latent seam state linking tabular/telemetry/images, oracle sidecar (true probs, true do-effects). Oracle columns are guarded from model inputs.
- **Honest benchmarking:** oracle ceilings, lift over prevalence, lot-grouped bootstrap CIs, paired bootstrap, repeated grouped CV, dev/final-test split, tuning on dev only (`src/utils/stats.py`, `src/tabular/tuning.py`, pipeline 02).
- **Tabular:** model zoo (`zoo.py`), production ensemble scorer (`scoring.py`), physics features; TabM loss simplified (plain BCE, fixed weights). TabPFN now fails loudly (needs `TABPFN_TOKEN`); TabICL used instead.
- **Uncertainty:** Venn-Abers/Platt/isotonic calibration; conformal risk control (FNR) triage and risk-binned LAC sets replace abstain-on-ambiguity; per-task reporting fixed; CQR for continuous targets (`pipelines/02b_calibrate_uq_ood.py`).
- **OOD:** label-free `ProcessContextOOD`; honest unseen-style audit (detector fitted without held-out styles).
- **Domain gen:** CORAL/MMD fixed to align across all domains; DANN-GP removed (broken gradient-penalty code).
- **Fusion:** cross-fitted modality scores, availability-aware stacker and evaluation (`src/fusion/modalities.py`, `stage_gated_stacker.py`).
- **Causal/recourse/BO:** DML validated against oracle do-effects on reparameterised treatments; recourse and BO use calibrated probabilities, enforce sparsity, and are scored with the generator as oracle; BO benchmarked vs Sobol/random.
- **RAG:** superseded-source filter, numeric grounding gate, per-sentence entailment minimum; eval grown 5 -> 46 cases; per-phase VRAM reporting.
- **Service facade:** `src/service/inference.py` — `load_assets`, `predict_stage1`, `recourse`, `rag_answer`, `list_results`, `list_figures`, `get_style_catalog`. The UI codes against this.
- **UI:** `app/` fully rebuilt as a six-view dark operations console (Line Console, What-If Lab, Recourse Studio, Telemetry & Vision, Manual Copilot, Model Ledger); real Mode 1/2/3 gating; native plotly; every model call guarded. Run: `.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py`.
- **Tests:** 19 pass (`pytest -q`), incl. `tests/test_v2_methods.py` (12 new).
- Config hygiene: YAML values now actually used; no hard-coded `D:/mproject`. `requirements.txt` gained tabicl, lightgbm, venn-abers, statsmodels.

## 5. Real before/after numbers (v1 vs v2 are NOT directly comparable — generator changed)
| Area | v1 | v2 |
|---|---|---|
| Stage-1 final temporal test macro PR-AUC | 0.161 | 0.428 production ensemble (CI 0.381–0.473); prevalence floor 0.061, feature-oracle ceiling 0.443 (96.6% of ceiling, 7.2x lift) |
| Triage/abstention | 74% | 49% mean review rate at FNR<=0.30 (fabric_damage 93%, near-vacuous: only 106 calibration positives) |
| Risk-binned LAC coverage (target 0.90) | — | 0.917–0.951 |
| CQR coverage seam strength / AQL | — | 0.880 (jersey 0.758) / 0.891 |
| OOD process-fault AUROC | 0.965 (used labels) | 0.959 label-free; FPR@95TPR 0.227 |
| Fusion (rows with telemetry, n=1000) | no gain | +0.097 macro PR-AUC [0.052, 0.139] |
| DML treatments validated vs oracle | 1/5 | 3/5 (sign recovered 4/5) |
| Recourse oracle-valid / OEM violations | no oracle check | 0.966 / 0 |
| BO oracle regret BO / Sobol / Random | one run | 0.0116 / 0.0217 / 0.0240 (10 garments) |
| Real ASM telemetry TCN PR-AUC | 0.886 (single split) | 0.876 ± 0.025 (5 seeds), 0.864 block split |
| RAG cases / hard-abstain recall | 5 / — | 46 / 1.00 (Wilson 0.81–1.00) |
Domain-generalisation methods: none gives a practically meaningful gain over ERM (best LOGO MK-MMD +0.0035 vs fold SD 0.075).

## 6. Known limitations / honest caveats
- Everything but Paper-8 ASM is synthetic. Synthetic vision AUROC 1.000 and RAG results over 3 one-page synthetic manuals are simulator/gate-mechanics checks, **not evidence**.
- ASM `.npy` files have no recording ids: splits are random seeds + one contiguous block split; neighbour leakage cannot be excluded.
- Not done: TabPFN (needs token + network), RealMLP; real StitchingNet / garment / manual corpus; `rag_answer` facade function was not smoke-tested directly (pipeline 07 exercises the same stack); no unit test for BO bound handling beyond feasible-pick/hypervolume; RAG gates needing the 7B model are only exercised by pipeline 07.
- Weak spots: CQR under-covers jersey; OOD false-alarm 8.3% on well-represented styles vs 5% nominal; foot-pressure DML has poor overlap; all 8 superseded-source RAG cases abstain (safe but conservative); BO is 10 garments x 1 seed; fusion gains on image/both subsets have wide CIs (n=362/151); DG numbers use 20-epoch TabM and aren't comparable to stage-1 tables; pipeline 03 takes ~2 h.
- UI: Pareto/BO search in Recourse Studio still uses the legacy BoTorch path on raw (uncalibrated) scores and is labelled as such (~50 s); Ledger ceilings/prevalence were hard-coded from the audit where CSVs lacked oracle columns (v2 now writes `02_tabular/oracle_ceiling`; wire the Ledger to it); Recourse Studio was not screenshot-checked; first Copilot query loads RAG models (~30 s). Verified after retraining: AppTest loads with no exceptions, facade serves 35 tables, 19 tests pass.
- Blueprint deviations still standing: Docling replaced by pymupdf4llm; Qwen2.5-7B bf16 instead of 14B-AWQ (RAG peak VRAM ~19.8 GB, not the blueprint's budget); ColPali/YOLO/Dinomaly trained only on synthetic images.

## 7. Suggested next steps (priority order)
1. Obtain real data: StitchingNet (leave-one-fabric-out), real factory/DoE logs for Stage 1, real OEM/SOP manuals; retrain and keep `is_synthetic` honest.
2. ASM telemetry: recover recording ids, do recording-level splits.
3. Wire Ledger to the v2 oracle/CI columns; move Pareto/BO onto calibrated scores in the facade.
4. Fix CQR coverage for jersey (weave-conditional CQR), add more fabric_damage positives for CRC.
5. Larger BO/recourse benchmarks (more garments, seeds); add BO bound-handling and RAG-gate unit tests.
6. Run TabPFN with a token; try RealMLP; consider Docling and the 14B-AWQ model if budget requires.

## 8. Reproduce
`pipelines/01_prepare_data.py` -> `02_train_tabular_uq.py` -> `02b_calibrate_uq_ood.py` -> `03_train_domain_gen.py` -> `04_train_vision.py` -> `05_train_telemetry.py` (+ `05b_train_real_asm_telemetry.py`) -> `06_train_fusion_causal_bo.py` -> `07_build_rag_index.py` -> `08_export_presentation_pack.py`. Use `.venv\Scripts\python.exe` from `d:\mproject`. v1 baselines kept in `artifacts/baseline_v1/presentation`.
