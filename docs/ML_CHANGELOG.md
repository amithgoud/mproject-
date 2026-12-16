# SeamGuard-Omni ML changelog (v1 -> v2)

All data are synthetic (`is_synthetic=True`) except the Paper-8 ASM telemetry in pipeline 05b. Every number below was read from a file
written by a real run in this repository (`artifacts/presentation/**`, `artifacts/logs/**`). "v1" numbers come from
`artifacts/baseline_v1/presentation/**` (copied before the overwrite). The v1 data themselves were overwritten by the v2 generator, so v1 and v2
absolute numbers are NOT comparable; each is only meaningful against its own prevalence and Bayes ceiling.

## 1. Honest benchmark protocol

* Generator v2 (`src/tabular/generator_v2.py`): 18 styles, weave decoupled from style, hidden confounders (operator shift, machine tension offset, thread-lot lint, wear residual,
  feed slip), smooth interaction logits, intercepts bisected to target prevalences (8.6 / 5.3 / 4.0 / 4.35 %), asymmetric label noise (miss 8 %, false alarm 0.4 %), missing values,
  quantised dials, late-introduced styles. Telemetry (4400 seams on sensor-retrofitted machines) and images (1800) are generated from the same latent seam state and realised defects.
  Oracle sidecar (`stage1_oracle.parquet`) holds true probabilities; `assert_stage1_causal_isolation` rejects oracle/latent columns as features.
* Bayes ceilings (`oracle_ceiling.csv`): feature-level oracle (MC marginalisation of hidden latents, exact posterior over operator shift) and full-latent oracle. Final test macro PR-AUC:
  prevalence 0.061, feature oracle 0.443, full-latent oracle 0.481.
* Protocol: dev = first 80 % of lots chronologically (9600 rows), final test = last 20 % (2400 rows, never used for tuning). Repeated StratifiedGroupKFold (5 x 3 seeds) on dev,
  lot-grouped bootstrap CIs, paired group bootstrap between models, Optuna tuning on dev only, LOGO (6 style folds), LOFO (6 weave folds), and three difficulty worlds (signal 1.0 / 0.7 / 0.45).

## 2. Tabular models (pipeline 02)

Final temporal test, macro PR-AUC (95 % lot-bootstrap CI), fraction of feature-oracle ceiling 0.443:

| model | PR-AUC | CI | frac ceiling |
|---|---|---|---|
| Prevalence | 0.061 | 0.051-0.069 | 0.14 |
| LR_raw | 0.350 | 0.311-0.392 | 0.79 |
| CatBoost_v1style (v1 recipe) | 0.353 | 0.313-0.398 | 0.80 |
| TabM | 0.351 | 0.313-0.391 | 0.79 |
| RandomForest | 0.376 | 0.330-0.419 | 0.85 |
| LightGBM_tuned | 0.418 | 0.371-0.466 | 0.94 |
| CatBoost_tuned | 0.419 | 0.371-0.467 | 0.95 |
| LR_eng (physics features) | 0.421 | 0.376-0.466 | 0.95 |
| TabICL | 0.426 | 0.380-0.472 | 0.96 |
| **Ensemble (production)** | **0.428** | 0.381-0.473 | **0.97** |
| Ensemble+TabICL | 0.431 | 0.382-0.476 | 0.97 |

Findings that matter:
* The v1 recipe (untuned CatBoost on raw columns) is 0.067 PR-AUC below the production ensemble in repeated CV, paired CI [0.054, 0.079]. Engineered physics features + tuned GBDT are the big lever.
* On this generator a physics-feature logistic regression is statistically indistinguishable from the ensemble (paired diff -0.005, CI [-0.013, +0.001]). TabM is clearly worse than GBDT/LR (-0.069). TabICL equals the ensemble (+0.0004, n.s.) and is only run for 1 repeat (cost).
* Models are within ~3 % of the Bayes feature ceiling: the remaining headroom is small, so further tabular model work has low expected value.
* TabPFN: NOT RUN. The installed `tabpfn` needs a licence token (`TABPFN_TOKEN`) / network access; the run records `UNAVAILABLE` with the exception text in `tabular_benchmark_*.csv` and `tabpfn_status.json`; there is no silent fallback to another model under the TabPFN name.
* TabM loss: the v1 learned log-variance task weighting and focal loss were removed (plain BCE, fixed task weights, early stopping on validation log-loss). YAML values (`focal_gamma`, `lr`, `dropout`, ...) are now the values actually used; covered by a unit test.
* Difficulty worlds (`tabular_generator_worlds.csv`): LR_eng reaches 97 / 93 / 92 % of the ceiling in the easy / realistic / hard worlds. The benchmark can separate methods only when signal exists; it is not a measure of field performance.
* Shift protocols (`tabular_domain_shift_protocols.csv`, dev rows only): Ensemble macro PR-AUC 0.371 under leave-style-group-out (93 % of ceiling, worst fold 0.264 vs oracle 0.269) and 0.372 under leave-one-weave-out (93 %, worst 0.239 vs 0.255). The v1 recipe drops to 0.294 / 0.300 (73-75 %), TabM 0.303 / 0.302. Tuned GBDT and physics features generalise across styles and weaves; the neural model and raw-column CatBoost do not.

## 3. Calibration and uncertainty (pipeline 02b)

* Calibrators now act on logits: identity, temperature, Platt, isotonic, Venn-Abers (`src/uncertainty/calibration.py`). Venn-Abers is production, fitted on lot-grouped out-of-fold ensemble logits; the facade exposes the [p0, p1] interval as `prob_interval`.
  v1's temperature-only scaling could not fix the open_seam slope (1.57); Platt / VA bring slopes to 1.0-1.2 and raise open_seam Brier skill 0.120 -> 0.147 (see `calibration_comparison.csv`). Differences between calibrators are mostly inside bootstrap CIs.
* v1's class-conditional Mondrian rule abstained (set size {0,1}) on 67-74 % of garments for ~0.90 marginal coverage (still reproduced in `conformal_legacy_design_contrast.csv`: abstention 0.679).
  Replaced by (a) `RiskControlledTriage` (conformal risk control, per-head FNR budget 0.30/0.20, or a 15 % review budget) and (b) `RiskBinnedLAC` marginal sets Mondrian-split by predicted-risk bin.
  Risk-binned LAC marginal coverage is 0.917-0.951 (target 0.90), singleton rate 0.92-0.99 (so the sets are informative; positive-class coverage is low, 0.15-0.50, which is inherent to marginal sets at 4-9 % prevalence and why triage is the recommended decision rule).
  CRC at FNR<=0.30 reviews 19 % (skipped), 42 % (open seam), 41 % (uneven), but 93 % for fabric_damage: only 106 positives in the calibration pool make the finite-sample bound near-vacuous for that head. The 15 % budget mode gives FNR 0.30-0.45 at 16-23 % review. Both are reported (`triage_conformal_risk_control.csv`).
* Per-target CQR (lot-disjoint calibration) coverage on the final test: seam strength 0.880 (target 0.90; worst weave `jersey` 0.758), AQL defect rate 0.891 (worst weave 0.867). Under-coverage is real and reported, not tuned away.
* Epistemic fields: `epistemic` = disagreement across ensemble components, `epistemic_mi` = TabM mutual information.

## 4. OOD (pipeline 02b)

* `ProcessContextOOD` (`src/uncertainty/process_ood.py`): a conditional VAE of settings given context with free bits and a beta ramp (v1 collapsed: KL 0.003; v2 mean KL 2.08 nats, 4/4 active units), cross-fitted gradient-boosted residual Mahalanobis, ECOD, and a separate context-familiarity score (Mahalanobis + kNN). Conformal p-values on lot-disjoint rows. Trained WITHOUT the injected-fault label (v1 trained with it, so its 0.9646 AUROC was supervised).
* Process-fault benchmark (73 faults in 2400 test rows): fused AUROC 0.959, AUPRC 0.701, FPR@95TPR 0.227 (v1 column was mislabelled, its "0.209" was a different quantity), IsolationForest 0.641 / 0.072 / 0.890.
* Unseen-style audit redone with the detector refitted WITHOUT the held-out styles (6 folds of 2-3 styles): held-out rows flagged unfamiliar 95.6 % (mean), context AUROC held-out vs seen 0.978, false-alarm rate on well-represented seen styles (>=200 training rows) 8.3 % (nominal 5 %). Styles that are rare in the dev window are flagged 93 % of the time; this is listed separately because it is a property of the temporal generator (late-introduced styles), not a detector fault.

## 5. Fusion (pipeline 06; modalities are synthetic)

* v1 bug: the stacker received availability masks of all ones; zero-filled features of absent modalities were treated as observed. v2 `OffsetLogitFusion` (`src/fusion/stage_gated_stacker.py`) is a ridge-logistic product-of-experts with the stage-1 logit as offset, trained only on records that actually have the modality using cross-fitted (lot-grouped OOF) telemetry/vision scores. A missing modality gives EXACTLY the stage-1 logit (unit tests). A neural gate with fixed masks is kept as a secondary model.
* Per-availability evaluation on the final test (macro PR-AUC, paired lot bootstrap vs stage-1 only):
  rows with telemetry (n=1000) 0.402 -> 0.499 (diff +0.097, CI [0.052, 0.139]); rows with image (n=362) 0.372 -> 0.479 (OffsetLogit, n.s.) / 0.606 (neural gate, sig.); both (n=151) 0.391 -> 0.530 / 0.707; neither (n=1189) unchanged at 0.418.
  v1: Mode3 - Mode1 = -0.003 (nothing).
* Caveat that must travel with these numbers: fused scores exceed the "full-latent oracle" on rows that have a modality. This is expected, not a leak: the oracle knows only pre-process probabilities, while telemetry and images observe the realised defect. The synthetic vision test AUROC is 1.000 (images are trivially separable) and telemetry anomaly AUROC is 0.898. These numbers describe the simulator and are NOT evidence of field performance.

## 6. Causal, recourse, BO (pipeline 06)

* DML (`src/optimization/causal_dml.py`): LinearDML with a piecewise-linear spline treatment featuriser on reparameterised treatments (speed +300 spm, needle hours +3, tension imbalance +10 cN, SPI +1, foot +5 N), conditional-density-ratio overlap (ESS), lot-cluster bootstrap CIs, operator-shift adjusted (spec A) vs omitted (spec B), approximate robustness value, and validation against generator do-effects.
  Spec A on the dev set: oracle sign recovered for 4/5 treatments (all except presser foot, whose true effect is +0.0026 with ESS ratio 0.07, i.e. poor overlap); CI covers the oracle for 4/5; "validated" (covers oracle, |bias|<0.3 |oracle|, adequate overlap) for 3/5 (speed, imbalance, SPI). Needle hours: estimate 0.0377 vs oracle 0.0442, CI [0.0324, 0.0408] narrowly misses. v1 "validated" 1/5 meant only that the CI excluded zero.
  Spec B (omit operator shift) has wider, anti-conservative analytic CIs and validated 0/5.
  Across 4 independent worlds (`dml_replicate_summary.csv`): sign accuracy 1.0 for hours/imbalance/speed/SPI, 0.25 for foot; RMSE 0.002-0.007.
* Recourse (`src/optimization/recourse.py`, real implementation; v1 was a stub): L0<=3, OEM-feasible, plausibility via OOD, scored by the calibrated ensemble with Venn-Abers upper-bound reporting, validated against the oracle on 29 garments sampled from the top risk decile of the final test: mean predicted risk reduction 0.615, mean ORACLE reduction 0.629 (needle-only baseline 0.508), 96.6 % of recommendations oracle-valid (>=0.01 reduction), 0 OEM violations, mean sparsity 2.86 (max 3), 96.6 % plausible. v1: sparsity 5, no oracle check.
* BO (`src/optimization/botorch_opt.py`): BoTorch MixedSingleTaskGP + qLogNEHVI with an outcome constraint (max-head Venn-Abers upper probability <= 0.15) vs Sobol and random at equal budget over 10 garments, scored by oracle regret: BO 0.0116 +- 0.0083, Sobol 0.0217, Random 0.0240. Paired difference regret(Sobol)-regret(BO) = 0.0101, 95 % CI [0.0038, 0.0179], BO wins 8/10; vs Random 0.0124 [0.0020, 0.0230], 8/10. Feasible-candidate rate 0.70 vs 0.43 / 0.40. A 10 % OEM-violation rate is identical for all three methods (one garment whose baseline row is itself outside OEM limits), so it is not attributable to BO.

## 7. Domain generalisation (pipeline 03)

`pipelines/03_train_domain_gen.py` was rewritten: dev rows only, 6 LOGO folds + 6 LOFO folds x 2 seeds, plain-BCE TabM loss, fold-paired bootstrap vs ERM.
Deep CORAL / MK-MMD now align domain pairs sampled across ALL domains present in a batch (v1 aligned only the first two). The v1 worst-style metric (initialised at 1.0 and updated with `min` over styles with >=20 rows) was dropped for per-fold worst-fold PR-AUC. DANN-GP is not run (see section 11).

| axis | method | mean PR-AUC | worst fold | diff vs ERM [95 % CI] |
|---|---|---|---|---|
| LOGO | ERM | 0.280 | 0.197 | - |
| LOGO | GroupDRO | 0.274 | 0.189 | -0.006 [-0.016, +0.005] |
| LOGO | Deep CORAL | 0.280 | 0.197 | +0.0004 [-0.0003, +0.0012] |
| LOGO | MK-MMD | 0.283 | 0.201 | +0.0035 [+0.0016, +0.0055] |
| LOFO | ERM | 0.299 | 0.173 | - |
| LOFO | GroupDRO | 0.289 | 0.170 | -0.010 [-0.021, +0.001] |
| LOFO | Deep CORAL | 0.299 | 0.172 | -0.0003 [-0.0007, +0.0001] |
| LOFO | MK-MMD | 0.298 | 0.171 | -0.001 [-0.006, +0.003] |

Conclusion: no domain-generalisation method gives a practically meaningful gain; MK-MMD on LOGO is nominally significant at +0.0035 PR-AUC, which is about 5 % of the fold SD (0.075) and is not a useful effect. v1's apparent differences between methods (e.g. GroupDRO 0.1437 vs ERM 0.1402) were noise of the same size. More important: all TabM-based DG models (0.28-0.30) are far below the tuned GBDT / physics-feature LR under the same protocols (0.36-0.37, `tabular_domain_shift_protocols.csv`), so the right domain-generalisation lever on this problem is the feature representation, not the alignment loss. These DG numbers are not directly comparable with section 2: they use the 20-epoch TabM without early stopping.

## 8. Vision / telemetry (pipelines 04, 05, 05b)

* Synthetic telemetry (pipeline 05, unchanged architecture, new v2 data): TCN PR-AUC 0.715 (v1 1.000), PatchTST 0.630, Paper-8 CNN 0.216. The v2 generator's seam anomalies are no longer trivially separable (v1 1.000 was a generator artefact).
* Synthetic vision (pipeline 04): MobileNetV3 macro-F1 0.974 / AUROC 1.000 (images remain trivially separable in the simulator, i.e. this number carries no information), YOLO11s mAP50 0.905, Dinomaly AUROC 0.893, PatchCore 0.796, DSSIM-AE 0.579. Not evidence.
* Real ASM data (pipeline 05b, `is_synthetic=False`): the `.npy` files carry no recording ids, so recording-level splitting is impossible; 5 random-split seeds + one contiguous-block split (assumes file order is time order) with test-set bootstrap CIs and a simple summary-statistics logistic-regression baseline.
  Random split (5 seeds): TCN PR-AUC 0.876 +- 0.025, PatchTST 0.874 +- 0.021, LR on summary stats 0.820 +- 0.028, Paper-8 CNN 0.637 +- 0.059. Block split: TCN 0.864, PatchTST 0.827, LR 0.740, CNN 0.609. v1 reported a single split (TCN 0.886, PatchTST 0.909). The deep models beat the simple baseline by 0.05-0.12 PR-AUC; the TCN/PatchTST ordering is within noise.
  Limitation: neighbouring stitch-sequences from the same recording may leak between random splits; the block split reduces but cannot exclude this.

## 9. RAG (pipeline 07)

* Gates added in `src/rag/verifier.py`: superseded/legacy/obsolete/withdrawn sources are removed before retrieval scoring, deterministic numeric grounding (every number in the answer must occur in the cited chunks), per-sentence minimum entailment (0.40) in addition to the mean (0.70).
* Qwen2.5-7B-Instruct loads in bf16 (the old docstring said 4-bit; fixed). VRAM peak stats are reset per phase: index build 13.6 GB, model load + evaluation 19.8 GB.
* 46-case suite on the 3-page synthetic corpus: 22 supported, 8 missing-evidence, 8 superseded-conflict, 8 OEM-violation. Hard-abstain recall 1.00 (16/16, Wilson CI 0.81-1.00), abstention precision 0.89, false-abstain on supported 9.1 % (2/22; CI 0.03-0.28, both low-entailment), answer contains expected fact when answered 100 %, 0 superseded values quoted. All 8 OEM cases are stopped by Gate 3 itself. All 8 superseded-source cases abstained (6 on entailment/numeric grounding, 2 on retrieval) and none were answered from the current OEM manual: safe but conservative. Overall correct behaviour 95.7 % (44/46). v1: 5 hand-picked cases. The corpus is 9 chunks; this measures gate mechanics only.

## 10. Config hygiene and tests

* `ROOT_DIR` derived from `SEAMGUARD_ROOT` or the file location; `configs/base.yaml` has no hard-coded `D:/mproject`.
* Tests: `tests/test_v2_methods.py` (CRC FNR control over 40 simulated calibrations, risk-binned LAC coverage, Venn-Abers ordering and calibration, fusion missing-modality identity and independence from absent-modality features, BO feasibility selection and empty-feasible hypervolume, group bootstrap, oracle-column isolation guard, RAG numeric/superseded gates, DML direction vs oracle, YAML loss switch). Full suite: 19 passed.
  Not covered by a dedicated unit test: BO bound handling beyond the pick/hypervolume checks (exercised only by the 10-garment run), and the RAG gates that need the 7B model.

## 11. Not done / limitations

* TabPFN could not run (licence token). TabICL substitutes as the in-context tabular foundation model and is reported as such.
* No real StitchingNet or real garment data: vision and stage-1/2 results are simulator behaviour.
* RealMLP not installed/evaluated. BO runs use 10 garments x 1 seed each (budget 12 initial + 6 iterations x q=2).
* Pipeline 03 uses 2 seeds per fold and 20 epochs; DANN-GP was removed (its gradient-penalty code differentiated w.r.t. a non-leaf tensor) and is not reported.
* Fusion evaluation subsets with images / both modalities are small (362 / 151 rows) and the corresponding CIs are wide.
* CQR seam-strength coverage is 0.88 (below the 0.90 target) and weak for jersey; CRC for fabric_damage is near-vacuous (93 % review).
