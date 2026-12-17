# SeamGuard-Omni | Master plan and continuation record

**17 December 2026 • Serial campaign authorized and launched • D:\mproject**

The user subsequently authorized serial training, checkpointing and live analysis. The pause instructions below and at the end describe the earlier snapshot. Read [the run guide](docs/CAMPAIGN_RUN.md) and [live coverage](artifacts/hypothesis_campaign/reports/coverage.md) before resuming. Check the active queue before launching another worker. No production promotion was requested.

> Instructions for the next Codex session
> Read this document first. Wait for explicit permission before running plans, testing hypotheses, inspecting or scoring checkpoints, refreshing results, installing dependencies, launching workers or changing the app. A handoff is documentation only. If the user authorizes just one step, stay within it. Keep every historical run and leave the serving models in place.

## Where we stopped

The project predicts garment defects before sewing, adds sensor and inspection evidence when available, suggests constrained changes and answers questions from manuals. A person decides what to do. No component should actuate a machine. The next decision is which comparisons deserve implementation. **No replacement has been selected.**

| Workstream | Last recorded state | First open question once authorized |
|---|---|---|
| Original app and benchmark | v1 preserved, v2 reported, six-view console | Which numbers and models are actually served by each UI path? |
| Larger sequential training | Vision, telemetry and tabular completed. Chatbot failed | Can the isolated checkpoints be reproduced and the adapter dependency repaired? |
| Real garment vision | Archive acquired and extracted, vendor splits present | Are labels, duplicates and fabric groups clean enough for an independent test? |
| New comparison campaign | 84 registered ideas across 13 sections. Registry snapshot has 76 not run, 5 blocked, 1 ready, 1 completed, 1 failed | Reconcile the separate retry before trusting totals |
| Causal and bandit workers | Causal runs completed. All three original bandits failed, all three retry statuses say completed | Verify records and matched budgets before comparing policies |
| Remaining workers | CPU/GPU training script and monitor exist. No generic runs directory in the saved campaign root at review | Establish whether any recoverable work exists elsewhere. Never infer a live worker from a status string |

This reconstructs the conversation available here, both visible Git commits (88e8920 initial project, 5aadad0 bundled inference assets), local plans, scripts, inventories and saved status reports. Deleted chats, unavailable prior messages and unsaved terminal output cannot be reconstructed. Historical numbers below are transcriptions from project records and earlier work. No new evaluation was performed for this document. The detailed inventory at the end is embedded so it travels with this file. Its links and weights still need the project or original sources.

## How the request evolved

1. Build a research-backed prevention system with a repeatable demonstration, evidence exports, honest baselines and uncertainty. Audit the simulator, evaluation, app and research claims. Preserve earlier results.
2. Search for much larger alternatives and actually train them sequentially in a visible terminal. Include garment vision, telemetry, tabular prediction and chatbot. The user selected the local garment research PDFs for experimental language adaptation.
3. Report the newest model and its score, then explain the entire project, the reason for each model and how each paper contributed. Keep the task-specific metrics separate.
4. Challenge every component, including preprocessing, losses, thresholds, retrieval and deployment. Consider literature beyond the original ten papers, replacement models, combinations with existing models, RNNs and RL. Keep references for reading before deciding.
5. Give every hypothesis adequate time, save the evidence even for failures and use independent testing and recording agents. Earlier roles included hypothesis_testing, hypothesis_recorder, causal_rl_tests, causal_repair, testing_resume and recording_resume. A usage interruption led to a resume request. These names are history, not active assignments.
6. Make the current model and training progress readable in a full-screen terminal. Make a portable handoff so a new Codex can continue without asking for the original prompt. The latest instruction pauses execution and checkpoint analysis.

## Evidence map

- [Original blueprint](SEAMGUARD_OMNI_PROJECT_BLUEPRINT.md) and `Garment Defect Prevention.pdf` describe intent. [Prior handoff](docs/HANDOFF.md), [ML changelog](docs/ML_CHANGELOG.md), [UI notes](docs/UI_NOTES.md) and [campaign contract](docs/HYPOTHESIS_CAMPAIGN.md) describe different snapshots. The v2 report predates real vision acquisition.
- [Campaign registry](artifacts/hypothesis_campaign/registry.json) and registry.csv contain planned work. [Results](artifacts/hypothesis_campaign/results.csv), summary.json and historical_baselines.json are derived records. campaign_state.json still says preparing resumed experiments. Preserve it as a snapshot. The initializer can overwrite inventory. Never use it as a resume command.
- [Initial causal and bandit status](artifacts/hypothesis_campaign/causal_rl/status.json), [retry status](artifacts/hypothesis_campaign/bandit_retry/status.json), [retry results](artifacts/hypothesis_campaign/bandit_retry/results.json) and [large run status](artifacts/large_models/run_20261210_03/status.json) distinguish attempts. Prefer dated per-run config, status and outputs over aggregate labels. No attempt should disappear when a retry succeeds.
- Presentation exports under `artifacts/presentation/` cover 01 architecture and VRAM/latency, 02 tabular comparisons and per-defect curves, 03 reliability and risk/coverage, 04 OOD, 05 domain shifts, 06 vision/telemetry, 07 causal/BO, 08 RAG and 09 summary. Preserve `artifacts/baseline_v1/presentation/`. Check plots and metric provenance before making slides.

## Papers and design decisions

The numbered files are local `Paper N.pdf` documents. The initial audit used abstracts and introductory material. These are design influences, not claims of exact reproductions or verified flaws in the original studies.

| PDF | Contribution and adaptation |
|---|---|
| 1 • Jung / StitchingNet | Stitch-image transfer learning and preprocessing. Compare a MobileNetV1-style reference to MobileNetV3 and use Grad-CAM to inspect image evidence. Motivate real fabric holdouts. |
| 2 • Wu | Bayesian manufacturing uncertainty and SHAP motivated probability calibration, review, novelty detection and explanation. MC dropout remained an alternative. |
| 3 • Carrilho | Fabric survey motivated separate classification, localization and unknown-anomaly tracks, including YOLOX-CATD as a possible reference. |
| 4 • Vincent | Contextual Bayesian optimization for carbon objectives inspired constrained sewing setup search over risk, cost and throughput. Retain GP with expected improvement as a simpler comparison. |
| 5 • Ferreira | Grayscale convolutional autoencoder and DSSIM reconstruction baseline for anomaly localization. Compare with feature-based methods. |
| 6 • Jayawardhana | Apparel root causes, rework and AQL, RF and XGBoost references. AQL here is a proxy, never certification. |
| 7 • Manzoor | Denim seam strength, thread Tex, SPI, GSM and CatBoost inspired process features, simulator relationships and strength regression. |
| 8 • Vranjes / Niggemann | Bobbin consumption and 1D CNN reference. Real Liersch 506 ASM measurements support the separate real telemetry benchmark. |
| 9 • Nielsen / Mikkelsen | Extrusion SHAP and counterfactuals adapted to grouped explanations, editable sewing settings and feasible recourse. |
| 10 • Wulf | Maintenance retrieval and generation motivated evidence citations, document versions, disagreement handling and abstention. |

The research documents also formed a separate language-model corpus. They cannot substitute for approved operator manuals, labeled factory examples or independent safety evaluation.

## What was built and why

### Data, splits and corrections

- Original phases ran from ingestion and leakage tests to proactive prediction, uncertainty and OOD, generalization, vision/telemetry/fusion, explanation and optimization, manual evidence gates, then Streamlit and presentation exports. Original public-data options included StitchingNet, ZJU-Leaper, MVTec, Lusitano, ASM and OEM/ISO SOP material. Only ASM contributed real measurements to the old benchmark.
- Stage 1 has 12,000 simulated process rows, 18 styles and six weaves, with noise and latent shifts. Inputs include speed, upper/bobbin tension, presser pressure, stitches per inch, needle size, point and wear, plies, thread Tex, weave, GSM, stretch, style, operation and humidity. Predict skipped stitch, open seam, fabric damage and uneven stitch, plus strength in newtons and AQL proxy.
- Keep `stage1_process.parquet` separate from `stage1_oracle.parquet`. Hidden probabilities and intervention truth are evaluation-only. Preserve synthetic flags, lot, time, group and availability information. `data/processed/stage1_splits.json` separates 9,600 development and 2,400 temporal rows by lot. Historical protocol used five folds, seeds 11/22/33, development-only Optuna and 400 group bootstrap resamples. Separate leave-style and leave-weave evaluations used six folds and difficulty settings 1, 0.7 and 0.45.
- v1 macro PR-AUC 0.161, oracle 0.208 and roughly 74% ambiguous triage triggered a redesign. The generator changed, so subtracting v1 from v2 would misstate improvement. Replace focal loss and learned log-variance weighting with BCE, quantiles and fixed weights. Correct OOD label leakage, separate oracle data, fix out-of-fold predictions and availability masks, decouple style and fabric holdouts, remove broken DANN-GP non-leaf gradient penalty and surface missing TabPFN access instead of silently substituting another model.

### Saved v2 evidence

| Section | Implementation, rationale and reported evidence | Remaining issue |
|---|---|---|
| Tabular | Average logits from CatBoost, LightGBM, engineered logistic regression and TabM (k=32, PLR). Combine tree interactions, physical features and a neural ensemble. Macro PR-AUC 0.428 [0.381, 0.473], prevalence 0.061. Feature oracle 0.443, latent oracle 0.481. Adding TabICL reported 0.431. TabICL 0.426, engineered LR 0.421, CatBoost 0.419, LightGBM 0.418, RF 0.376, TabM 0.351. | Simulator features share assumptions with labels. Obtain real lot records or designed experiments. Check installed TabICL version before treating v2 as new. TabPFN needed authorized access. RealMLP was pending. |
| Reliability | Venn-Abers probability bounds, risk-binned LAC sets, conformal risk control targeting FNR 0.30, CQR intervals. LAC coverage 0.917–0.951. Mean review 49%, damage 93% with 106 calibration positives. Nominal 90% strength coverage 0.880, jersey 0.758, AQL 0.891. | Add damage positives, weave-conditional CQR and hierarchical Mondrian comparison. Track interval width, set size, Brier, log loss, adaptive ECE, risk-coverage area and workload. |
| OOD and domain shifts | Label-free conditional VAE residuals, Mahalanobis and ECOD for process faults, kNN for unfamiliar context. AUROC 0.959, AP 0.701, FPR95 0.227. ERM, CORAL, MK-MMD and GroupDRO compared under shifts. Best reported LOGO gain 0.0035 versus fold SD 0.075. | Separate rare style from actual fault. Familiar-style false alarms 8.3% versus nominal 5%. DG used 20 epochs and two seeds per fold, about two hours. Keep separate from full Stage 1. |
| Telemetry | 4,400 simulated seams with bobbin, upper, motor and vibration. First ten readings establish baseline, training-only IQR scales. TCN, PatchTST and CNN PR-AUC 0.715/0.630/0.216. Real single-channel ASM has 3,436 normal and 206 anomalous seams, 86 readings each. Five random seeds give TCN 0.876 ± 0.025, PatchTST 0.874 ± 0.021, statistics LR 0.820, CNN 0.637. Contiguous block scores in that order 0.864/0.827/0.740/0.609. | Earlier single split TCN 0.886. Missing recording IDs allow neighbor leakage. Recover IDs, hold out whole recordings and separate prefix alarms from whole-seam results. |
| Vision | 1,800 simulated images, normal, skipped, broken, pinched and stain. MobileNetV3 F1 0.974 and AUROC 1.000 suggest an easy simulator. YOLO11s localization validation mAP50 0.905. Dinomaly with DINOv2-S/14, PatchCore and DSSIM AUROC 0.893/0.796/0.579. | Test normalization, small defects, YOLO11s + P2 and real masks. Validation mAP cannot be compared directly to the later YOLO11x test number. |
| Fusion | Out-of-fold offset logistic or neural gating adds evidence when present. On 1,000 simulated telemetry rows PR-AUC 0.402 to 0.499, paired difference 0.097 [0.052, 0.139]. Image subset 362, both 151. | Wide uncertainty for sparse subsets. Missing modalities must leave the original score unchanged and hidden inputs must have no influence. Console cards alone do not establish live fusion. |
| Explanation and recourse | Grouped SHAP explains associations. Spline DML for speed, needle hours, tension imbalance, SPI and foot pressure. Four of five directions agreed with simulator, weak overlap for three, especially foot pressure. Sparse recourse uses at most three edits, plausibility, OEM limits and upper risk. 29 cases reported 0.966 oracle validity. | Check trimming, sensitivity, support, needle replacement, actionability, failure rates and costs. Test SCM-aware DiCE. No causal recommendation outside support. |
| Optimization | BoTorch MixedSingleTaskGP and qLogNEHVI trade risk, cost and throughput with maximum head risk ≤0.15. Ten garments, one seed, 12 initial plus six batches of two. Regret 0.0116 versus Sobol 0.0217 and random 0.024. Reported 8/10 wins. | Increase garments and seeds, test infeasible sets, all bounds and hypervolume. Require zero OEM violations. Compare calibrated surrogate with legacy raw search. |
| Manual Copilot | PyMuPDF4LLM replaced planned Docling. BM25 lexical, BGE-M3 dense FAISS and ColPali v1.3 page retrieval, reciprocal rank fusion, BGE-reranker-v2-m3, Qwen2.5-7B bf16 and DeBERTa NLI. Check conflicts, entailment, numerical/OEM limits, revision and abstention. | Three synthetic one-page manuals, nine chunks, 46 checks (22 standard, eight each missing, superseded and OEM). 44/46, two false refusals, 16/16 hard abstentions, no stale answers, all eight superseded cases refused. Reported VRAM figures around 13.6/19.8 GB. Collect real manuals, reviewed questions and evidence spans. Original 14B-AWQ inference proposal is separate from QLoRA. |

### App, tests and file ownership

- [Streamlit entry](app/streamlit_app.py) uses [backend adapter](app/backend.py) and prefers [inference facade](src/service/inference.py) with legacy fallbacks. Mode 1 uses setup, Mode 2 adds telemetry, Mode 3 adds vision. Line Console shows four heads, uncertainty, OEM and OOD. What-If Lab compares changes with bounds and one-dimensional sweeps. Recourse Studio sends candidates to What-If and plots Pareto tradeoffs. Telemetry and Vision accepts examples/uploads, prefix traces, heatmaps and boxes. Manual Copilot shows gate progress, citations and refusal reasons. Model Ledger compares priors, benchmarks and ceilings.
- Keep the dark, orange-accent console with readable numbers, text alongside status colors, evidence labels, synthetic banners and human review. Keep per-layer failures visible. Preserve load_assets, predict_stage1, recourse, rag_answer, list_results, list_figures and get_style_catalog contracts. Legacy bounds based on member spread differ from Venn-Abers. Legacy temperature belongs on the mean logit.
- Outstanding UI work includes checking whether fusion is wired, replacing old constant ceilings and prevalence with v2 oracle and interval columns, plotting error bars, moving Pareto into the calibrated facade, screenshot-checking Recourse Studio and smoke-testing rag_answer directly. Historical app checks reported 35 tables, clean AppTest startup, roughly 50 s for Pareto and 30 s first Copilot load.
- Historical 19 passing tests cover CRC simulations, LAC, Venn-Abers, absent-modality identity and independence, BO feasible selection and empty hypervolume, grouped bootstrap, oracle isolation, numeric and stale-source gates, DML direction and YAML loss selection. Add dedicated bound tests and model-dependent RAG gates. No tests rerun for this handoff.
- Original rebuild map under `pipelines/` in order is 01_prepare_data, 02_train_tabular_uq, 02b_calibrate_uq_ood, 03_train_domain_gen, 04_train_vision, 05_train_telemetry, 05b_train_real_asm_telemetry, 06_train_fusion_causal_bo, 07_build_rag_index and 08_export_presentation_pack (all .py). Rebuilding can alter outputs. Preserve configs/base.yaml, SEAMGUARD_ROOT handling and relative paths.
- Serving inventory under `artifacts/checkpoints/` includes tabular_bundle.pkl, tabm_temporal.pt, telemetry_bundle.pkl, telemetry_tcn.pt, vision_stitchingnet.pt, yolo11s_seam/, dinomaly_uad.pt, fusion_stacker.pt, telemetry_fusion_head.pt, telemetry_fusion_norm.pkl and dml_edge_map.json. Presence alone says nothing about which path loads each file.

## Larger-model training history

The requested order was **vision → telemetry → tabular → chatbot**. Historical host reported Windows, Python 3.12, torch 2.11.0+cu128, Ultralytics 8.4.228 and RTX PRO 4500 Blackwell with 32,623 MiB. Qwen3-32B was explored for resources only. [Isolated runner](pipelines/09_train_large_models.py) and [original watcher](pipelines/watch_training.ps1) are separate from the hypothesis campaign.

- Under `artifacts/large_models/`, run_20261210_01 encountered blocked GitHub download attempts. Telemetry continued for eight epochs before interruption. Official yolo11x.pt was obtained and stop-on-failure behavior addressed.
- run_20261210_02 wrote to an unintended relative runs/detect location. Interrupted and corrected output to an absolute path. Preserve partial files separately.
- **run_20261210_03** is the reference attempt. The following paths are relative to it. The app was not switched to these models.

| Model and reason | Saved evidence | Limit or pending work |
|---|---|---|
| YOLO11x, about 56.9M parameters for higher detector capacity | vision/yolo11x/weights/best.pt and last.pt, vision/metrics.json and split.json. 40 epochs, 640 px, batch 4. Synthetic 1,167/271/362 images, 69 test objects. Precision 0.3271, recall 0.8456, mAP50 0.6109, mAP50–95 0.2709. Four AP50 values 0.696/0.832/0.641/0.274, reported 7.9 ms. | Verify class order and matched test splits before comparing size. Inspect false alarms and smallest defects later. |
| PatchTST width 512, eight layers, 16,839,697 parameters for temporal patches | telemetry/best.pt, history.json and metrics.json. Real ASM normal + anomaly counts 2,748+60 / 344+46 / 344+100. 60 epoch ceiling, patience 12. PR-AUC 0.82143, ROC-AUC 0.85837. | Reuse exact held-out IDs for paired comparisons. Recording-level confirmation still needed. |
| TabM 2,473,464 parameters, hidden widths 1024/1024/512/256, PLR 32 | tabular/best.pt, split.json and metrics.json. Best epoch 13, validation figure 0.178716. Test macro PR-AUC 0.331696. Skipped 0.55157, open 0.08970, damage 0.27869, uneven 0.40683. | Verify validation metric definition. Compare separate heads, losses and calibration. |
| Qwen2.5-14B-Instruct QLoRA for experimental PDF adaptation | chatbot/corpus.json. Train papers 1–7 and 10 (230 chunks), validation paper 8 (22), test paper 9 (50). Length 512, NF4 4-bit, bf16, rank 16, alpha 32, dropout 0.05, two epochs, batch 1, accumulation 8, LR 5e-5. | Liger kernel path failed on missing Triton. No successful adapter or accuracy recorded. Resolve compatible dependencies or disable optional kernel in isolation, then compare base/adapted loss and perplexity, grounding and refusals separately. |

AP and PR-AUC summarize precision and recall across thresholds. mAP additionally depends on localization overlap. A language loss, a gate-suite pass count and a calibrated risk score answer different questions. There is no single project accuracy.

## Latest campaign and recovery details

1. **Real images.** [Source project](https://github.com/hyungjungkim/StitchingNet-Seg) and [local provenance](data/raw/vision/stitchingnet_seg/source.json). Figshare article 31222708, file 71541556, 479,011,280 bytes, recorded MD5 `4a72707e58069a793ebd85287c4e81e9`. Archive, dataset/, coco_annotations/ and splits/ exist. Recorded 10,836 images at 224 px, split 6,501/2,167/2,168. Eleven fabrics A–K, normal plus skipped, broken, pinched, crooked, sagging, stain and overlapped. Reconcile folder IDs 0,1,2,3,4,5,7,10 with COCO categories 1–7 and background. Check train/val/test text lists against COCO files, missing masks, boxes, exact and near duplicates, source groups and fabric leakage. Preserve source split and add leave-one-fabric-out evaluation.
2. **Causal worker.** [Runner](pipelines/campaign_causal_rl.py) used seeds 101, 202, 303 and 12,000 fresh synthetic contexts per world. LinearDML spline and CausalForestDML spline covered speed, hours, imbalance, SPI and foot. Preserve causal_metrics.csv, paired JSON, prediction Parquet, models, generator metadata and evaluation-only oracle. Compare effect error, directions, overlap, uncertainty and heterogeneity only after permission.
3. **Bandit recovery.** Original read-only array error during eligibility masking left bandit_error.txt. Separate bandit_retry/ contains completed 101, 202 and 303 status records, config, results, training feedback, learning curves, preprocessing, policy weights, protocol, metrics and held-out predictions. The retry compares frozen greedy LinUCB, no change, uniform random, HGB learned from random logged rewards, observational HGB finite-action search and an oracle upper bound over 12 actions. Audit eligibility, equal feedback, untouched contexts, reward, regret, defect risk, invalid actions, no-change frequency and lot-bootstrap intervals. Check that the summarizer actually recognizes retry directories before updating stale records. Oracle stays evaluation-only. No ranking yet.
4. **Sequence research.** RNN, GRU and LSTM can consume causal prefixes. Compare against TCN, PatchTST, MultiRocket and statistics on identical seams. Measure delay, false alarms per seam, recall at fixed workload and range metrics such as VUS-PR where labels support them. TS2Vec and MOMENT are representation options. Chronos-2 needs appropriate streams. LinUCB is a one-step contextual bandit. CQL/offline RL needs logged episodes and support. PPO or SAC would require validated transitions, delayed wear and quality effects, constraints and realistic rewards. No fabricated episodes or live exploration.
5. **Prepared worker.** [Tabular and telemetry script](pipelines/campaign_tabular_telemetry.py) defines CPU, GPU and postprocess stages. CPU lists LR_raw, LR_eng, CatBoost, LightGBM, ExtraTrees, EBM, RealMLP, regression, StatsLR and MultiRocket. GPU lists TCN, PatchTST, RNN, GRU and LSTM. Defaults include seeds 11/22/33 and maximum 100 epochs. Read control flow first. CPU also invokes regression and telemetry, and postprocessing is called per seed even for other stages. A model filter alone may not isolate work.
6. **Terminal.** [Monitor](scripts/campaign_monitor.py) and [maximized launcher](scripts/open_campaign_monitor.ps1) display saved progress. Prior design requested one clear active model, phase, seed, epoch, loss, validation metric, elapsed time, GPU and completion or failure. Refresh about every second and GPU about every eight seconds, warning after 180 seconds stale. A monitor cannot start training. Historical Streamlit PID 22400 once occupied about 26,881 MiB, later usage fell to around 762 MiB. Recheck live ownership when authorized. Never terminate a process by old PID. Preserve the user's full-screen terminal and avoid interleaved logs.

## Checklist for the next authorized session

This is a suggested dependency order, subject to the user's next instruction. Checkboxes are open tasks.

- [ ] Confirm scope. For analysis only, preserve read-only access. Inventory environment versions in .venv, .venv_campaign and .venv_hypothesis, GPU headroom, active processes, storage and partial runs. Preserve source checksums, code revision, configuration and raw logs. Establish which environment actually ran each job.
- [ ] Have a testing agent own execution and an independent recorder own the ledger. Reconcile original attempts, retries and partial results by run path, seed and split. Review [summarizer](scripts/summarize_hypothesis_campaign.py) and its --check behavior before any write. Check for duplicated trials and missing retry ingestion. Do not regenerate the registry.
- [ ] For checkpoint review, map every artifact to architecture, class order, normalization, threshold, split and training config. Verify hashes and trusted origins before loading. Compare saved predictions with reproducible inference on the same IDs, distinguish best from last and distinguish serving from experimental checkpoints. Recover optimizer, scheduler, epoch and RNG state only if present. Otherwise label a fresh attempt explicitly.
- [ ] Freeze group and time splits, preprocessing, tuning trials, early stopping, calibration partitions and acceptance criteria. Reused tests are exploratory. Obtain a fresh confirmatory holdout. Resolve data rights, package support and tokens before scheduling blocked work.
- [ ] If training is authorized, preserve the requested visible sequence of vision, telemetry, tabular and chatbot unless the user changes it. Avoid competing GPU jobs. Run matched baselines before blends. Allow roughly three grouped development folds where feasible, at least three matched seeds, neural caps near 100 epochs with a meaningful warm-up (about 20 epochs) and patience 15, and 50–100 vision epochs where appropriate. Follow per-hypothesis budgets below. Log convergence or interruption and resume only missing work.
- [ ] Fit each ensemble on aligned out-of-fold predictions only. Compare equal averaging with regularized per-head weights that can drop weak members. Test old tabular ensemble plus RealMLP or TabICLv2, TCN plus MultiRocket or statistics, YOLO plus RF-DETR weighted boxes, known-defect classifier plus separate unknown alarm, and gated stacking with modality dropout. For retrieval, ablate lexical, dense, page and reranker stages separately. Compare each combination to its strongest single member and existing pipeline at matched cost.
- [ ] Retain paired predictions, confidence intervals, subgroup and rare-class results, calibration, threshold tradeoffs, latency, peak memory and failure examples. For RAG separate retrieval recall, citation support, answer correctness, units, conflicts and correct refusals. For real vision report class AP, IoU/Dice where masks exist, image and pixel anomaly scores and performance by fabric. For regression report errors and interval coverage. Never treat a smoke test as quality evidence.
- [ ] Per trial preserve runs/<trial>/progress.json and result.json under the campaign root, plus config, split IDs, raw predictions, environment, curves, checkpoint references, logs and error trace. Record hypothesis_id, model, status, seed, split_id, is_synthetic, metrics, artifacts, limitations and comparison_complete. Failed trials have an error, no fabricated score. Mark comparison complete only when the declared budget is satisfied.
- [ ] Prepare a keep, replace, ensemble, defer or reject recommendation for each section with evidence, costs, caveats and rollback path. Require separate review before promotion. Update the UI, tests, ledger and exports only if approved.

### Reference commands for later use only

These examples display the console, display the monitor or check the index. None is a training command. Leave them idle until authorized.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
.\scripts\open_campaign_monitor.ps1
.\.venv\Scripts\python.exe scripts\summarize_hypothesis_campaign.py --check
```

## Full registered experiment inventory

The 84 entries below retain the registry wording for the candidate, comparison, rationale, required data, protocol, budget and source. Shared protocols and budgets appear once per section where identical. Source pointers were carried forward from the registry without a new web review. Status is the **saved registry label**. A ready dataset still needs auditing. Completed means a comparison was recorded, never automatic promotion. A historical baseline can exist while a new matched experiment is marked not_run.

**Shared decision rule** — Compare against the strongest matched baseline using paired uncertainty and subgroup metrics; retain only practically meaningful improvements with acceptable calibration/runtime. Exploratory synthetic results never justify factory deployment.

### 1. DATA (3)

- **Protocol** — Compare training-only transformations on identical grouped development folds; evaluate on real held-out data before any factory claim.
- **Budget** — Three seeded comparisons after dataset availability; identical downstream model budgets; no synthetic-only promotion.

#### `DATA_REAL_VISION` — StitchingNet-Seg real data

- **ready** · Baseline — Synthetic garment images
- **Why** — Measure real sewing localization instead of simulator recognition
- **Needs** — Real dataset, provenance and permitted use
- **Reading** — <https://github.com/hyungjungkim/StitchingNet-Seg>

#### `DATA_TABDDPM` — TabDDPM augmentation

- **blocked** · Baseline — Handwritten synthetic tabular generator
- **Why** — Test learned joint distributions once real records exist
- **Needs** — Real process records and untouched real evaluation set
- **Blocker** — No real tabular process dataset is currently present; training on the handwritten simulator cannot validate real-data augmentation.
- **Reading** — <https://arxiv.org/abs/2209.15421>

#### `DATA_DRAEM_AUG` — DRAEM-style anomaly synthesis

- **not_run** · Baseline — Handwritten image defect augmentation
- **Why** — Compare training-only augmentation from normal textures
- **Needs** — Normal fabric images and real defect evaluation
- **Reading** — <https://arxiv.org/abs/2108.07610>

### 2. TABULAR (14)

- **Protocol** — Lot-grouped development CV; preprocessing inside folds; inner early stopping/calibration only; per-defect PR-AUC/log loss/Brier and group-bootstrap paired differences. Existing final test is historical, not fresh confirmatory evidence.
- **Budget** — Target 3 seeds x 3 grouped folds; equal tuning trials. Neural fits up to 100 epochs with >=15-epoch patience; resume/checkpoint long runs; final execution config is authoritative.

#### `TAB_FEATURE_ABLATION` — Raw vs engineered vs both

- **not_run** · Baseline — Engineered numerical features
- **Why** — Separate shared simulator assumptions from useful representations
- **Needs** — stage1_process.parquet, grouped splits
- **Reading** — `src/tabular/features.py`

#### `TAB_REFERENCE_FTTRANSFORMER` — Official FT-Transformer

- **not_run** · Baseline — Custom FT-Transformer
- **Why** — Separate implementation differences from architecture effects
- **Needs** — Stage-1 data, reference dependency
- **Reading** — <https://arxiv.org/abs/2106.11959>

#### `TAB_REFERENCE_TABM` — Official TabM

- **not_run** · Baseline — Custom TabM
- **Why** — Check published reference before widening a custom model
- **Needs** — Stage-1 data, reference dependency
- **Reading** — <https://github.com/yandex-research/tabm>

#### `TAB_BASELINES` — Recomputed CatBoost, LightGBM, LR, TabM

- **not_run** · Baseline — Historical production ensemble
- **Why** — Establish matched campaign baseline
- **Needs** — Stage-1 data and grouped splits
- **Reading** — `src/tabular/zoo.py`

#### `TAB_REALMLP` — RealMLP

- **not_run** · Baseline — Current tabular ensemble and components
- **Why** — Different neural inductive bias with strong defaults
- **Needs** — Stage-1 data and pytabkit
- **Reading** — <https://arxiv.org/abs/2407.04491>

#### `TAB_TABICLV2` — TabICLv2

- **not_run** · Baseline — Existing TabICL benchmark
- **Why** — Compare pretrained in-context tabular learning
- **Needs** — Stage-1 data and exact v2 checkpoint
- **Reading** — <https://arxiv.org/abs/2602.11139>

#### `TAB_TABPFN35` — TabPFN-3.5

- **not_run** · Baseline — Current tree/neural ensemble
- **Why** — Test newer foundation-model claims locally
- **Needs** — Checkpoint access and applicable license, Stage-1 data
- **Reading** — <https://storage.googleapis.com/prior-labs-tabpfn-public/reports/tabpfn-v3.5-report.pdf>

#### `TAB_EBM` — Explainable Boosting Machine

- **not_run** · Baseline — LR and boosted trees
- **Why** — Interpretable additive effects and selected interactions
- **Needs** — Stage-1 data and interpret package
- **Reading** — <https://interpret.ml/docs/ebm.html>

#### `TAB_ENSEMBLE_REALMLP` — Add RealMLP via regularized OOF stacking

- **not_run** · Baseline — Current calibrated ensemble
- **Why** — Test complementary errors, allow zero weights
- **Needs** — Out-of-fold matched member predictions
- **Reading** — <https://arxiv.org/abs/2407.04491>

#### `TAB_ENSEMBLE_TABICLV2` — Add TabICLv2 via regularized OOF stacking

- **not_run** · Baseline — Current calibrated ensemble
- **Why** — Test additional information beyond current members
- **Needs** — Out-of-fold matched member predictions
- **Reading** — <https://arxiv.org/abs/2602.11139>

#### `LOSS_SEPARATE_TASKS` — Separate classification/regression networks

- **not_run** · Baseline — Shared multitask network
- **Why** — Test negative transfer before adding complexity
- **Needs** — Stage-1 targets and matched budget
- **Reading** — `src/tabular/train_nn.py`

#### `LOSS_PCGRAD` — PCGrad

- **not_run** · Baseline — Fixed-weight multitask loss
- **Why** — Reduce conflicting task gradients
- **Needs** — Stage-1 targets, gradient diagnostics
- **Reading** — <https://arxiv.org/abs/2001.06782>

#### `LOSS_ASYMMETRIC` — Asymmetric multilabel loss

- **not_run** · Baseline — Binary cross entropy
- **Why** — Test rare-label recall without sacrificing calibration
- **Needs** — Stage-1 labels and held-out calibration
- **Reading** — <https://openaccess.thecvf.com/content/ICCV2021/papers/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.pdf>

#### `DG_SWAD` — SWAD

- **not_run** · Baseline — ERM, CORAL, MMD, GroupDRO
- **Why** — Compare flat-minimum averaging to tuned ERM
- **Needs** — Held-out fabric/style groups
- **Reading** — <https://arxiv.org/abs/2102.08604>

### 3. REGRESSION (3)

- **Protocol** — Lot-grouped development CV; train-fold preprocessing; MAE/RMSE and distribution/interval metrics; coverage and width by fabric; separate calibration data.
- **Budget** — Target 3 seeds x 3 grouped folds; equal tuning trials and validation selection; evaluate all interval groups.

#### `TAB_NGBOOST` — NGBoost

- **not_run** · Baseline — TabM continuous heads
- **Why** — Predict full conditional outcome distributions
- **Needs** — Continuous Stage-1 targets and grouped splits
- **Reading** — <https://proceedings.mlr.press/v119/duan20a.html>

#### `REG_TABICLV2` — TabICLv2 regressor

- **not_run** · Baseline — TabM continuous heads
- **Why** — Test pretrained regression separately from classification
- **Needs** — Continuous targets and regression checkpoint
- **Reading** — <https://arxiv.org/abs/2602.11139>

#### `REG_QUANTILE_TREES` — Quantile trees plus CQR

- **not_run** · Baseline — TabM quantiles plus CQR
- **Why** — Test interval width and subgroup coverage
- **Needs** — Continuous targets, independent calibration lots
- **Reading** — `src/uncertainty/conformal.py`

### 4. RELIABILITY (7)

- **Protocol** — Fit scores/calibrators on training/calibration partitions only; evaluate held-out classes/styles/time; report coverage, review burden, recall and false alarms by group.
- **Budget** — All available development folds; bootstrap intervals; at least three temporal windows where online labels exist.

#### `CAL_BETA` — Beta calibration

- **not_run** · Baseline — Venn-Abers, Platt, isotonic
- **Why** — Improve probability reliability if baseline is misspecified
- **Needs** — OOF or separate calibration predictions
- **Reading** — <https://proceedings.mlr.press/v54/kull17a.html>

#### `CAL_ADAPTIVE_CONFORMAL` — Adaptive conformal inference

- **not_run** · Baseline — Fixed conformal calibration
- **Why** — Track changing error rates with online labels
- **Needs** — Time-ordered predictions and delayed labels
- **Reading** — <https://arxiv.org/abs/2106.00170>

#### `CAL_RISK_POLICY` — Retuned risk-control operating policies

- **not_run** · Baseline — Existing review thresholds
- **Why** — Trade missed defects against review workload
- **Needs** — Calibration/development labels
- **Reading** — <https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html>

#### `OOD_IMAGE_KNN` — Deep nearest-neighbor OOD

- **not_run** · Baseline — No dedicated image OOD comparison
- **Why** — Detect unfamiliar visual representations
- **Needs** — Held-out fabrics/defects and train-only embeddings
- **Reading** — <https://proceedings.mlr.press/v162/sun22d.html>

#### `OOD_IMAGE_REACT` — ReAct

- **not_run** · Baseline — Raw neural confidence
- **Why** — Reduce overconfidence on unfamiliar images
- **Needs** — Neural activations and held-out OOD images
- **Reading** — <https://arxiv.org/abs/2111.12797>

#### `OOD_TABULAR_BASELINES` — Isolation and distance baselines

- **not_run** · Baseline — Conditional CVAE/residual/ECOD
- **Why** — Test whether complexity improves contextual OOD detection
- **Needs** — Held-out styles and process anomalies
- **Reading** — `src/uncertainty/process_ood.py`

#### `DRIFT_ADWIN` — ADWIN

- **not_run** · Baseline — Static monitored scores
- **Why** — Detect change in error or input streams
- **Needs** — Ordered deployment-like stream and labels
- **Reading** — <https://epubs.siam.org/doi/10.1137/1.9781611972771.42>

### 5. TELEMETRY (13)

- **Protocol** — Contiguous within-class ASM blocks and matched seed repeats; train-only normalization; PR-AUC/ROC-AUC and recall at fixed false-alarm rates; recording-level generalization remains unverified without recording IDs.
- **Budget** — Target 3 matched seeds; neural fits up to 100 epochs, >=15-epoch early-stop patience; no one-epoch quality claims; report full loss curves and selected epoch.

#### `TEL_TCN` — Matched retrained causal TCN

- **not_run** · Baseline — Historical TCN results
- **Why** — Fair campaign baseline
- **Needs** — ASM normal/anomalous npy files
- **Reading** — `src/telemetry/models_ts.py`

#### `TEL_PATCHTST` — Matched small and large PatchTST

- **not_run** · Baseline — Historical PatchTST results
- **Why** — Test whether scale changes generalization
- **Needs** — ASM normal/anomalous npy files
- **Reading** — <https://github.com/yuqinie98/PatchTST>

#### `TEL_MULTIROCKET` — MultiRocket

- **not_run** · Baseline — TCN and PatchTST
- **Why** — Strong inexpensive complete-sequence classifier
- **Needs** — ASM sequences and linear classifier calibration
- **Reading** — <https://github.com/ChangWeiTan/MultiRocket>

#### `TEL_TS2VEC` — TS2Vec encoder plus classifier

- **not_run** · Baseline — Supervised telemetry training
- **Why** — Use unlabeled representation learning
- **Needs** — Training-only sequences, labels for head
- **Reading** — <https://arxiv.org/abs/2106.10466>

#### `TEL_MOMENT` — MOMENT frozen features plus head

- **not_run** · Baseline — Task-trained networks
- **Why** — Test pretrained time-series representations
- **Needs** — Exact pretrained checkpoint and ASM sequences
- **Reading** — <https://proceedings.mlr.press/v235/goswami24a.html>

#### `TEL_CHRONOS2` — Chronos-2 forecast residual alarms

- **blocked** · Baseline — Short-seam classifier
- **Why** — Explore longer continuous forecasting use case
- **Needs** — Long continuous labeled streams with covariates
- **Blocker** — Current ASM arrays are isolated 86-measurement seams, not continuous forecasting streams with covariates.
- **Reading** — <https://arxiv.org/abs/2510.15821>

#### `TEL_SUMMARY_STATS` — Summary-statistics LR/tree classifier

- **not_run** · Baseline — Waveform neural models
- **Why** — Check low-complexity predictive signal
- **Needs** — ASM sequences, train-only features
- **Reading** — `pipelines/05b_train_real_asm_telemetry.py`

#### `TEL_ENSEMBLE_MULTIROCKET` — TCN plus MultiRocket stacking

- **not_run** · Baseline — Strongest single telemetry model
- **Why** — Combine waveform learned and fixed-kernel features
- **Needs** — OOF telemetry predictions
- **Reading** — <https://github.com/ChangWeiTan/MultiRocket>

#### `TEL_ENSEMBLE_STATS` — Neural plus summary-statistics stacking

- **not_run** · Baseline — Strongest single telemetry model
- **Why** — Test complementary global and local signal
- **Needs** — OOF telemetry predictions
- **Reading** — `src/telemetry/models_ts.py`

#### `TEL_PREFIX_ALARMS` — Prefix-only training and evaluation

- **not_run** · Baseline — Whole-seam classification
- **Why** — Measure actionable detection delay without future access
- **Needs** — Prefix labels or conservative seam-level evaluation definition
- **Reading** — `src/telemetry/preprocessing.py`

#### `TEL_RNN` — Vanilla causal RNN

- **not_run** · Baseline — TCN and PatchTST
- **Why** — User-requested recurrent baseline
- **Needs** — ASM sequences, same splits and normalization
- **Reading** — <https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf>

#### `TEL_GRU` — GRU

- **not_run** · Baseline — TCN and PatchTST
- **Why** — Test gated recurrence on short small-data sequences
- **Needs** — ASM sequences, same splits and normalization
- **Reading** — <https://arxiv.org/abs/1406.1078>

#### `TEL_LSTM` — LSTM

- **not_run** · Baseline — TCN and PatchTST
- **Why** — Test memory gating against convolutions/attention
- **Needs** — ASM sequences, same splits and normalization
- **Reading** — <https://www.bioinf.jku.at/publications/older/2604.pdf>

### 6. VISION (7)

- **Protocol** — Lot/fabric/recording-grouped image splits; matched resolution and tuning budget; mAP50-95/per-class AP or macro-F1, latency, memory; separate real and synthetic results.
- **Budget** — Matched 50-100 epoch ceilings with >=15-epoch patience, 3 seeds for finalists; validate convergence before concluding. Actual batch/resolution fixed per comparison.

#### `VIS_CONVNEXT` — ConvNeXt V2

- **not_run** · Baseline — MobileNetV3 classifier
- **Why** — Test stronger visual transfer representation
- **Needs** — Images/class labels and pretrained checkpoint
- **Reading** — <https://arxiv.org/abs/2301.00808>

#### `VIS_DINOV3_CLASSIFIER` — Frozen DINOv3 plus small classifier

- **not_run** · Baseline — MobileNetV3 classifier
- **Why** — Test feature quality with limited training labels
- **Needs** — Images/class labels and exact checkpoint
- **Reading** — <https://github.com/facebookresearch/dinov3>

#### `VIS_RFDETR` — RF-DETR

- **not_run** · Baseline — YOLO11s and YOLO11x
- **Why** — Test different localization architecture
- **Needs** — Images/boxes and pretrained weights
- **Reading** — <https://arxiv.org/abs/2511.09554>

#### `VIS_DEIM_DFINE` — D-FINE with DEIM

- **not_run** · Baseline — YOLO11s and YOLO11x
- **Why** — Test localization and convergence alternatives
- **Needs** — Images/boxes, official training code and weights
- **Reading** — <https://arxiv.org/abs/2412.04234>

#### `VIS_SAHI` — SAHI tiled detection

- **not_run** · Baseline — Whole-image resized YOLO
- **Why** — Preserve fine detail in tiny defects
- **Needs** — Native high-resolution images/boxes
- **Reading** — <https://arxiv.org/abs/2202.06934>

#### `VIS_MASK2FORMER` — Mask2Former

- **not_run** · Baseline — Boxes and anomaly heatmaps
- **Why** — Learn true pixel boundaries
- **Needs** — Real pixel masks and pretrained weights
- **Reading** — <https://arxiv.org/abs/2112.01527>

#### `VIS_WBF` — YOLO plus RF-DETR WBF

- **not_run** · Baseline — Strongest individual detector
- **Why** — Combine complementary box predictions
- **Needs** — Aligned class labels and validation predictions from both
- **Reading** — <https://arxiv.org/abs/1910.13302>

### 7. ANOMALY (5)

- **Protocol** — Fit on normal training images only; threshold on validation; image PR-AUC, pixel metrics, false-positive regions and latency; held-out fabrics and defect categories.
- **Budget** — At least 3 sampled normal-reference sets/seeds; method-specific convergence, equal labeled-data access; calibrated operating-point comparison.

#### `AD_EFFICIENTAD` — EfficientAD

- **not_run** · Baseline — Dinomaly/PatchCore/DSSIM-AE
- **Why** — Compare industrial accuracy-latency tradeoff
- **Needs** — Normal training images and defect evaluation
- **Reading** — <https://arxiv.org/abs/2303.14535>

#### `AD_ANOMALYDINO` — Official AnomalyDINO

- **not_run** · Baseline — Custom DINOv2 PatchCore
- **Why** — Test reference few-shot memory-bank approach
- **Needs** — Normal reference images and pretrained DINOv2
- **Reading** — <https://arxiv.org/abs/2405.14529>

#### `AD_DRAEM` — DRAEM

- **not_run** · Baseline — DSSIM autoencoder
- **Why** — Compare discriminative anomaly localization
- **Needs** — Normal training textures and defect evaluation
- **Reading** — <https://arxiv.org/abs/2108.07610>

#### `AD_DINOV3` — AD-DINOv3

- **not_run** · Baseline — DINOv2-based detectors
- **Why** — Explore newer anomaly-aware visual features
- **Needs** — Exact checkpoint/code and held-out defects
- **Reading** — <https://arxiv.org/abs/2509.14084>

#### `AD_KNOWN_UNKNOWN_FUSION` — YOLO plus calibrated anomaly detector

- **not_run** · Baseline — Named-defect detector only
- **Why** — Cover unknown suspicious regions separately
- **Needs** — Validation labels and independent anomaly scores
- **Reading** — `src/vision/surface_uad.py`

### 8. FUSION (4)

- **Protocol** — Train branch predictions out-of-fold; fit fusion only on development predictions; report each modality-availability group and artificial missingness separately; preserve temporal stage boundary.
- **Budget** — At least 3 seed/fold runs with identical branch predictions and modality masks; compare strongest individual member.

#### `FUSION_STACKING` — Regularized stacking of new branches

- **not_run** · Baseline — OffsetLogitFusion
- **Why** — Measure information gained from improved branches
- **Needs** — Matched OOF branch outputs and availability masks
- **Reading** — `src/fusion/stage_gated_stacker.py`

#### `FUSION_DROPOUT` — Gated fusion with modality dropout

- **not_run** · Baseline — Existing neural gate
- **Why** — Robustness to missing/noisy inputs
- **Needs** — Paired multimodal data and masks
- **Reading** — <https://www.sciencedirect.com/science/article/pii/S1566253517308242>

#### `FUSION_EMBRACENET` — EmbraceNet

- **not_run** · Baseline — Existing offset and neural gates
- **Why** — Alternative missing-modality fusion
- **Needs** — Paired multimodal development data
- **Reading** — <https://www.sciencedirect.com/science/article/pii/S1566253517308242>

#### `FUSION_TRANSFORMER` — Cross-modal transformer

- **blocked** · Baseline — Small late-fusion gate
- **Why** — Learn richer interactions if paired data suffices
- **Needs** — Substantially more real paired data
- **Blocker** — Insufficient real paired tabular/telemetry/image records for a meaningful large-fusion-model comparison.
- **Reading** — `src/fusion/modalities.py`

### 9. CAUSAL (5)

- **Protocol** — Same estimand and adjustment set, cross-fitting and overlap diagnostics; evaluate against simulator do-effects only when explicitly labeled synthetic; real claims require intervention/identification evidence.
- **Budget** — At least 3 seeds and several synthetic worlds/held-out groups; uncertainty and overlap checks, not a single estimate.

#### `XAI_ALE` — Accumulated Local Effects

- **not_run** · Baseline — Independent parameter sweeps
- **Why** — Reduce extrapolation in correlated-feature explanations
- **Needs** — Fitted model and grouped development covariates
- **Reading** — <https://academic.oup.com/jrsssb/article/82/4/1059/7056085>

#### `CAUSAL_FOREST` — CausalForestDML

- **completed** · Baseline — Linear/spline Double ML
- **Why** — Model heterogeneous treatment effects
- **Needs** — Measured confounders, overlap, synthetic oracle for audit
- **Reading** — <https://arxiv.org/abs/1610.01271>

#### `RECOURSE_SCM` — SCM intervention recourse

- **not_run** · Baseline — Constrained predictive candidate search
- **Why** — Respect downstream consequences of setting changes
- **Needs** — Specified defensible structural causal model
- **Reading** — <https://arxiv.org/abs/2002.06278>

#### `RECOURSE_PROBABILISTIC` — Probabilistic causal recourse

- **not_run** · Baseline — Point-estimate recourse
- **Why** — Test robustness to uncertain mechanisms
- **Needs** — Causal model uncertainty and validated interventions
- **Reading** — <https://arxiv.org/abs/2006.06831>

#### `RECOURSE_MODEL_ROBUST` — Cross-model robust acceptance

- **not_run** · Baseline — Single scorer candidate acceptance
- **Why** — Reject changes that depend on one fragile predictor
- **Needs** — Matched calibrated model ensemble
- **Reading** — `src/optimization/recourse.py`

### 10. OPTIMIZATION (4)

- **Protocol** — Matched initial points and objective-evaluation budgets across methods; repeated seeds; feasible objective regret/hypervolume and bound violations; never apply machine settings.
- **Budget** — At least 3 seeds on matched >=10 contexts; equal evaluations per method; increase contexts before strong selection claims.

#### `BO_SCBO` — SCBO

- **not_run** · Baseline — Mixed GP plus qLogNEHVI
- **Why** — Test constrained trust-region optimization
- **Needs** — Same bounded simulator objective
- **Reading** — <https://proceedings.mlr.press/v130/eriksson21a.html>

#### `BO_SAASBO` — SAASBO

- **not_run** · Baseline — Mixed GP plus qLogNEHVI
- **Why** — Useful if many controls but few active dimensions
- **Needs** — High-dimensional justified control space
- **Reading** — <https://proceedings.mlr.press/v161/eriksson21a.html>

#### `BO_SMAC3` — SMAC3

- **not_run** · Baseline — Mixed GP or Optuna
- **Why** — Test mixed conditional configuration search
- **Needs** — Same objective and evaluation budget
- **Reading** — <https://arxiv.org/abs/2109.09831>

#### `BO_CALIBRATED_SURROGATE` — Calibrated uncertainty-aware surrogate

- **not_run** · Baseline — Legacy/raw score optimizer path
- **Why** — Test whether surrogate quality limits search
- **Needs** — Calibrated scorer and identical candidate budgets
- **Reading** — `src/optimization/botorch_opt.py`

### 11. RAG (12)

- **Protocol** — Document-disjoint development/evaluation questions with reviewed answers and support pages; isolate each component; report retrieval recall, supported claims, numerical correctness, abstention and latency.
- **Budget** — Full reviewed suite for every component; fixed evidence/candidate sets when isolating generation/reranking; repeat stochastic generation if enabled.

#### `RAG_MINERU` — MinerU2.5

- **not_run** · Baseline — PyMuPDF/pymupdf4llm
- **Why** — Improve complex tables/layout parsing
- **Needs** — Representative manuals with extraction ground truth
- **Reading** — <https://arxiv.org/abs/2509.22186>

#### `RAG_STRUCTURED_CHUNKS` — Structure-aware chunks with units and headers

- **not_run** · Baseline — Existing page/section chunks
- **Why** — Retrieve complete applicable evidence
- **Needs** — Manuals and reviewed support spans
- **Reading** — `src/rag/ingest.py`

#### `RAG_QWEN_EMBED` — Qwen3-Embedding 0.6B/4B

- **not_run** · Baseline — BGE-M3
- **Why** — Compare evidence retrieval quality
- **Needs** — Manual question/support-page suite, exact weights
- **Reading** — <https://qwenlm.github.io/blog/qwen3-embedding/>

#### `RAG_HYBRID` — BM25 plus new dense plus visual rank fusion

- **not_run** · Baseline — BM25 plus BGE-M3
- **Why** — Retain exact IDs while adding semantic/visual coverage
- **Needs** — Same corpus and judged retrieval queries
- **Reading** — `src/rag/retriever.py`

#### `RAG_COLQWEN` — ColQwen2.5

- **not_run** · Baseline — ColPali
- **Why** — Test visual pages and tables
- **Needs** — Diagram/table questions and weights
- **Reading** — <https://huggingface.co/vidore/colqwen2.5-v0.2>

#### `RAG_QWEN_RERANK` — Qwen3-Reranker 0.6B/4B

- **not_run** · Baseline — BGE-reranker-v2-m3
- **Why** — Improve support-passage ordering
- **Needs** — Fixed candidate sets and relevant-page labels
- **Reading** — <https://qwenlm.github.io/blog/qwen3-embedding/>

#### `RAG_QWEN3_GENERATOR` — Qwen3-14B

- **not_run** · Baseline — Qwen2.5-7B
- **Why** — Compare answer quality with retrieval held fixed
- **Needs** — Reviewed QA/evidence and checkpoint
- **Reading** — <https://arxiv.org/abs/2505.09388>

#### `RAG_MINICHECK` — MiniCheck

- **not_run** · Baseline — DeBERTa NLI
- **Why** — Check individual claims against supporting evidence
- **Needs** — Supported/unsupported labeled claim pairs
- **Reading** — <https://aclanthology.org/2024.emnlp-main.499/>

#### `RAG_TYPED_NUMBERS` — Value/unit/setting/context checker

- **not_run** · Baseline — Number-occurrence check
- **Why** — Reject coincidental number matches
- **Needs** — Labeled numeric contradictions and unit conversions
- **Reading** — `src/rag/verifier.py`

#### `RAG_REVISIONS` — Explicit revision/applicability metadata

- **not_run** · Baseline — Filename filtering and NLI
- **Why** — Resolve obsolete and inapplicable evidence
- **Needs** — Manual revision metadata and conflict questions
- **Reading** — `src/rag/verifier.py`

#### `RAG_ABSTENTION` — Calibrated evidence/abstention thresholds

- **not_run** · Baseline — Fixed thresholds
- **Why** — Balance unsupported answers and false refusals
- **Needs** — Independent labeled development/evaluation queries
- **Reading** — `src/rag/verifier.py`

#### `RAG_CHECKER` — RAGChecker-style diagnosis plus human review

- **not_run** · Baseline — Small synthetic QA suite
- **Why** — Separate retrieval and generation failures
- **Needs** — Real manual QA with verified supporting passages
- **Reading** — <https://arxiv.org/abs/2408.08067>

### 12. ENGINEERING (4)

- **Protocol** — Deterministic integrity checks and versioned artifact evidence; no model-quality claim from a passing software check.
- **Budget** — Run checks before and after experiment batches; save versions and exact configuration.

#### `ENG_SPLIT_INTEGRITY` — Hashes, provenance and overlap audit

- **not_run** · Baseline — Existing grouped/temporal checks
- **Why** — Prevent incomparable or contaminated comparisons
- **Needs** — All campaign dataset/split artifacts
- **Reading** — `src/schemas/splits.py`

#### `ENG_REPRODUCIBILITY` — Versioned run manifests and failure records

- **not_run** · Baseline — ExperimentLedger
- **Why** — Reproduce and audit every outcome later
- **Needs** — All run configs, versions, logs, metrics
- **Reading** — `src/tracking/ledger.py`

#### `ENG_RUNTIME` — Matched warm/cold latency and peak-memory profiling

- **not_run** · Baseline — Unmatched wall-clock reports
- **Why** — Measure deployment cost alongside quality
- **Needs** — Fitted finalists on same hardware
- **Reading** — `src/utils/metrics.py`

#### `ENG_PROMOTION` — Shadow comparison and explicit promotion gate

- **not_run** · Baseline — Existing app checkpoints
- **Why** — Avoid replacing working models on weak evidence
- **Needs** — Completed comparable experiments
- **Reading** — `app/backend.py`

### 13. RL (3)

- **Protocol** — Simulation only until a validated sequential environment and logged transitions exist; compare fixed policy, random/Sobol and BO under equal evaluations; report reward, violations and simulator dependence.
- **Budget** — Matched environment interactions, >=3 seeds, learning curves and fixed-policy/BO baselines; no live machine exploration.

#### `RL_CONTEXTUAL_BANDIT` — Contextual bandit for one-step setpoint choice

- **failed on first attempt, separate retry completed for all three seeds** · Baseline — Fixed rules and BO
- **Why** — Investigate adaptive choice with explicit simulator rewards
- **Needs** — Validated reward/constraint model or action/outcome logs
- **Blocker** — ValueError('output array is read-only')
- **Reading** — <https://arxiv.org/abs/1003.0146>

#### `RL_OFFLINE` — Offline RL policy comparison

- **blocked** · Baseline — Static predictor and BO
- **Why** — Only meaningful for sequential decisions and consequences
- **Needs** — Logged state/action/reward/next-state episodes with coverage
- **Blocker** — No logged state/action/reward/next-state trajectories; static observational rows do not constitute an offline RL dataset.
- **Reading** — <https://arxiv.org/abs/2005.01643>

#### `RL_SIMULATED_PPO` — PPO in a validated simulator

- **blocked** · Baseline — Fixed policy, random search, BO
- **Why** — Investigate sequential optimization without machine access
- **Needs** — Validated Markov dynamics, rewards and constraints
- **Blocker** — Current static generator is not a validated sequential environment; its transition/reward design must be specified first.
- **Reading** — <https://arxiv.org/abs/1707.06347>

---

**Stop here.** Wait for the user to specify which work may start. Leave all training, analysis and promotion paused.
