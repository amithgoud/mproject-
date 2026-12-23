# SeamGuard-Omni | A guide to predicting and investigating sewing defects

**Project snapshot · 23 December 2026 · Before the next round of experiments**

[Source code](https://github.com/amithgoud/mproject-) · [Run the demo](#run-the-demo) · [Results](#what-the-experiments-show) · [Research roadmap](#what-remains-open)

## The idea in one minute

Imagine a garment factory about to sew a new fabric. An inspector usually sees skipped stitches after the seam exists. Could we flag a risky setup earlier, recognize a problem while the machine is sewing, and show the inspector where to look afterward?

SeamGuard-Omni is a research prototype for answering those three questions. It combines machine settings, sensor readings and photographs with a searchable manual assistant. An operator can explore alternative setups, inspect the evidence and decide whether to ask a technician for help. **The system never writes settings to a machine.**

The central research question is whether an additional source of evidence improves decisions on unfamiliar garments. A model can score well on familiar images and fail when only the fabric changes. Our real-image experiments demonstrate this problem.

## Follow a seam through the system

Consider an illustrative order for a stretch jersey garment. This example explains the interface and does not prescribe operating settings.

1. **Before sewing**, an operator enters fabric weight, stretch, thread size, needle information, speed, tensions, pressure and stitch density. Four separate probabilities describe skipped stitches, open seams, fabric damage and uneven stitching. Several can occur together.
2. **At the decision point**, an uncertainty interval indicates how precisely the risk is estimated. A separate warning can say that the fabric is unfamiliar. A third check compares settings with the configured machine limits. A low model score cannot override a failed limit check.
3. **During sewing**, a time series shows how measurements change from stitch to stitch. A prefix score only uses measurements already available. A full-seam score can use the complete trace and answers a different question.
4. **After sewing**, a classifier suggests a defect category, a detector draws boxes and an anomaly model highlights unusual areas. A heatmap helps an inspector investigate. It does not prove what caused the fault.
5. **During review**, the operator can compare scenarios, inspect candidate changes and ask the manual assistant for supporting passages. A technician remains responsible for validating each recommendation.

### Data flow

```mermaid
flowchart TD
    A[Garment and machine setup] --> B[Four defect risks and two regression estimates]
    B --> C[Calibration, uncertainty and familiarity checks]
    D[Sensor trace] --> E[Seam and prefix anomaly scores]
    F[Inspection image] --> G[Class, boxes and anomaly map]
    C --> H[Operator console]
    E --> H
    G --> H
    C -. research .-> I[Availability-aware fusion]
    E -. research .-> I
    G -. research .-> I
    J[Manual pages and revision metadata] --> K[Retrieval and evidence checks]
    K --> H
    H --> L[Human review and what-if comparisons]
```

The console presents sensor and image evidence alongside the setup prediction. The fusion experiments evaluate how to combine those sources. A research result does not automatically change the deployed console.

## What the six screens do

| Screen | What a visitor can try |
|---|---|
| Line Console | Change a setup and inspect the four risk estimates, uncertainty and warnings. |
| What-If Lab | Compare two setups and sweep one setting while holding other inputs fixed. |
| Recourse Studio | Examine small proposed edits and trade-offs between risk, cost and throughput. Send a candidate to the What-If Lab for review. |
| Telemetry and Vision | Inspect sample traces, prefix scores, image classifications, heatmaps and detected regions. |
| Manual Copilot | Ask a question, follow citations and inspect the reason for a refusal. |
| Model Ledger | Compare benchmark tables, calibration and data provenance. Check whether a result used simulated or measured data. |

Mode 1 uses the setup. Mode 2 adds sensor evidence. Mode 3 also enables images. For a short demo, begin with a sample setup, change one input, inspect a sensor trace and image, then try a question the manuals cannot answer.

## Where the evidence comes from

| Dataset | Size and content | What it can establish |
|---|---|---|
| Synthetic process table | 12,000 records, 18 styles and six weaves. 9,600 development rows and 2,400 temporal holdout rows grouped by lot. | Whether a method learns the simulated relationships and generalizes across the designed shifts. Real factory validation is still needed. |
| Synthetic telemetry | 4,400 seams, with bobbin, upper thread, motor and vibration channels. | Controlled experiments with linked process and sensor records. |
| Real ASM telemetry | 3,436 normal and 206 anomalous seams. One channel with 86 readings per seam. | Real anomaly discrimination. Recording IDs are missing, so neighboring seams may be related. |
| Synthetic vision | 1,800 images across five classes. | Pipeline checks and controlled comparisons. The images are much easier than the real fabric holdouts. |
| Real [StitchingNet-Seg](https://github.com/hyungjungkim/StitchingNet-Seg) | 10,836 images at 224 × 224 pixels, eleven fabrics A–K, normal plus seven defect categories. | Whether image models transfer to fabrics excluded from fitting. The registry tracks classification and localization separately. |
| Manual evidence | Three synthetic one-page manuals, nine chunks and 46 evaluation cases. | Retrieval, citation and refusal mechanics on a small controlled corpus. |
| Research adaptation | Ten local research PDFs, split by whole paper. | Whether a language model predicts unseen domain text better. It does not measure answer correctness. |

The real sensor traces and real photographs come from different collections. Pairing them by row number would create fictitious multimodal examples. The current fusion comparisons therefore use linked simulated records.

### Preventing leakage

- Split by production lot, time, fabric or recording where possible. Fit preprocessing only on training data. Keep calibration separate from final evaluation.
- Keep hidden simulator probabilities and intervention outcomes in a separate oracle table. They help evaluate a method and must stay out of training features.
- For fusion, use out-of-fold predictions. Each training example receives a prediction from a branch fitted without that example.
- The image audit found 134 extra exact copies and 65 exact duplicate groups spanning publisher partitions. The development pipeline removes exact repeats and images matching official test content. Similar-image candidates still need review.
- The real image experiments rotate evaluation fabrics AB, DE and GH for seeds 11, 22 and 33. Validation uses C, F and I respectively. These runs vary both the seed and the fabric. The official test split remains reserved.

## Model choices and how they work

### 1. Predicting defects before sewing

The inputs include fabric mass per square metre (GSM), thread linear density (Tex), stitches per inch (SPI), fabric stretch, weave, plies, needle wear, speed, humidity and thread tensions. Derived features represent relationships such as tension imbalance.

The original ensemble combines CatBoost, LightGBM, engineered logistic regression and TabM. The tree models capture interactions and thresholds. Logistic regression supplies a simple reference. TabM learns several related neural predictions through a shared network. The system averages logits, which are probabilities expressed on a log-odds scale, before calibration.

Separate regression outputs estimate seam strength in newtons and an AQL-related defect-rate proxy. The proxy cannot certify that a production lot meets an acceptance standard. Later comparisons include ExtraTrees, explainable boosting, RealMLP, TabICL, NGBoost and quantile trees. Loss experiments explore independent tasks, asymmetric loss and PCGrad, which adjusts conflicting gradients when tasks share parameters.

### 2. Deciding when to request review

Venn-Abers calibrates classification scores and gives probability bounds. Conformal prediction produces sets of plausible labels or intervals for continuous outcomes. Risk control examines the trade-off between missed defects and the number of cases sent to people. Adaptive conformal experiments study what happens when labels arrive late.

A conditional variational autoencoder learns expected process behavior. Reconstruction residuals, Mahalanobis distance and ECOD help flag unusual settings. Nearest neighbors estimate whether the garment resembles familiar examples. This distinction matters because a new style can be unfamiliar even when the machine is behaving normally.

Domain generalization experiments compare ordinary empirical risk minimization with CORAL, MK-MMD and GroupDRO. These methods align feature statistics or prioritize difficult groups. Earlier gains were small relative to variation across held-out groups.

### 3. Understanding sensor traces

A causal temporal convolutional network (TCN) uses past observations over several time scales. PatchTST groups readings into short patches and uses attention. RNN, GRU and LSTM update a hidden state as each reading arrives. MultiRocket creates many convolution-based features for a downstream classifier. Summary statistics plus logistic regression provide a low-complexity reference.

The first ten readings form an initial baseline. Early-warning evaluation must avoid future measurements. The prefix experiment sets its threshold using calibration seams. Without true onset labels, the first alarm position cannot be interpreted as a measured delay from defect onset.

### 4. Inspecting garment images

MobileNetV3 provides a compact classifier. ConvNeXt V2 tests a different convolutional design. Grad-CAM highlights regions that influenced a class score. YOLO11s and the larger YOLO11x locate known defects. Tiled inference looks at overlapping crops and merges duplicate boxes to test whether small defects become easier to find.

Dinomaly and PatchCore compare visual features with learned representations of normality. A convolutional autoencoder with DSSIM measures structural reconstruction error. Deep nearest-neighbor and ReAct experiments study unfamiliar images. Detecting an unfamiliar fabric and locating a faulty stitch are separate evaluation tasks.

### 5. Combining evidence

Simple averaging gives each member equal influence. Stacking learns how to combine predictions using held-out or out-of-fold examples. Modality dropout hides some branches during training to simulate a missing camera or sensor. An EmbraceNet-style model samples feature components from available branches during fitting.

The fusion work uses the setup score as a starting point. Without optional evidence, the output must return to that score. Every proposed combination should be compared against its strongest individual member on the same examples.

### 6. Explaining predictions and exploring changes

Grouped SHAP attributes a prediction to feature groups. Accumulated Local Effects (ALE) estimates how predictions vary over observed feature ranges. Neither by itself establishes causation.

Double machine learning (DML) and causal forests explore effects of speed, needle use, tension imbalance, stitch density and pressure. Their interpretation requires comparable examples across the settings being studied. Earlier analysis found weak overlap for several factors.

Recourse searches for up to three plausible, editable changes within configured limits. Bayesian optimization uses a mixed-input Gaussian process and qLogNEHVI to explore risk, cost and throughput. A Pareto frontier shows alternatives where improving one objective may worsen another. The console's legacy search uses raw scores, so a candidate requires calibrated review.

LinUCB was also tested as a contextual bandit. It chooses one action for one simulated situation. Long-term reinforcement learning would require a credible sequence of states, actions, rewards and consequences.

### 7. Answering questions from manuals

Retrieval-augmented generation (RAG) looks up evidence before composing an answer. PyMuPDF4LLM extracts text. BM25 searches exact terms. BGE-M3 and FAISS find semantically related passages. ColPali searches page images. Reciprocal rank fusion combines ranked lists and a BGE reranker refines them.

Qwen2.5-7B generates responses in the original GPU path. Evidence checks cover document versions, conflicts, numeric settings, manufacturer limits and support for claims. The assistant can decline to answer. Additional synthetic diagnostics exercise structured chunks, revision handling, typed numeric claims and refusal thresholds.

A separate Qwen2.5-14B-Instruct experiment used QLoRA, which trains small adapters on a quantized base model. Papers 1–7 and 10 supplied 230 training chunks. Paper 8 supplied 22 validation chunks and Paper 9 supplied 50 test chunks. This adapter has not replaced the manual assistant.

## What the experiments show

### Reading the scores

**Accuracy** is the fraction of correct class choices. **Precision** asks how many alarms are correct. **Recall** asks how many true faults are caught. **Average precision (AP)** summarizes the precision-recall trade-off over thresholds. Macro AP gives equal weight to each target. With rare faults, a model can achieve high accuracy just by predicting normal, so average precision is often more useful.

**mAP50** evaluates detected boxes at a 50% intersection-over-union threshold. **mAP50–95** uses several increasingly strict thresholds. **Brier score** measures probability error. **Perplexity** measures uncertainty in predicting text. Lower Brier score and perplexity are better. Scores across different tasks or data splits cannot be treated as a single leaderboard.

### Selected results available before the December 23 continuation

| Task and evaluation | Results | Interpretation |
|---|---|---|
| Real telemetry, three training seeds on the same contiguous development split | Stacking AP 0.8429, mean 0.8417, LSTM 0.8314, MultiRocket 0.8288, GRU 0.8196, TCN 0.7853, PatchTST 0.7833, RNN 0.7020 | Stacking and LSTM merit further study. Repeated seeds do not supply independent recording-level tests. |
| Synthetic tabular, matched development comparisons | Stacking macro AP 0.3918, mean 0.3915, TabICL 0.3906, LightGBM 0.3900, engineered logistic regression 0.3896, CatBoost 0.3848 | The small differences may not justify extra complexity. The earlier temporal benchmark used a different split. |
| Synthetic fusion, reused temporal evaluation | Baseline macro AP 0.4281, stacking 0.4752, modality dropout 0.4837, EmbraceNet-style 0.4682 | Dropout gained about 5.56 percentage points. All nine runs passed a preliminary paired lot-bootstrap screen. No deployment decision follows from simulated evidence alone. |
| Real image classification, mean of three fabric holdouts | MobileNetV3 accuracy 19.58%, ConvNeXt V2 19.38% | Transfer to unseen fabrics is weak. Investigate domain shift, labeling and training strategy. |
| Real detection, first fabric pair only | YOLO11s mAP50 26.36%, mAP50–95 10.42%. YOLO11x mAP50 17.65%, mAP50–95 6.53% | Only one matched fold was complete at the snapshot. Larger capacity did not win this fold. |
| Original manual evaluation | 44 of 46 cases passed. All 16 hard refusal cases were caught. Two answers were incorrectly refused. | Useful tests of the evidence checks, with limited coverage of real-world questions. |
| PDF adaptation on one held-out paper | Loss 1.9507 to 1.8612. Perplexity 7.034 to 6.431. | Better prediction of this research text. Answer quality still needs separate measurement. |

Earlier uncertainty tests identified two practical weaknesses. A nominal 90% seam-strength interval covered about 88% overall and 75.8% on jersey. The fabric-damage policy sent roughly 93% of cases for review. A system that refers almost everything to a human may be of little practical help even when its missed-defect rate is low.

## How the ten papers influenced the project

These are design influences from the local paper collection. Several ideas were adapted from other manufacturing settings. The project does not claim exact replication.

| Local paper | Contribution |
|---|---|
| 1 · Jung, StitchingNet | Stitch-image preprocessing, transfer learning and visual explanations. |
| 2 · Wu | Manufacturing uncertainty, Bayesian modeling and SHAP. |
| 3 · Carrilho | Fabric inspection survey and separation of classification, localization and anomaly detection. |
| 4 · Vincent | Contextual Bayesian optimization adapted to sewing objectives. |
| 5 · Ferreira | Autoencoder reconstruction and structural similarity as a vision baseline. |
| 6 · Jayawardhana | Apparel root causes, rework and quality-management targets. |
| 7 · Manzoor | Seam strength and the relationships between thread, fabric and stitch density. |
| 8 · Vranjes and Niggemann | Bobbin-consumption signals and the 1D convolutional reference. |
| 9 · Nielsen and Mikkelsen | Manufacturing explanations and counterfactual reasoning. |
| 10 · Wulf | Evidence retrieval for maintenance questions. |

The [research inventory](https://github.com/amithgoud/mproject-/blob/main/SEAMGUARD_MASTER_HANDOFF.md) includes individual hypotheses, reading links, evaluation plans and historical notes. The source PDFs are local and are excluded from the repository.

## Run the demo

Use Python 3.12 and Git LFS. The repository includes the original inference assets, synthetic examples and retrieval index. No retraining is required for the demo. On Windows with an NVIDIA CUDA 12.8 environment, use PowerShell.

```powershell
git lfs install
git clone https://github.com/amithgoud/mproject-.git
cd mproject-
git lfs pull
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
.\.venv\Scripts\python.exe scripts/check_inference.py
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

For CPU use the PyTorch index `https://download.pytorch.org/whl/cpu` in place of the CUDA index. A GitHub ZIP may contain LFS pointers. Manual Copilot can require large upstream downloads on first use. The full GPU assistant previously used about 20 GB of video memory. CPU mode has an extractive fallback.

### Where developers should look

| Path | Purpose |
|---|---|
| `app/streamlit_app.py`, `app/backend.py` | Screens and the adapter between UI and models. |
| `src/service/inference.py` | Shared scoring and inference functions. |
| `src/tabular`, `src/telemetry`, `src/vision`, `src/fusion` | Branch models, preprocessing and combination methods. |
| `src/uncertainty`, `src/optimization`, `src/rag` | Calibration, proposed actions and manual evidence. |
| `pipelines/01` through `09` | Original data preparation, training, evaluation and export scripts. |
| `pipelines/campaign_*.py`, `scripts/campaign_*.py` | New comparisons, queue, monitoring and reports. |
| `artifacts/checkpoints` | Original serving assets. |
| `artifacts/hypothesis_campaign/runs` and `reports` | Local checkpoints, predictions, plots, per-trial metrics and coverage. These are excluded from the normal clone. |
| `tests` | Contracts, split checks, uncertainty, fusion behavior and evidence diagnostics. |

For replication, preserve dataset versions, splits, seed, transformation code, library versions, checkpoint and raw predictions. A completed training run is one observation. A convincing replacement also needs repeated matched comparisons, subgroup analysis, resource measurements and an independent test.

## What remains open

At this snapshot the register contained 84 hypotheses. **45 had recorded attempts, one was scheduled, 33 lacked a queue implementation and five had unmet data or simulator requirements.** An attempt can be partial, interrupted or unsuccessful. This count is a dated snapshot rather than a live progress indicator.

The remaining research includes alternative tabular architectures, adaptive drift alarms, sequence encoders, segmentation, anomaly detection, detector combinations, robust recourse, constrained optimization and newer retrieval models. The five original blockers are specific.

1. TabDDPM needs real process data and an independent real evaluation set for the proposed augmentation test.
2. Chronos-2 forecasting needs continuous streams and suitable time context.
3. A large fusion transformer needs enough real, correctly paired multimodal records.
4. Offline reinforcement learning needs logged episodes with actions, outcomes and subsequent states.
5. PPO needs a validated sequential simulator with transitions, delayed effects and constraints.

The most useful next evidence would be a set of linked factory examples with lot and recording identifiers, reviewed defect labels and current machine manuals. Until then, treat this project as a research and teaching tool. The experiments can identify promising methods and expose failure modes. They cannot establish safe, autonomous factory operation.
