# SeamGuard-Omni: Master Engineering & Research Blueprint

**Project Name:** SeamGuard-Omni (Evidence-Grounded AI Decision Support for Proactive & Reactive Garment Defect Prevention)  
**Target Workspace:** `D:\mproject`  
**Document Purpose:** Complete, self-contained technical specification synthesized by a Principal/Senior ML Engineer (`senior-ml-engineer`) and a Deep ML Researcher (`deep-ml-researcher`) from local research papers (`Paper 1.pdf`–`Paper 10.pdf`, `Garment Defect Prevention.pdf`) and 2024–2026 state-of-the-art literature. Any coding agent or LLM can use this file alone to implement, train, evaluate, and present the entire system.  
**Execution Status:** **BLUEPRINT ONLY — Awaiting explicit user permission before creating virtual environments, installing packages, downloading weights, or writing source code.**

---

## 1. Executive Summary & Core Philosophy

### 1.1 Problem Statement
Garment manufacturing suffers from rework, scrap, cost overruns, and shipment delays caused by sewing and material defects—primarily **skipped stitches**, **open seams / broken stitches**, **fabric damage / pinching / puckering**, and **uneven stitching**. Traditional visual inspection detects defects *after* fabric is damaged, whereas **process-based prediction** forecasts defect risk *before or during* sewing using machine settings (`speed`, `upper/bobbin tension`, `SPI`, `presser foot pressure`), needle condition (`gauge`, `point type`, `hours used`), fabric/thread properties (`GSM`, `weave`, `stretch %`, `thread Tex`), garment style, and manufacturing operation.

However, prediction alone is unsafe for factory decision support unless the system also establishes:
1. **Calibrated Reliability & OOD Awareness:** Does the model know when it is uncertain or facing an unseen garment style/fabric?
2. **Causal & Physically Feasible Recourse:** Which controllable machine parameters *causally* lower defect risk without violating physical manifolds or OEM safety limits?
3. **Multimodal Reactive Detection (When Available):** Can the system also catch real-time in-stitch telemetry faults and post-stitch visual flaws?
4. **Evidence-Grounded Verification:** Are recommended adjustments supported by official machine manuals, needle/thread charts, and SOPs—with strict abstention when evidence conflicts or is missing?

### 1.2 Non-Negotiable Engineering Rules
1. **Strict Human-in-the-Loop Policy:** The application is strictly a **decision-support system**. It **never** automatically modifies machine PLC/controller settings.
2. **UI & Output Separation:** Every interface and report must visually and structurally distinguish:
   - *(a) Calibrated Defect Risk Predictions*,
   - *(b) Anomaly / Out-of-Distribution (OOD) Warnings*,
   - *(c) Simulated Counterfactual / Bayesian Optimization Improvements*, and
   - *(d) Document-Backed OEM/SOP Recommendations*.
3. **Zero Data Leakage:**
   - **Causal Stage Isolation:** Stage 1 (pre-sewing tabular) models **never** consume Stage 2 (in-stitch telemetry) or Stage 3 (post-stitch vision/AQL) signals during training or proactive inference.
   - **Group & Temporal Integrity:** Never randomly split rows sharing `lot_id`, `batch_id`, `garment_id`, `fabric_roll_id`, or `DoE_condition_id`.
   - **Fold-Safe Preprocessing:** All scalers, encoders, class-balancing/SMOTE baselines, $\beta$-VAE normalizers, temperature scalers, conformal quantiles, and anomaly thresholds are fit **strictly inside training/calibration folds—never on `X_test`**.
4. **Honest Synthetic Data Governance:** No public tabular dataset pairs continuous sewing machine settings (`speed`, `tension`, `needle wear`) with garment defect labels. Any physically-grounded hybrid synthetic tabular dataset generated for prototyping **must** carry `is_synthetic=True` and **must never** be mixed into real-data benchmark claims.

---

## 2. Target Hardware & Compute Budget

Verified workstation specifications:
- **GPU:** `NVIDIA RTX PRO 4500 Blackwell` (**32,623 MiB / ~32 GB VRAM**, Driver `596.51`)
- **CPU:** `Intel(R) Xeon(R) 636` (**12 Cores / 24 Logical Processors**)
- **System RAM:** **63.26 GB**
- **Storage (`D:`):** **1,475.68 GB free**
- **Python:** **3.12.10** (dedicated CUDA-enabled virtual environment to be created on approval)

### VRAM & Wall-Clock Execution Budget (`bf16` mixed precision)

| Phase / Workload | Peak VRAM | Est. Train / Index Time | Est. Test & Export Time |
| :--- | :---: | :---: | :---: |
| **0. Venv Setup & Pretrained Weights** | — | `10–20 min` *(one-time)* | — |
| **1. Tabular Suite** (`TabM` $k=32$, `CatBoost`, `XGBoost`, `RF`, `FT-Transformer`, `TabPFN-v2`, `CVAE`, 5-fold LOGO/LOFO/Temp) | `< 2.5 GB` | `12–18 min` | `2–4 min` |
| **2. Telemetry Suite** (`Causal Dilated TCN`, `Light PatchTST`, `Paper 8 1D-CNN`, 5-fold) | `< 1.5 GB` | `8–12 min` | `1–2 min` |
| **3. Vision Suite** (`YOLO11-s` / `+P2` 100 ep, `Dinomaly DINOv2-S/14` 50 ep, `PatchCore`, `Paper 1/3/5` baselines) | `6.5–10.5 GB` | `30–55 min` | `3–6 min` |
| **4. Causal & Constrained BO** (`EconML DML`, `Constrained DiCE`, `BoTorch MixedSingleTaskGP qLogNEHVI`) | `< 2.0 GB` | `5–8 min` | `2–4 min` |
| **5. RAG Offline Indexing** (`Docling` + `ColPali-v1.3` + `BGE-M3` + `BM25` on ~300 manual pages) | `~7.5 GB` *(offloaded)* | `4–6 min` | `2–4 min` |
| **6. Full Ablation & Presentation Pack Export** | `< 4.0 GB` | — | `5–10 min` |
| **Live Streamlit Workbench (Concurrent Inference)** | **`~14.5–16.0 GB / 32 GB`** | — | Tabular/Telemetry `< 50 ms`; Vision `< 25 ms`; Full 4-Gate RAG `~1.2–2.5 s` |

---

## 3. Literature Audit: Intra-Paper & Inter-Paper Gaps Bridged by This Design

Before finalizing the architecture, `deep-ml-researcher` and `senior-ml-engineer` audited `Garment Defect Prevention.pdf`, all 10 local papers (`Paper 1.pdf`–`Paper 10.pdf`), and 2024–2026 online SOTA literature. The implementation **explicitly fixes** every flaw below:

### 3.1 Intra-Paper Flaws Fixed
- **`Garment Defect Prevention.pdf`:**
  - *Gap:* Specifies MC Dropout (under-covers under style shift), non-causal DiCE CFs, single-objective GP+EI, and text-only RAG.
  - *Fix:* Replace MC Dropout with `TabM` ($k=32$) sub-head ensembles + Temperature Scaling + `Hierarchical Mondrian Split CP` / `CQR`; pair DiCE with `EconML DoubleML` + OOD Mahalanobis constraints; upgrade BO to `MixedSingleTaskGP` + `qLogNEHVI` chance constraints; upgrade RAG with `Docling + ColPali + 4-Gate NLI/OEM Verification`.
- **`Paper 1.pdf` (Jung et al., 2025 — *StitchingNet*):**
  - *Flaws:* Swapped Precision/Recall equations (p. 5); EfficientNet/ResNet152V2-S.C training collapse (`0.1672` majority accuracy) from Keras `[0,255]` vs `[-1,1]` preprocessing mismatch; within-fabric `6:2:2` split (no Leave-One-Fabric-Out); artificially balanced classes vs real factory priors (`35.8%` skipped, `30.6%` broken, `11.7%` pinched, `8.7%` crooked, `4.8%` sagging, `4.2%` puckering, `2.2%` stain/damage, `1.5%` needle mark, `0.2%` bobbin pull-up, `0.2%` overlapped).
  - *Fix:* Mandatory image normalization unit tests, **LOFO** split validation, calibration to skewed factory priors, and bounding-box/pixel localization via `YOLO11` + `Dinomaly`.
- **`Paper 2.pdf` (Wu et al. — *UABNN*):**
  - *Flaws:* Severe measurement-time leakage (feeding test-bench `Fuel consumption` SHAP `~0.70` to predict test-bench `Power`); reversed KL in Eq. (11); continuous regression mixed with cross-entropy + leaked test labels `y_i` in Eqs. (16)–(18); deletes anomalies in preprocessing; omits GBDTs/TabM/TabPFN-v2.
  - *Fix:* Strict Stage 1 causal boundary, clean ensemble epistemic variance + Mondrian CP, keep anomalies for OOD testing, full GBDT + TabM + TabPFN-v2 benchmarks.
- **`Paper 3.pdf` (Carrilho et al., 2024 — *Fabric Defect Survey*):**
  - *Gaps:* Flat fabric rolls only (zero garment seams/StitchingNet); omits ViT/DINOv2 UAD (`PatchCore`, `Dinomaly`).
  - *Fix:* Integrate `YOLO11-s/+P2` (surpassing YOLOX-CATD) and `Dinomaly` (`DINOv2-S/14`) across both roll textures (`ZJU-Leaper` / `Lusitano`) and seams (`StitchingNet`).
- **`Paper 4.pdf` (Vincent et al., 2025 — *Contextual BO*):**
  - *Gaps:* Continuous-only single-objective `cLogEI`; optimal `d_layer=0.18mm` yields `Ra=14.93±0.16um` hugging the `15um` failure cliff with high epistemic variance (`6.04g` CO2).
  - *Fix:* `MixedSingleTaskGP` (categorical `needle_size_nm`/`seam_type` + continuous parameters) + multi-objective `qLogNEHVI` + chance constraint $P(\text{risk}_k \le \tau_k) \ge 0.95$ + OOD/epistemic rejection.
- **`Paper 5.pdf` (Ferreira et al., 2024 — *Conv-AE + DSSIM*):**
  - *Flaws:* Very low pixel DICE (`0.11–0.42`), high Youden FPR (`0.20–0.32`), collapses on organic fibers (`carpet`, `texture_1`), grayscale-only (misses stains/thread color), per-texture silos, requires defect masks to tune thresholds.
  - *Fix:* Replace primary UAD with **Dinomaly** (CVPR 2025: frozen `DINOv2-S/14` + noisy bottleneck + loose cosine reconstruction) + **PatchCore**, enabling one unified RGB multi-fabric model while keeping `Conv-AE+DSSIM` strictly as a benchmarked baseline.
- **`Paper 6.pdf` (Jayawardhana et al., 2026 — *Apparel RCA & XGBoost*):**
  - *Flaws:* Daily line aggregates only (no machine settings); confounded mediation (`inline% -> rework% -> AQL%`); SMOTE/regression mixing and CV vs test `R²` gap (`0.60` vs `0.73`).
  - *Fix:* Combine machine/fabric physics with factory operation hierarchy, fold-safe SMOTE only for binary classification baselines, and confounder-controlled `EconML DoubleML`.
- **`Paper 7.pdf` (Manzoor et al., 2024 — *Denim Seam Strength CatBoost*):**
  - *Flaws:* Tiny `n=81` (27 settings × 3 replicates) with replicate leakage across train/test; fold CV drops to `0.535`/`0.266`; corrupted Table 12 metrics.
  - *Fix:* `StratifiedGroupKFold` grouped by unique `(Tex, SPI, Weight)` condition, plus **TabPFN-v2** (*Nature* 2025) specifically for cold-start small-DoE regimes (`N <= 1000`).
- **`Paper 8.pdf` (Vranješ & Niggemann, 2022 — *ASM Bobbin 1D-CNN*):**
  - *Flaws:* Anomaly threshold $\tau$ tuned directly on `X_test`; non-causal `[0,1]` min-max scaling across future stitches; `50/50` test balance hides `FPR=0.187` (`~23.4%` precision at realistic `6%` defect prevalence).
  - *Fix:* Causal baseline normalization (`k=10` initial stitches + frozen train-fold global IQR), `D_val`-only conformal threshold calibration, **Causal Multi-Scale Dilated TCN** (preserving cross-channel interactions on short `n~86` seams) + `Light PatchTST` (`L>=256`), evaluated via `PR-AUC`, `FPR@90%Rec`, and `Precision@6%`.
- **`Paper 9.pdf` (Nielsen & Mikkelsen, 2026 — *Extrusion XAI & 2D CF*):**
  - *Flaws:* Collapses dynamic streams to means; unconstrained 2D grid CFs freeze coupled intermediate variables and extrapolate into OOD space; no LORO/temporal splits.
  - *Fix:* Preserve Stage 2 temporal dynamics in TCN/PatchTST; enforce immutability, OEM bounds, $\beta$-VAE OOD penalties, and DML causal edges in DiCE.
- **`Paper 10.pdf` (Wulf et al., 2026 — *Industrial RAG*):**
  - *Flaws:* `19%` error rate (`14/73`: page-chunking splits, missing diagrams/tables, source manual contradictions, hallucination); evaluates on-premise privacy using cloud `GPT-4o-mini`; disconnected from ML predictions.
  - *Fix:* `Docling` layout/table parsing + `ColPali-v1.3` page-image retrieval + `BM25 + BGE-M3` + `BGE-Reranker-v2-m3` + local `Qwen2.5-14B-Instruct-AWQ` + **4-Gate Verification Chain** (Pre-NLI conflict detection $\rightarrow$ Post-NLI entailment $\rightarrow$ shared `oem_limits.yaml` numeric checker $\rightarrow$ Abstention).

### 3.2 Seven Inter-Paper Disconnects Closed
1. **Vision vs. Machine Physics:** Connects pre-sewing process setup $\rightarrow$ in-stitch telemetry $\rightarrow$ post-stitch vision via temporally stage-gated OOF stacking.
2. **Roll vs. Seam vs. Plant AQL:** Bridges raw fabric weave descriptors, seam physics (`Tex/SPI/GSM`), and batch AQL risk.
3. **Static Lab DoE vs. Dynamic Sewing:** Links static TabPFN-v2/CatBoost priors with causal `k=10` dynamic TCN telemetry.
4. **Correlational XAI vs. Safe Causal Recourse:** Replaces associative grids with Crump-trimmed, sensitivity-audited `DoubleML` + `MixedSingleTaskGP qLogNEHVI`.
5. **Uncalibrated Scores vs. Guaranteed Risk Sets:** Unifies tabular, telemetry, and vision risk via Temperature Scaling + Hierarchical `(Class × Style_Cluster)` Mondrian CP + CQR.
6. **Random Splits vs. 3-Axis Shift:** Mandates **Temporal Rolling**, **LOGO**, and **LOFO** evaluation across all models.
7. **Isolated RAG vs. Closed-Loop Parameter Gating:** Connects ML/BO counterfactual proposals directly through `oem_limits.yaml` + 4-Gate NLI-verified manual retrieval.

---

## 4. Final System Architecture (SeamGuard-Omni)

```text
╔══════════════════════════════════════════════════════════════════════════════════════════════╗
║                                  PRODUCTION INPUT STREAMS                                    ║
║  [Stage 1: Pre-Sewing Tabular]   [Stage 2: In-Stitch Telemetry]   [Stage 3: Post-Stitch Cam] ║
║  Speed, Tensions, SPI, Needle,   Bobbin/Upper Tension, Motor      RGB Seam & Fabric Images   ║
║  Fabric GSM/Weave, Style, Op     Current, Vibration (w=50..256+)  (StitchingNet/ZJU/Custom)  ║
╚══════════════╤═══════════════════════════════════╤═════════════════════════════╤═════════════╝
               │                                   │                             │
               ▼                                   ▼                             ▼
┌──────────────────────────────┐   ┌───────────────────────────────┐   ┌───────────────────────┐
│ BRANCH 1: PROACTIVE TABULAR  │   │ BRANCH 3: SEWING TELEMETRY    │   │ BRANCH 2: VISION      │
│ • Primary: Multi-Task TabM   │   │ • Short Seam (n~86): Causal   │   │ • Supervised: YOLO11-s│
│   (k=32, PLR embeddings)     │   │   Multi-Scale Dilated TCN     │   │   (+P2 head option) + │
│ • Cold-Start (N<=1000):      │   │ • Long Stream (L>=256):       │   │   MobileNetV1-S.C (P1)│
│   TabPFN-v2                  │   │   Light PatchTST              │   │ • Unsupervised Multi- │
│ • Baselines: CatBoost (P7),  │   │ • Edge Baseline: 1D-CNN (P8)  │   │   Fabric: Dinomaly    │
│   XGBoost, RF, MLP, FT-Trans │   │ • Causal k=10 norm + D_val τ  │   │   (DINOv2-S/14) +     │
└──────────────┬───────────────┘   └───────────────┬───────────────┘   │   PatchCore vs DSSIM  │
               │                                   │                   └───────────┬───────────┘
               └───────────────────────────────────┴───────────────────────────────┘
                                                   │
               ┌───────────────────────────────────┴───────────────────────────────────┐
               ▼                                                                       ▼
┌─────────────────────────────────────────────────┐   ┌────────────────────────────────────────┐
│ BRANCH 4: RELIABILITY, OOD & STAGE-GATED FUSION │   │ BRANCH 5: CROSS-STYLE GENERALIZATION   │
│ • OOF Calibrated Meta-Stacker (Stage-Gated      │   │ • 3-Axis Eval: LOGO, LOFO, Temporal    │
│   Dropout: 50% S1, 25% S1+S2, 25% Full)         │   │ • Methods: GroupDRO, Deep CORAL,       │
│ • Per-Head Temp Scaling + Hierarchical Mondrian │   │   Multi-Kernel MMD, optional DANN-GP   │
│   Split CP (class × style_cluster, n_cell>=30)  │   │ • Escalates severe OOD styles to human │
│   + CQR for continuous targets                  │   └────────────────────────────────────────┘
│ • Physical-Context Style-Conditioned Mixed      │
│   β-VAE + ECOD + Latent Mahalanobis Conformal p │
└─────────────────────────┬───────────────────────┘
                          │
        ┌─────────────────┴─────────────────────────────────────────────┐
        ▼                                                               ▼
┌───────────────────────────────────────────────┐   ┌──────────────────────────────────────────┐
│ BRANCH 6: XAI, CAUSAL & SAFE MULTI-OBJ BO     │   │ BRANCH 7: 4-GATE MULTIMODAL EVIDENCE RAG │
│ • SHAP (Grouped) + Constrained SCM-DiCE       │   │ • Ingest: Docling (tables) + ColPali-v1.3│
│ • EconML DoubleML (Crump [0.05,0.95] +        │   │ • Retrieve: BM25+BGE-M3 (RRF)→BGE-Rerank │
│   OverlapWeighting + Cluster SE + RV check)   │   │ • Gate 1: Pre-NLI Conflict Detector      │
│ • BoTorch MixedSingleTaskGP + qLogNEHVI       │   │ • Gen: Local Qwen2.5-14B-Instruct-AWQ    │
│   (Chance P<=delta, epistemic & OOD masking)  │   │ • Gate 2: Post-NLI Entailment (>=0.70)   │
└─────────────────────────┬─────────────────────┘   │ • Gate 3: Shared oem_limits.yaml Check   │
                          │                         │ • Gate 4: Strict Abstention & Escalation │
                          │                         └────────────────────┬─────────────────────┘
                          └─────────────────────────┬────────────────────┘
                                                    ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────┐
│ BRANCH 8: EXPERIMENT LEDGER, PRESENTATION PACK & STREAMLIT DECISION-SUPPORT WORKBENCH        │
│ • Auto-exports all per-epoch loss curves, ablations & figures to artifacts/presentation/     │
│ • UI strictly separates Predictions | OOD Warnings | Simulated Recourse | Cited Manual Proof │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Operational Modes (Modality-Decoupled Inference)
1. **Mode 1 — Proactive Tabular-Only (`Stage 1`):** Predicts defect risks *before* sewing starts using machine setup, needle condition, fabric/thread specs, and style. Fully calibrated independently of Stages 2 & 3.
2. **Mode 2 — In-Situ Process + Telemetry (`Stage 1 + Stage 2`):** Fuses Stage 1 latent state with real-time `Causal Dilated TCN` stitch embeddings for mid-seam early warnings.
3. **Mode 3 — Full Omni Audit (`Stage 1 + Stage 2 + Stage 3`):** Combines proactive risk, telemetry trace, `YOLO11-s` defect boxes, and `Dinomaly` surface anomaly maps via OOF calibrated late stacking.

---

## 5. Repository Structure

```text
D:\mproject\
├── SEAMGUARD_OMNI_PROJECT_BLUEPRINT.md  # This master specification
├── pyproject.toml / requirements.txt    # Pinned Python 3.12 + CUDA Blackwell deps
├── configs/
│   ├── base.yaml                        # Global seeds, bf16, paths, 3-axis split config
│   ├── oem_limits.yaml                  # Canonical OEM machine limits + mutability schema
│   ├── tabular_tabm.yaml                # TabM (k=32, PLR), GBDTs, FT-T, TabPFN-v2
│   ├── anomaly_cvae.yaml                # Physical-conditioned Mixed beta-VAE + ECOD + Mahal
│   ├── vision_yolo_dinomaly.yaml        # YOLO11-s/+P2, Dinomaly (DINOv2-S/14), PatchCore, baselines
│   ├── telemetry_tcn.yaml               # Causal Dilated TCN, Light PatchTST, Paper 8 1D-CNN
│   ├── domain_gen.yaml                  # GroupDRO, Deep CORAL, MK-MMD, DANN-GP
│   ├── causal_bo.yaml                   # EconML DML, Constrained DiCE, BoTorch MixedSingleTaskGP
│   └── rag_verified.yaml                # Docling, ColPali-v1.3, BGE-M3, Reranker, Qwen2.5, NLI
├── data/
│   ├── raw/                             # Read-only source datasets & OEM/ISO manual PDFs
│   ├── synthetic/                       # Hybrid prior/physics tabular data (is_synthetic=True)
│   ├── processed/                       # Materialized fold-safe splits (Temporal, LOGO, LOFO)
│   └── vector_store/                    # BGE-M3 dense, BM25 index, ColPali page embeddings
├── src/
│   ├── schemas/
│   │   ├── data_contracts.py            # Pandera/Pydantic Stage 1/2/3 & OEM schemas
│   │   └── splits.py                    # Zero-leakage Temporal, StratifiedGroupKFold, LOGO, LOFO
│   ├── tabular/
│   │   ├── data_generator.py            # Physics + StitchingNet-prior hybrid synthetic generator
│   │   ├── models_tabm.py               # Multi-Task TabM (k=32, PLR) + Quantile heads
│   │   ├── models_baselines.py          # CatBoost, XGBoost, RF, MLP, FT-Transformer, TabPFN-v2
│   │   └── losses.py                    # Homoscedastic multi-task Focal/WBCE + Pinball CQR
│   ├── uncertainty/
│   │   ├── calibration.py               # Per-head Temperature Scaling, Brier, Adaptive-ECE, AURC
│   │   ├── conformal.py                 # Hierarchical (class x style_cluster) Mondrian CP + CQR
│   │   └── anomaly_cvae.py              # Physical-conditioned Mixed beta-VAE + ECOD + Mahal p-val
│   ├── vision/
│   │   ├── preprocessing.py             # Verified norm unit tests (preventing Paper 1 collapse)
│   │   ├── detectors.py                 # YOLO11-s / YOLO11-s-P2 / YOLOX-CATD / MobileNetV1-S.C + Grad-CAM
│   │   └── surface_uad.py               # Dinomaly (DINOv2-S/14) + PatchCore + Conv-AE (DSSIM)
│   ├── telemetry/
│   │   ├── preprocessing.py             # Causal k=10 baseline norm + train-fold global IQR
│   │   └── models_ts.py                 # Causal Multi-Scale Dilated TCN, PatchTST, Paper 8 1D-CNN
│   ├── fusion/
│   │   └── stage_gated_stacker.py       # Stage-Gated Modality Dropout + OOF Meta-Stacker + 2-Stage Gate
│   ├── domain_gen/
│   │   └── adaptation.py                # GroupDRO, Deep CORAL, MK-MMD, optional DANN-GP
│   ├── optimization/
│   │   ├── xai_dice.py                  # Grouped SHAP, PDPs, Constrained SCM-aware DiCE
│   │   ├── causal_dml.py                # EconML LinearDML/CausalForestDML + Crump + Overlap + RV
│   │   └── botorch_opt.py               # MixedSingleTaskGP + qLogNEHVI w/ chance & OOD caps
│   ├── rag/
│   │   ├── ingest.py                    # Docling table/text parser + ColPali-v1.3 visual indexer
│   │   ├── retriever.py                 # BM25 + BGE-M3 (RRF k=60) + BGE-Reranker-v2-m3
│   │   └── verifier.py                  # 4-Gate: Pre-NLI Conflict -> Qwen2.5 -> Post-NLI -> OEM -> Abstain
│   └── tracking/
│       └── ledger.py                    # Automated epoch-loss CSV/JSON + presentation plot exporter
├── pipelines/
│   ├── 01_prepare_data.py
│   ├── 02_train_tabular_uq.py
│   ├── 03_train_domain_gen.py
│   ├── 04_train_vision.py
│   ├── 05_train_telemetry.py
│   ├── 06_train_fusion_causal_bo.py
│   ├── 07_build_rag_index.py
│   └── 08_export_presentation_pack.py
├── evaluation/                          # Automated benchmark suites & publication figure generators
├── app/
│   └── streamlit_app.py                 # Interactive Decision-Support Workbench
├── tests/                               # Unit tests (leakage, norm, OEM bounds, NLI gates)
└── artifacts/
    ├── checkpoints/
    ├── logs/
    └── presentation/                    # Folders 01_architecture/ .. 09_summary/
```

---

## 6. Exact Data Contracts & Schemas

### 6.1 Stage 1 — Pre-Sewing Proactive Tabular (`stage1_process.parquet`)
*Strictly excludes any post-stitch visual or live telemetry features.*
- **Keys & Provenance (non-features):** `record_id` (`str`), `lot_id` (`str`), `garment_id` (`str`), `style_id` (`str`), `operator_shift` (`str`), `timestamp` (`datetime64`), `data_origin` (`real_public | factory_log | synthetic_prior`), `is_synthetic` (`bool`).
- **Immutable Physical & Garment Context ($x_f$ — used to condition $\beta$-VAE, never `style_id`):** `garment_type` (`cat`), `seam_type` (`cat`: `SSa, LSc, EFd, BSa`), `stitch_type` (`cat`: `ISO 301, 401, 504`), `fabric_weave` (`cat`: `plain, twill, jersey, satin, denim, rib`), `fabric_gsm` (`float`), `fabric_stretch_pct` (`float`), `ply_count` (`int`), `thread_tex` (`float`), `ambient_temp_c` (`float`), `ambient_rh_pct` (`float`).
- **Controllable Machine Parameters ($x_c$ — bounded by `oem_limits.yaml`):** `machine_speed_spm` (`float`), `upper_tension_cn` (`float`), `bobbin_tension_cn` (`float`), `stitch_density_spi` (`float`), `presser_foot_pressure_n` (`float`), `needle_size_nm` (`cat/ord`: `70, 80, 90, 100, 110`), `needle_point_type` (`cat`), `needle_hours_used` (`float`).
- **Multi-Task Targets ($y$, with task availability mask $m_{i,k}\in\{0,1\}$):**
  - Binary/Multi-Label Defect Heads ($K=4$): `y_skipped_stitch`, `y_open_seam`, `y_fabric_damage`, `y_uneven_stitching` (+ optional `y_broken_thread`).
  - Continuous Targets (CQR): `y_seam_strength_n` (`float`), `y_aql_defect_rate` (`float`), `throughput_spm_eff` (`float`).

### 6.2 Stage 2 — In-Stitch Telemetry (`stage2_telemetry.parquet` / `.zarr`)
- **Keys:** `seam_id` (`str`), `record_id` (`nullable FK`), `stitch_idx` (`int`, short-seam $L \approx 86$, long-stream $L \ge 256$).
- **Raw Channels ($C=4$):** `bobbin_tension_raw`, `upper_tension_raw`, `motor_current_ma`, `needle_bar_vib_rms`.
- **Causal Normalization:** $\tilde{u}_t = \frac{u_t - \text{median}(u_{0:10})}{\text{IQR}_{\text{train\_global}}}$ (uses only the first $k=10$ stitches + frozen train-fold IQR).
- **Labels:** `y_stitch_anomaly` (`0/1`), `y_bobbin_runout_warn` (`0/1`).

### 6.3 Stage 3 — Post-Stitch Vision (`stage3_vision_manifest.parquet`)
- **Keys:** `image_id` (`str`), `dataset_source` (`StitchingNet | ZJU-Leaper | Lusitano | MVTec | Custom`), `fabric_group` (`cat`), `fabric_roll_id` (`str`), `record_id` (`nullable FK`).
- **Labels:** `bboxes_xyxy`, `class_ids`, `pixel_mask_path`, `image_defect_label`.

### 6.4 Shared Canonical OEM & SOP Rules (`configs/oem_limits.yaml` + `data/raw/manuals/`)
- `oem_limits.yaml` is the **single source of truth** shared by Constrained DiCE, BoTorch `MixedSingleTaskGP`, and RAG Gate 3. Defines per-`(machine_class, fabric_category, stitch_type)` bounds `[min, max]` for `machine_speed_spm`, `upper_tension_cn`, `bobbin_tension_cn`, `stitch_density_spi`, `presser_foot_pressure_n`, valid `needle_size_nm` set, and `max_step_delta`.

---

## 7. Exact Models, Hyperparameters & Loss Equations

### 7.1 Branch 1: Multi-Task Proactive Tabular Predictor
- **Primary Model (`TabM`, Gorishniy et al. ICLR 2025):**
  - Numerical preprocessing: **PLR embeddings** (`n_bins=48`, `d_embedding=16`, periodic `sigma=0.1`). Categorical embeddings (`d=8`).
  - Backbone: Parameter-efficient BatchEnsemble MLP (`k=32` rank-1 adapter sub-models, hidden layers `[256, 256, 128]`, `SiLU`, dropout `0.2`).
  - Heads: $K=4$ binary defect logits + $2 \times 3$ continuous quantile outputs (`q=[0.05, 0.50, 0.95]`).
  - Optimizer: `AdamW(lr=2e-3, weight_decay=3e-4)`, `CosineAnnealingLR`, batch `256`, max `150` epochs, early stopping patience `15` on `val_pr_auc`.
- **Loss Equation (member-averaged to preserve ensemble diversity):**
  $$\mathcal{L}_{TabM}(\theta) = \frac{1}{M}\sum_{m=1}^{M}\left[\sum_{k=1}^{K}\left(\frac{1}{2\sigma_k^2}\frac{\sum_i m_{i,k}\,\mathcal{L}_{\text{Focal}}^{(k)}(p_{i,k}^{(m)}, y_{i,k})}{\sum_i m_{i,k}+\varepsilon} + \log\sigma_k\right) + \sum_{q\in\{0.05,0.50,0.95\}}\mathcal{L}_{\text{Pinball}}^{(q)}(\hat{y}_{\text{cont}}^{(m)}, y_{\text{cont}})\right] + \lambda\|\theta\|_2^2$$
- **Cold-Start Regime ($N \le 1000$, $\le 100$ features):** **$K$ separate `TabPFN-v2` calls** (*Nature* 2025) for zero-shot / small-DoE regimes (e.g., Paper 7's `n=81` scale or newly launched styles).
- **Mandatory Baselines:** `CatBoost` (`depth=6, iterations=1500, l2_leaf_reg=5`), `XGBoost` (`max_depth=6, eta=0.05, scale_pos_weight`), `RandomForest`, `Multi-Task MLP`, `FT-Transformer` (`3 blocks, d_token=64, 4 heads`).

### 7.2 Branch 4A: Calibration, Epistemic/Aleatoric UQ & Hierarchical Mondrian Conformal Prediction
- **Epistemic vs. Aleatoric Decomposition:** Directly computed across TabM's $M=32$ ensemble predictions (total entropy minus mean member entropy, avoiding EDL KL-collapse).
- **Calibration:** Fit per-head **Temperature Scaling** $T_k^*$ on `D_cal` minimizing NLL.
- **Hierarchical Mondrian Split Conformal Prediction:**
  - Partition calibration residuals by `(defect_class × style_cluster)`.
  - **Shrinkage Guardrail:** Use `(defect_class × style_cluster)` quantile $q_{\alpha, (y, s)}$ **only if** calibration cell count $n_{\text{cell}} \ge 30$; otherwise shrink to `defect_class`-only Mondrian quantile $q_{\alpha, y}$.
  - Wrap continuous targets (`seam_strength`, `aql_defect_rate`) in **Conformalized Quantile Regression (CQR)**.
  - **Abstention Gate:** Prediction set size $|C(X)| > 1$, empty set, or excessive CQR interval width routes item to **Supervisor Review**.

### 7.3 Branch 4B: Physical-Conditioned Anomaly & OOD Detection
- **Style-Conditioned Mixed-Type $\beta$-VAE:**
  - Condition vector $c = \text{Embed}(x_f)$ uses **physical fabric/seam descriptors only** (never `style_id`, ensuring LOGO generalization).
  - Encoder `(x, c) -> [128, 64] -> z_dim=16`; Decoder `(z, c) -> [64, 128]`. Trained strictly on normal records ($y=0$) with cyclical $\beta(t) \in [0, 2.0]$ over 4 cycles.
  - **Loss:**
    $$\mathcal{L}_{CVAE} = \sum_{j\in\mathcal{C}_{\text{num}}}\left(\frac{(x_j-\hat{\mu}_j(z,c))^2}{2\hat{\sigma}_j^2(z,c)} + \frac{1}{2}\log\hat{\sigma}_j^2(z,c)\right) + \sum_{j\in\mathcal{C}_{\text{cat}}}\text{CE}(x_j, \hat{\pi}_j(z,c)) + \beta(t)\,D_{KL}\big(q_\phi(z|x,c)\,\|\,\mathcal{N}(0,I)\big)$$
- **Hybrid Scoring & Conformal OOD $p$-Value:** Combine normalized $\mathcal{L}_{\text{recon}}$, **Latent Mahalanobis** $D_M(z)$, and **`PyOD ECOD`** into empirical conformal $p(x) = \frac{1 + |\{i \in D_{\text{cal}}: s_i \ge s(x)\}|}{|D_{\text{cal}}| + 1}$.
- **Dual Routing:**
  - *Unfamiliar Normal Style* (low $p(c)$ on physical context, normal process residual) $\rightarrow$ Route to `TabPFN-v2` / DoE review.
  - *Process Fault Anomaly* (high process reconstruction residual on familiar fabric) $\rightarrow$ Halt / Inspect.
- **Baselines:** `Isolation Forest`, deterministic `Autoencoder`.

### 7.4 Branch 2: Visual Defect Inspection & Surface UAD
- **Supervised Detection:** `YOLO11-s` (with explicit `YOLO11-s-P2` tiny-stitch head ablation; `imgsz=640, batch=16, bf16, epochs=100, AdamW(lr=1e-3)`), color-preserving augs (`hsv_h<=0.015, hsv_s<=0.2`), plus `YOLOX-CATD` and `StitchingNet MobileNetV1-S.C + Grad-CAM` baselines with **strict image normalization unit tests**.
  - Loss: $\mathcal{L}_{\text{det}} = \lambda_{\text{box}}\mathcal{L}_{\text{CIoU/SIoU}} + \lambda_{\text{dfl}}\mathcal{L}_{\text{DFL}} + \lambda_{\text{cls}}\mathcal{L}_{\text{BCE}}$.
- **Unsupervised Multi-Fabric Surface Anomaly Detection:** **Dinomaly** (CVPR 2025: frozen `DINOv2 ViT-S/14` at `392x392`/`448x448`, noisy bottleneck `dropout=0.2`, 4-layer linear-attention decoder, `50` epochs, loose cosine loss) + `DINOv2-S/14 PatchCore` coreset, benchmarked against Paper 5's `Conv-AE + DSSIM`.
  - Loss: $\mathcal{L}_{\text{cos}} = \sum_{l}\left(1 - \frac{\langle F_l, \hat{F}_l\rangle}{\|F_l\|_2\|\hat{F}_l\|_2}\right)$.

### 7.5 Branch 3: In-Stitch Telemetry Anomaly Detection
- **Primary Short-Seam Detector ($L \approx 86$ stitches):** **Causal Multi-Scale Dilated TCN** (4 residual blocks, channels `[32, 64, 64, 64]`, `kernel_size=3`, dilations `[1, 2, 4, 8]`, strictly causal left-padding, dropout `0.15`, `batch=64`, `epochs=80`) preserving instantaneous cross-channel interactions (`bobbin_tension`, `upper_tension`, `motor_current`, `vib`).
- **Long-Stream Detector ($L \ge 256$):** **Light PatchTST** (`patch_len=16, stride=8, d_model=64, n_heads=4, n_layers=3`).
- **Edge Baseline:** Paper 8 `1D-CNN`.
- **Loss:** $\mathcal{L}_{\text{tel}} = \mathcal{L}_{\text{Huber}}^{(\text{next/masked})} + \lambda_{\text{sup}}\mathcal{L}_{\text{FocalBCE}}$. Threshold $\tau$ calibrated **only on `D_val`** for realistic `5–10%` factory prevalence.

### 7.6 Branch 4C: Modality-Decoupled Fusion
- Train Stage 1 standalone. Train an **OOF-Calibrated Late Meta-Stacker** over `(logit_S1, logit_S2, logit_S3, mask_S2, mask_S3)` using **temporally stage-gated modality dropout** (`p = 0.50 S1-only, 0.25 S1+S2, 0.25 Full`).

### 7.7 Branch 5: Cross-Style & Temporal Generalization
- **Mandatory 3-Axis Evaluation:** (1) **Temporal Forward**, (2) **Leave-One-Garment-Style-Out (LOGO)**, (3) **Leave-One-Fabric-Out (LOFO)** (+ `StratifiedGroupKFold` by `lot_id`).
- **Adaptation Stack:** Strong `TabM`/`CatBoost` ERM baseline vs **`GroupDRO`** (worst-style risk), **`Deep CORAL`**, **`Multi-Kernel MMD`**, and optional **`DANN-GP`** (gradient-penalized, class-conditioned):
  $$\mathcal{L}_{DG} = \sum_{g\in\mathcal{G}} q_g^{(t)}\mathcal{L}_{\text{task}}^{(g)} + \lambda_{\text{coral}}\frac{1}{4d^2}\|C_S - C_T\|_F^2 + \lambda_{\text{mmd}}\sum_r \left\|\frac{1}{n_s}\sum\phi_r(h_s) - \frac{1}{n_t}\sum\phi_r(h_t)\right\|_{\mathcal{H}_r}^2$$

### 7.8 Branch 6: XAI, Causal Estimation & Constrained Multi-Objective BO
- **Explainability & Recourse (`src/optimization/xai_dice.py`):** Grouped `SHAP` + PDPs + **Constrained SCM-Aware DiCE** enforcing: (1) immutability of $x_f$, (2) `oem_limits.yaml` bounds, (3) $\beta$-VAE OOD Mahalanobis penalty, and (4) propagation along validated DML edges.
- **Causal Inference (`src/optimization/causal_dml.py`):** `EconML LinearDML / CausalForestDML` (`CatBoost` nuisances, `cv=5`) with **Crump propensity trimming `[0.05, 0.95]`**, **Overlap Weighting**, **lot-clustered SEs**, and **`.sensitivity_analysis()`**. Only causal edges passing overlap and Robustness Value $RV_{q=1} > 0.10$ propagate into counterfactual recourse.
- **Safe Multi-Objective BO (`src/optimization/botorch_opt.py`):** `BoTorch MixedSingleTaskGP` (Matérn-5/2 ARD + Hamming categorical kernel, capped $\le 10$ levels) + **`qLogNEHVI`** (`q=4, restarts=10, raw=512`) jointly optimizing: *min defect risk*, *min epistemic variance*, *min adjustment/waste cost*, *max throughput*—subject to chance constraints $P(\text{risk}_k \le \tau_k) \ge 0.95$, OOD masking ($p_{\text{OOD}} \ge \alpha_{\text{OOD}}$), and `oem_limits.yaml`.

### 7.9 Branch 7: 4-Gate Multimodal Evidence RAG
1. **Ingestion (`src/rag/ingest.py`):** `Docling` (layout/table Markdown + section hierarchy) + `ColPali-v1.3` (`bf16` page-image multi-vector index preserving stitch diagrams & needle charts).
2. **Hybrid Retrieval (`src/rag/retriever.py`):** `BM25` + `BGE-M3` fused via Reciprocal Rank Fusion (`k=60`, top-25) merged with `ColPali` visual hits $\rightarrow$ `BGE-Reranker-v2-m3` (top-5 chunks/pages).
3. **4-Gate Verification (`src/rag/verifier.py`):**
   - **Gate 1 (Pre-NLI Source-Conflict Detector):** `DeBERTa-v3-large-MNLI` checks all 10 pairs among top-5 chunks (`< 80 ms`); flags `"Manual Conflict Detected"` if contradiction exceeds threshold.
   - **Generation:** On-premise **`Qwen2.5-14B-Instruct-AWQ`** (`4-bit`, ~9.5 GB VRAM) synthesizes citations `(doc_id, page_num)`.
   - **Gate 2 (Post-NLI Entailment Check):** `DeBERTa-v3-large-MNLI` verifies claim-level entailment ($p_{\text{entail}} \ge 0.70$).
   - **Gate 3 (Deterministic OEM Numeric Validator):** Validates every setpoint from RAG, DiCE, and BoTorch against `configs/oem_limits.yaml`.
   - **Gate 4 (Strict Abstention):** Any retrieval, conflict, entailment, or OEM bound failure triggers safe abstention and engineer escalation.

---

## 8. Experiment Tracking & Presentation Artifact Ledger (`artifacts/presentation/`)

`src/tracking/ledger.py` automatically records per-epoch training/validation losses (`CSV` + `JSON` + high-DPI `PNG`) and generates the complete presentation suite:

| Output Directory | Required Tables (`CSV`/`JSON`) | Required Publication Plots (`PNG`) |
| :--- | :--- | :--- |
| `01_architecture/` | `stage_schema_contract.json`, `vram_latency_profile.csv` | `architecture_omni.png` |
| `02_tabular/` | `tabular_benchmark_results.csv` (Temporal, LOGO, LOFO, Cold-Start, Real vs Synthetic) | `tabular_loss_curves.png`, `tabular_pr_curves.png`, `per_defect_prauc_heatmap.png` |
| `03_uncertainty/` | `calibration_conformal_metrics.csv` (Brier, Adaptive-ECE, AURC, Mondrian Cov, Set Size, CQR) | `reliability_diagrams.png`, `risk_coverage_aurc.png`, `cqr_interval_bands.png` |
| `04_anomaly_ood/` | `ood_benchmark.csv` (CVAE+ECOD+Mahal vs IF vs AE: AUROC, FPR@95, Normal-Style vs Fault) | `cvae_loss_curves.png`, `cvae_latent_umap.png`, `ood_pvalue_distributions.png` |
| `05_domain_gen/` | `dg_3axis_matrix.csv` (ERM vs GroupDRO vs CORAL vs MK-MMD vs DANN-GP) | `dg_loss_trajectories.png`, `logo_lofo_generalization_heatmap.png` |
| `06_vision_telemetry/` | `vision_benchmark.csv` (`YOLO11-s/+P2`, `Dinomaly`, `PatchCore`, `P1/P3/P5`); `telemetry_benchmark.csv` (`TCN`, `PatchTST`, `P8 1D-CNN` @ 6% prev) | `vision_loss_curves.png`, `dinomaly_vs_dssim_organic.png`, `yolo_gradcam_panel.png`, `telemetry_slip_trace.png` |
| `07_causal_bo/` | `xai_counterfactual_eval.csv` (Validity, $\ell_1$, $\ell_0$, 0% OEM Violation); `dml_causal_audit.csv`; `bo_optimization_benchmark.csv` | `shap_beeswarm_waterfall.png`, `dml_propensity_overlap.png`, `bo_pareto_convergence.png` |
| `08_rag/` | `rag_4gate_eval.csv` (Paper 10 baseline vs Hybrid vs +ColPali vs 4-Gate: Recall@5, Citation Prec, Conflict F1, NLI Faithfulness, Abstain Acc) | `rag_abstention_confusion_matrix.png`, `rag_4gate_ablation_bar.png` |
| `09_summary/` | `master_ablation_ledger.json`, `master_scorecard.csv` (all losses, params, VRAM, timings) | `end_to_end_ablation_overview.png` |

---

## 9. Phased Implementation Roadmap & Acceptance Tests

When permission is granted, implementation proceeds strictly in order with automated pytest verification at each gate:

- **Phase 0 — Environment & Contracts:** Create Python 3.12 CUDA venv, install pinned dependencies, build `configs/*.yaml`, `src/schemas/data_contracts.py`, `src/tracking/ledger.py`, and unit tests (`test_oem_limits`, `test_stage_isolation`).
- **Phase 1 — Splits & Hybrid/Public Data Ingestion:** Build `src/schemas/splits.py` (Temporal, StratifiedGroupKFold, LOGO, LOFO) + `src/tabular/data_generator.py` (`is_synthetic=True`, anchored to Paper 1 priors & Paper 7 physics) + public dataset adapters (`StitchingNet`, `ZJU-Leaper`/`MVTec`, `Paper 8` telemetry, sample OEM/ISO SOP PDFs). *Gate: zero group/time leakage tests pass.*
- **Phase 2 — Tabular Proactive, UQ & Anomaly:** Train/benchmark `Multi-Task TabM` ($k=32$, PLR), `TabPFN-v2`, `CatBoost`, `XGBoost`, `RF`, `MLP`, `FT-Transformer`, `Temperature Scaling`, `Hierarchical Mondrian CP + CQR`, and `Physical-Conditioned Mixed beta-VAE + ECOD`.
- **Phase 3 — Domain Generalization:** Run 3-axis evaluation (`GroupDRO`, `Deep CORAL`, `MK-MMD`, optional `DANN-GP`) across `LOGO`, `LOFO`, and `Temporal`.
- **Phase 4 — Vision, Telemetry & Stage-Gated Fusion:** Train `YOLO11-s` (`+P2` ablation), `Dinomaly` (`DINOv2-S/14`), `PatchCore`, Paper 1/3/5 baselines; `Causal Dilated TCN`, `PatchTST`, Paper 8 `1D-CNN` (causal `k=10` norm, `D_val` $\tau$); and `Stage-Gated OOF Meta-Stacker`. *Gate: image norm & causal norm tests pass.*
- **Phase 5 — XAI, Causal DML & Constrained Multi-Objective BO:** Implement Grouped `SHAP`, `Constrained SCM-DiCE`, `EconML DML` (Crump + RV), and `BoTorch MixedSingleTaskGP qLogNEHVI`. *Gate: 0% OEM constraint violation in counterfactuals & BO.*
- **Phase 6 — 4-Gate Multimodal RAG:** Index manual PDFs via `Docling + ColPali-v1.3 + BM25 + BGE-M3`; deploy `BGE-Reranker-v2-m3 + Qwen2.5-14B-AWQ + DeBERTa-v3-large-MNLI` with conflict, entailment, OEM, and abstention gates. *Gate: abstention tests pass on out-of-spec/conflicting queries.*
- **Phase 7 — Streamlit Workbench & Presentation Pack:** Launch `app/streamlit_app.py` supporting Modes 1/2/3 and export the full `artifacts/presentation/` dossier.
