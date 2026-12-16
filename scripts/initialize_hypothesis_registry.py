"""Create the campaign's hypothesis inventory, without touching model outputs."""
from __future__ import annotations
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/hypothesis_campaign"

PROTOCOLS = {
    "data": "Compare training-only transformations on identical grouped development folds; evaluate on real held-out data before any factory claim.",
    "tabular": "Lot-grouped development CV; preprocessing inside folds; inner early stopping/calibration only; per-defect PR-AUC/log loss/Brier and group-bootstrap paired differences. Existing final test is historical, not fresh confirmatory evidence.",
    "regression": "Lot-grouped development CV; train-fold preprocessing; MAE/RMSE and distribution/interval metrics; coverage and width by fabric; separate calibration data.",
    "reliability": "Fit scores/calibrators on training/calibration partitions only; evaluate held-out classes/styles/time; report coverage, review burden, recall and false alarms by group.",
    "telemetry": "Contiguous within-class ASM blocks and matched seed repeats; train-only normalization; PR-AUC/ROC-AUC and recall at fixed false-alarm rates; recording-level generalization remains unverified without recording IDs.",
    "vision": "Lot/fabric/recording-grouped image splits; matched resolution and tuning budget; mAP50-95/per-class AP or macro-F1, latency, memory; separate real and synthetic results.",
    "anomaly": "Fit on normal training images only; threshold on validation; image PR-AUC, pixel metrics, false-positive regions and latency; held-out fabrics and defect categories.",
    "fusion": "Train branch predictions out-of-fold; fit fusion only on development predictions; report each modality-availability group and artificial missingness separately; preserve temporal stage boundary.",
    "causal": "Same estimand and adjustment set, cross-fitting and overlap diagnostics; evaluate against simulator do-effects only when explicitly labeled synthetic; real claims require intervention/identification evidence.",
    "optimization": "Matched initial points and objective-evaluation budgets across methods; repeated seeds; feasible objective regret/hypervolume and bound violations; never apply machine settings.",
    "rag": "Document-disjoint development/evaluation questions with reviewed answers and support pages; isolate each component; report retrieval recall, supported claims, numerical correctness, abstention and latency.",
    "engineering": "Deterministic integrity checks and versioned artifact evidence; no model-quality claim from a passing software check.",
    "rl": "Simulation only until a validated sequential environment and logged transitions exist; compare fixed policy, random/Sobol and BO under equal evaluations; report reward, violations and simulator dependence.",
}
BUDGETS = {
    "data": "Three seeded comparisons after dataset availability; identical downstream model budgets; no synthetic-only promotion.",
    "tabular": "Target 3 seeds x 3 grouped folds; equal tuning trials. Neural fits up to 100 epochs with >=15-epoch patience; resume/checkpoint long runs; final execution config is authoritative.",
    "regression": "Target 3 seeds x 3 grouped folds; equal tuning trials and validation selection; evaluate all interval groups.",
    "reliability": "All available development folds; bootstrap intervals; at least three temporal windows where online labels exist.",
    "telemetry": "Target 3 matched seeds; neural fits up to 100 epochs, >=15-epoch early-stop patience; no one-epoch quality claims; report full loss curves and selected epoch.",
    "vision": "Matched 50-100 epoch ceilings with >=15-epoch patience, 3 seeds for finalists; validate convergence before concluding. Actual batch/resolution fixed per comparison.",
    "anomaly": "At least 3 sampled normal-reference sets/seeds; method-specific convergence, equal labeled-data access; calibrated operating-point comparison.",
    "fusion": "At least 3 seed/fold runs with identical branch predictions and modality masks; compare strongest individual member.",
    "causal": "At least 3 seeds and several synthetic worlds/held-out groups; uncertainty and overlap checks, not a single estimate.",
    "optimization": "At least 3 seeds on matched >=10 contexts; equal evaluations per method; increase contexts before strong selection claims.",
    "rag": "Full reviewed suite for every component; fixed evidence/candidate sets when isolating generation/reranking; repeat stochastic generation if enabled.",
    "engineering": "Run checks before and after experiment batches; save versions and exact configuration.",
    "rl": "Matched environment interactions, >=3 seeds, learning curves and fixed-policy/BO baselines; no live machine exploration.",
}

# id | area | baseline | candidate | rationale | data requirement | primary source
ROWS = r"""
DATA_REAL_VISION|data|Synthetic garment images|StitchingNet-Seg real data|Measure real sewing localization instead of simulator recognition|Real dataset, provenance and permitted use|https://github.com/hyungjungkim/StitchingNet-Seg
DATA_TABDDPM|data|Handwritten synthetic tabular generator|TabDDPM augmentation|Test learned joint distributions once real records exist|Real process records and untouched real evaluation set|https://arxiv.org/abs/2209.15421
DATA_DRAEM_AUG|data|Handwritten image defect augmentation|DRAEM-style anomaly synthesis|Compare training-only augmentation from normal textures|Normal fabric images and real defect evaluation|https://arxiv.org/abs/2108.07610
TAB_FEATURE_ABLATION|tabular|Engineered numerical features|Raw vs engineered vs both|Separate shared simulator assumptions from useful representations|stage1_process.parquet, grouped splits|local:src/tabular/features.py
TAB_REFERENCE_FTTRANSFORMER|tabular|Custom FT-Transformer|Official FT-Transformer|Separate implementation differences from architecture effects|Stage-1 data, reference dependency|https://arxiv.org/abs/2106.11959
TAB_REFERENCE_TABM|tabular|Custom TabM|Official TabM|Check published reference before widening a custom model|Stage-1 data, reference dependency|https://github.com/yandex-research/tabm
TAB_BASELINES|tabular|Historical production ensemble|Recomputed CatBoost, LightGBM, LR, TabM|Establish matched campaign baseline|Stage-1 data and grouped splits|local:src/tabular/zoo.py
TAB_REALMLP|tabular|Current tabular ensemble and components|RealMLP|Different neural inductive bias with strong defaults|Stage-1 data and pytabkit|https://arxiv.org/abs/2407.04491
TAB_TABICLV2|tabular|Existing TabICL benchmark|TabICLv2|Compare pretrained in-context tabular learning|Stage-1 data and exact v2 checkpoint|https://arxiv.org/abs/2602.11139
TAB_TABPFN35|tabular|Current tree/neural ensemble|TabPFN-3.5|Test newer foundation-model claims locally|Checkpoint access and applicable license, Stage-1 data|https://storage.googleapis.com/prior-labs-tabpfn-public/reports/tabpfn-v3.5-report.pdf
TAB_EBM|tabular|LR and boosted trees|Explainable Boosting Machine|Interpretable additive effects and selected interactions|Stage-1 data and interpret package|https://interpret.ml/docs/ebm.html
TAB_ENSEMBLE_REALMLP|tabular|Current calibrated ensemble|Add RealMLP via regularized OOF stacking|Test complementary errors, allow zero weights|Out-of-fold matched member predictions|https://arxiv.org/abs/2407.04491
TAB_ENSEMBLE_TABICLV2|tabular|Current calibrated ensemble|Add TabICLv2 via regularized OOF stacking|Test additional information beyond current members|Out-of-fold matched member predictions|https://arxiv.org/abs/2602.11139
TAB_NGBOOST|regression|TabM continuous heads|NGBoost|Predict full conditional outcome distributions|Continuous Stage-1 targets and grouped splits|https://proceedings.mlr.press/v119/duan20a.html
REG_TABICLV2|regression|TabM continuous heads|TabICLv2 regressor|Test pretrained regression separately from classification|Continuous targets and regression checkpoint|https://arxiv.org/abs/2602.11139
REG_QUANTILE_TREES|regression|TabM quantiles plus CQR|Quantile trees plus CQR|Test interval width and subgroup coverage|Continuous targets, independent calibration lots|local:src/uncertainty/conformal.py
LOSS_SEPARATE_TASKS|tabular|Shared multitask network|Separate classification/regression networks|Test negative transfer before adding complexity|Stage-1 targets and matched budget|local:src/tabular/train_nn.py
LOSS_PCGRAD|tabular|Fixed-weight multitask loss|PCGrad|Reduce conflicting task gradients|Stage-1 targets, gradient diagnostics|https://arxiv.org/abs/2001.06782
LOSS_ASYMMETRIC|tabular|Binary cross entropy|Asymmetric multilabel loss|Test rare-label recall without sacrificing calibration|Stage-1 labels and held-out calibration|https://openaccess.thecvf.com/content/ICCV2021/papers/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.pdf
CAL_BETA|reliability|Venn-Abers, Platt, isotonic|Beta calibration|Improve probability reliability if baseline is misspecified|OOF or separate calibration predictions|https://proceedings.mlr.press/v54/kull17a.html
CAL_ADAPTIVE_CONFORMAL|reliability|Fixed conformal calibration|Adaptive conformal inference|Track changing error rates with online labels|Time-ordered predictions and delayed labels|https://arxiv.org/abs/2106.00170
CAL_RISK_POLICY|reliability|Existing review thresholds|Retuned risk-control operating policies|Trade missed defects against review workload|Calibration/development labels|https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html
OOD_IMAGE_KNN|reliability|No dedicated image OOD comparison|Deep nearest-neighbor OOD|Detect unfamiliar visual representations|Held-out fabrics/defects and train-only embeddings|https://proceedings.mlr.press/v162/sun22d.html
OOD_IMAGE_REACT|reliability|Raw neural confidence|ReAct|Reduce overconfidence on unfamiliar images|Neural activations and held-out OOD images|https://arxiv.org/abs/2111.12797
OOD_TABULAR_BASELINES|reliability|Conditional CVAE/residual/ECOD|Isolation and distance baselines|Test whether complexity improves contextual OOD detection|Held-out styles and process anomalies|local:src/uncertainty/process_ood.py
DRIFT_ADWIN|reliability|Static monitored scores|ADWIN|Detect change in error or input streams|Ordered deployment-like stream and labels|https://epubs.siam.org/doi/10.1137/1.9781611972771.42
DG_SWAD|tabular|ERM, CORAL, MMD, GroupDRO|SWAD|Compare flat-minimum averaging to tuned ERM|Held-out fabric/style groups|https://arxiv.org/abs/2102.08604
TEL_TCN|telemetry|Historical TCN results|Matched retrained causal TCN|Fair campaign baseline|ASM normal/anomalous npy files|local:src/telemetry/models_ts.py
TEL_PATCHTST|telemetry|Historical PatchTST results|Matched small and large PatchTST|Test whether scale changes generalization|ASM normal/anomalous npy files|https://github.com/yuqinie98/PatchTST
TEL_MULTIROCKET|telemetry|TCN and PatchTST|MultiRocket|Strong inexpensive complete-sequence classifier|ASM sequences and linear classifier calibration|https://github.com/ChangWeiTan/MultiRocket
TEL_TS2VEC|telemetry|Supervised telemetry training|TS2Vec encoder plus classifier|Use unlabeled representation learning|Training-only sequences, labels for head|https://arxiv.org/abs/2106.10466
TEL_MOMENT|telemetry|Task-trained networks|MOMENT frozen features plus head|Test pretrained time-series representations|Exact pretrained checkpoint and ASM sequences|https://proceedings.mlr.press/v235/goswami24a.html
TEL_CHRONOS2|telemetry|Short-seam classifier|Chronos-2 forecast residual alarms|Explore longer continuous forecasting use case|Long continuous labeled streams with covariates|https://arxiv.org/abs/2510.15821
TEL_SUMMARY_STATS|telemetry|Waveform neural models|Summary-statistics LR/tree classifier|Check low-complexity predictive signal|ASM sequences, train-only features|local:pipelines/05b_train_real_asm_telemetry.py
TEL_ENSEMBLE_MULTIROCKET|telemetry|Strongest single telemetry model|TCN plus MultiRocket stacking|Combine waveform learned and fixed-kernel features|OOF telemetry predictions|https://github.com/ChangWeiTan/MultiRocket
TEL_ENSEMBLE_STATS|telemetry|Strongest single telemetry model|Neural plus summary-statistics stacking|Test complementary global and local signal|OOF telemetry predictions|local:src/telemetry/models_ts.py
TEL_PREFIX_ALARMS|telemetry|Whole-seam classification|Prefix-only training and evaluation|Measure actionable detection delay without future access|Prefix labels or conservative seam-level evaluation definition|local:src/telemetry/preprocessing.py
TEL_RNN|telemetry|TCN and PatchTST|Vanilla causal RNN|User-requested recurrent baseline|ASM sequences, same splits and normalization|https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf
TEL_GRU|telemetry|TCN and PatchTST|GRU|Test gated recurrence on short small-data sequences|ASM sequences, same splits and normalization|https://arxiv.org/abs/1406.1078
TEL_LSTM|telemetry|TCN and PatchTST|LSTM|Test memory gating against convolutions/attention|ASM sequences, same splits and normalization|https://www.bioinf.jku.at/publications/older/2604.pdf
VIS_CONVNEXT|vision|MobileNetV3 classifier|ConvNeXt V2|Test stronger visual transfer representation|Images/class labels and pretrained checkpoint|https://arxiv.org/abs/2301.00808
VIS_DINOV3_CLASSIFIER|vision|MobileNetV3 classifier|Frozen DINOv3 plus small classifier|Test feature quality with limited training labels|Images/class labels and exact checkpoint|https://github.com/facebookresearch/dinov3
VIS_RFDETR|vision|YOLO11s and YOLO11x|RF-DETR|Test different localization architecture|Images/boxes and pretrained weights|https://arxiv.org/abs/2511.09554
VIS_DEIM_DFINE|vision|YOLO11s and YOLO11x|D-FINE with DEIM|Test localization and convergence alternatives|Images/boxes, official training code and weights|https://arxiv.org/abs/2412.04234
VIS_SAHI|vision|Whole-image resized YOLO|SAHI tiled detection|Preserve fine detail in tiny defects|Native high-resolution images/boxes|https://arxiv.org/abs/2202.06934
VIS_MASK2FORMER|vision|Boxes and anomaly heatmaps|Mask2Former|Learn true pixel boundaries|Real pixel masks and pretrained weights|https://arxiv.org/abs/2112.01527
VIS_WBF|vision|Strongest individual detector|YOLO plus RF-DETR WBF|Combine complementary box predictions|Aligned class labels and validation predictions from both|https://arxiv.org/abs/1910.13302
AD_EFFICIENTAD|anomaly|Dinomaly/PatchCore/DSSIM-AE|EfficientAD|Compare industrial accuracy-latency tradeoff|Normal training images and defect evaluation|https://arxiv.org/abs/2303.14535
AD_ANOMALYDINO|anomaly|Custom DINOv2 PatchCore|Official AnomalyDINO|Test reference few-shot memory-bank approach|Normal reference images and pretrained DINOv2|https://arxiv.org/abs/2405.14529
AD_DRAEM|anomaly|DSSIM autoencoder|DRAEM|Compare discriminative anomaly localization|Normal training textures and defect evaluation|https://arxiv.org/abs/2108.07610
AD_DINOV3|anomaly|DINOv2-based detectors|AD-DINOv3|Explore newer anomaly-aware visual features|Exact checkpoint/code and held-out defects|https://arxiv.org/abs/2509.14084
AD_KNOWN_UNKNOWN_FUSION|anomaly|Named-defect detector only|YOLO plus calibrated anomaly detector|Cover unknown suspicious regions separately|Validation labels and independent anomaly scores|local:src/vision/surface_uad.py
FUSION_STACKING|fusion|OffsetLogitFusion|Regularized stacking of new branches|Measure information gained from improved branches|Matched OOF branch outputs and availability masks|local:src/fusion/stage_gated_stacker.py
FUSION_DROPOUT|fusion|Existing neural gate|Gated fusion with modality dropout|Robustness to missing/noisy inputs|Paired multimodal data and masks|https://www.sciencedirect.com/science/article/pii/S1566253517308242
FUSION_EMBRACENET|fusion|Existing offset and neural gates|EmbraceNet|Alternative missing-modality fusion|Paired multimodal development data|https://www.sciencedirect.com/science/article/pii/S1566253517308242
FUSION_TRANSFORMER|fusion|Small late-fusion gate|Cross-modal transformer|Learn richer interactions if paired data suffices|Substantially more real paired data|local:src/fusion/modalities.py
XAI_ALE|causal|Independent parameter sweeps|Accumulated Local Effects|Reduce extrapolation in correlated-feature explanations|Fitted model and grouped development covariates|https://academic.oup.com/jrsssb/article/82/4/1059/7056085
CAUSAL_FOREST|causal|Linear/spline Double ML|CausalForestDML|Model heterogeneous treatment effects|Measured confounders, overlap, synthetic oracle for audit|https://arxiv.org/abs/1610.01271
RECOURSE_SCM|causal|Constrained predictive candidate search|SCM intervention recourse|Respect downstream consequences of setting changes|Specified defensible structural causal model|https://arxiv.org/abs/2002.06278
RECOURSE_PROBABILISTIC|causal|Point-estimate recourse|Probabilistic causal recourse|Test robustness to uncertain mechanisms|Causal model uncertainty and validated interventions|https://arxiv.org/abs/2006.06831
RECOURSE_MODEL_ROBUST|causal|Single scorer candidate acceptance|Cross-model robust acceptance|Reject changes that depend on one fragile predictor|Matched calibrated model ensemble|local:src/optimization/recourse.py
BO_SCBO|optimization|Mixed GP plus qLogNEHVI|SCBO|Test constrained trust-region optimization|Same bounded simulator objective|https://proceedings.mlr.press/v130/eriksson21a.html
BO_SAASBO|optimization|Mixed GP plus qLogNEHVI|SAASBO|Useful if many controls but few active dimensions|High-dimensional justified control space|https://proceedings.mlr.press/v161/eriksson21a.html
BO_SMAC3|optimization|Mixed GP or Optuna|SMAC3|Test mixed conditional configuration search|Same objective and evaluation budget|https://arxiv.org/abs/2109.09831
BO_CALIBRATED_SURROGATE|optimization|Legacy/raw score optimizer path|Calibrated uncertainty-aware surrogate|Test whether surrogate quality limits search|Calibrated scorer and identical candidate budgets|local:src/optimization/botorch_opt.py
RAG_MINERU|rag|PyMuPDF/pymupdf4llm|MinerU2.5|Improve complex tables/layout parsing|Representative manuals with extraction ground truth|https://arxiv.org/abs/2509.22186
RAG_STRUCTURED_CHUNKS|rag|Existing page/section chunks|Structure-aware chunks with units and headers|Retrieve complete applicable evidence|Manuals and reviewed support spans|local:src/rag/ingest.py
RAG_QWEN_EMBED|rag|BGE-M3|Qwen3-Embedding 0.6B/4B|Compare evidence retrieval quality|Manual question/support-page suite, exact weights|https://qwenlm.github.io/blog/qwen3-embedding/
RAG_HYBRID|rag|BM25 plus BGE-M3|BM25 plus new dense plus visual rank fusion|Retain exact IDs while adding semantic/visual coverage|Same corpus and judged retrieval queries|local:src/rag/retriever.py
RAG_COLQWEN|rag|ColPali|ColQwen2.5|Test visual pages and tables|Diagram/table questions and weights|https://huggingface.co/vidore/colqwen2.5-v0.2
RAG_QWEN_RERANK|rag|BGE-reranker-v2-m3|Qwen3-Reranker 0.6B/4B|Improve support-passage ordering|Fixed candidate sets and relevant-page labels|https://qwenlm.github.io/blog/qwen3-embedding/
RAG_QWEN3_GENERATOR|rag|Qwen2.5-7B|Qwen3-14B|Compare answer quality with retrieval held fixed|Reviewed QA/evidence and checkpoint|https://arxiv.org/abs/2505.09388
RAG_MINICHECK|rag|DeBERTa NLI|MiniCheck|Check individual claims against supporting evidence|Supported/unsupported labeled claim pairs|https://aclanthology.org/2024.emnlp-main.499/
RAG_TYPED_NUMBERS|rag|Number-occurrence check|Value/unit/setting/context checker|Reject coincidental number matches|Labeled numeric contradictions and unit conversions|local:src/rag/verifier.py
RAG_REVISIONS|rag|Filename filtering and NLI|Explicit revision/applicability metadata|Resolve obsolete and inapplicable evidence|Manual revision metadata and conflict questions|local:src/rag/verifier.py
RAG_ABSTENTION|rag|Fixed thresholds|Calibrated evidence/abstention thresholds|Balance unsupported answers and false refusals|Independent labeled development/evaluation queries|local:src/rag/verifier.py
RAG_CHECKER|rag|Small synthetic QA suite|RAGChecker-style diagnosis plus human review|Separate retrieval and generation failures|Real manual QA with verified supporting passages|https://arxiv.org/abs/2408.08067
ENG_SPLIT_INTEGRITY|engineering|Existing grouped/temporal checks|Hashes, provenance and overlap audit|Prevent incomparable or contaminated comparisons|All campaign dataset/split artifacts|local:src/schemas/splits.py
ENG_REPRODUCIBILITY|engineering|ExperimentLedger|Versioned run manifests and failure records|Reproduce and audit every outcome later|All run configs, versions, logs, metrics|local:src/tracking/ledger.py
ENG_RUNTIME|engineering|Unmatched wall-clock reports|Matched warm/cold latency and peak-memory profiling|Measure deployment cost alongside quality|Fitted finalists on same hardware|local:src/utils/metrics.py
ENG_PROMOTION|engineering|Existing app checkpoints|Shadow comparison and explicit promotion gate|Avoid replacing working models on weak evidence|Completed comparable experiments|local:app/backend.py
RL_CONTEXTUAL_BANDIT|rl|Fixed rules and BO|Contextual bandit for one-step setpoint choice|Investigate adaptive choice with explicit simulator rewards|Validated reward/constraint model or action/outcome logs|https://arxiv.org/abs/1003.0146
RL_OFFLINE|rl|Static predictor and BO|Offline RL policy comparison|Only meaningful for sequential decisions and consequences|Logged state/action/reward/next-state episodes with coverage|https://arxiv.org/abs/2005.01643
RL_SIMULATED_PPO|rl|Fixed policy, random search, BO|PPO in a validated simulator|Investigate sequential optimization without machine access|Validated Markov dynamics, rewards and constraints|https://arxiv.org/abs/1707.06347
""".strip()

BLOCKERS = {
    "DATA_TABDDPM": "No real tabular process dataset is currently present; training on the handwritten simulator cannot validate real-data augmentation.",
    "DATA_REAL_VISION": "Real StitchingNet-Seg dataset is not yet downloaded and provenance/split metadata need inspection.",
    "TEL_CHRONOS2": "Current ASM arrays are isolated 86-measurement seams, not continuous forecasting streams with covariates.",
    "VIS_MASK2FORMER": "Real garment pixel-mask dataset is not yet available locally; synthetic-mask tests would be exploratory only.",
    "FUSION_TRANSFORMER": "Insufficient real paired tabular/telemetry/image records for a meaningful large-fusion-model comparison.",
    "RL_OFFLINE": "No logged state/action/reward/next-state trajectories; static observational rows do not constitute an offline RL dataset.",
    "RL_SIMULATED_PPO": "Current static generator is not a validated sequential environment; its transition/reward design must be specified first.",
}

def build():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for row in ROWS.splitlines():
        ident, area, baseline, candidate, rationale, data, source = row.split("|")
        entries.append({
            "hypothesis_id": ident, "section": area, "baseline": baseline,
            "candidate": candidate, "rationale": rationale, "data_required": data,
            "source_urls": [source], "validation_protocol": PROTOCOLS[area],
            "planned_budget": BUDGETS[area],
            "decision_criterion": "Compare against the strongest matched baseline using paired uncertainty and subgroup metrics; retain only practically meaningful improvements with acceptable calibration/runtime. Exploratory synthetic results never justify factory deployment.",
            "status": "blocked" if ident in BLOCKERS else "not_run",
            "blocker": BLOCKERS.get(ident), "run_artifacts": [], "measured_results": [],
            "evidence_level": "proposed_hypothesis", "priority": "planned",
        })
    payload = {
        "schema_version": 1, "campaign_id": "seamguard_hypothesis_campaign_20261210",
        "created_client_date": "2026-12-10", "hypotheses": entries,
        "notes": ["Statuses are initial planning state. Run summaries are generated separately from result.json files.",
                  "No hypothesis is marked completed merely because historical results or published benchmark claims exist.",
                  "Planned budgets are minimum comparison targets, not fabricated wall-clock estimates; per-run execution config records actual work.",
                  "A dependency or network problem must produce a blocked/failed record, never a silent model substitution."],
    }
    path = OUT / "registry.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing registry: {path}")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    columns = ["hypothesis_id", "section", "baseline", "candidate", "status", "blocker", "data_required", "source_urls", "validation_protocol", "planned_budget", "decision_criterion"]
    with (OUT / "registry.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: "; ".join(v) if isinstance(v, list) else v for k,v in e.items() if k in columns} for e in entries)
    print(f"Registered {len(entries)} hypotheses in {path}")

if __name__ == "__main__":
    build()
