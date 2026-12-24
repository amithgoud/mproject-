# SeamGuard | Blocked experiment retry and decision analysis

**23 December 2026** · [Independent analysis](INDEPENDENT_ANALYSIS.md) · [Project guide](../SEAMGUARD_PROJECT_GUIDE.md)

Two of the eight blocked comparisons produced measurements. Both are development diagnostics. The other six require a change to data, model assets or experimental design. The eight failed trials from the earlier campaign are separate from this request.

## What actually happened

| Experiment | Observed error or missing input | Decision |
|---|---|---|
| TabPFN-3.5 | The worker initially raised FileNotFoundError for the expected safetensors file. The official [checkpoint](https://huggingface.co/Prior-Labs/tabpfn_3_5) was accessible. The download matched the publisher's file digest. | All three synthetic development runs completed. Keep as a research comparator. |
| MinerU2.5 | Original worker required a package, model, reviewed reference and pre-exported pages. The isolated retry first failed importing win32_setctime. | Repaired the missing dependency and ran the [official model](https://huggingface.co/opendatalab/MinerU2.5-2509-1.2B) on three generated pages. Reference strings were checked against PDF text. Independent human sign-off is pending. |
| AD-DINOv3 | The worker unconditionally returns blocked for the official method. It lacks the model-specific adapter, anomaly-aware calibration module and inference implementation. The [authors' repository](https://github.com/Ye-Sk/AD-DINOv3) listed a forthcoming release at review time. | Revisit when code and compatible weights are available. The existing DINOv3 patch bank is a distinct baseline. |
| TabDDPM | No raw process table with actual factory outcomes or independent real holdout. | Obtain labeled lots and reserve later lots before learning an augmentation distribution. |
| Chronos-2 | Only isolated 86-reading arrays with 3,436 normal and 206 anomalous seams. No continuous recordings. | Collect timestamps, machine and recording IDs, known resets, covariates and fault onset. Concatenating files sorted by label would leak outcomes. |
| Fusion transformer | No shared real seam identifiers linking setup, signal and image. | Capture traceable links and modality availability. Use future production lots for validation. |
| Offline RL | No episodes with action, state, next state, reward, terminal flag and policy provenance. | Retain the one-step bandit for simulation. Log actual interventions and audit action coverage before offline evaluation. |
| Simulated PPO | No validated state transition model or delayed response mechanism. | Define wear, maintenance, downtime and defect dynamics and test them against observed trajectories before comparing policies. |

For the last five rows the check was an input and simulator inventory. No fitting was attempted. These are design constraints, not runtime exceptions. Original attempts and logs were preserved under the local campaign directory in `blocked_retry/`. The MinerU retry lives in its own subfolder.

## TabPFN versus the four-member TabICL blend

Each split contains 1,450 synthetic rows from 29 evaluation lots. The analysis checked exact IDs and labels. Each interval is the 2.5th to 97.5th percentile of 1,000 paired lot bootstrap samples for TabPFN minus the blend. Different seeds can reuse development lots.

| Seed | TabPFN macro AP | Blend macro AP | Difference interval |
|---|---:|---:|---:|
| 11 | 0.39411 | 0.39418 | −0.01033 to +0.00938 |
| 22 | 0.38132 | 0.38998 | −0.01959 to +0.00967 |
| 33 | 0.40237 | 0.39753 | −0.00767 to +0.01679 |
| Mean | 0.39260 | 0.39390 | All three include zero |

Mean Brier scores were 0.04117 and 0.04114 respectively. There is no clear win on ranking or calibration. Compare inference cost and recall at the same referral budget before adding complexity.

## Manual extraction

Mean token F1 was 0.99859 for MinerU and 0.99930 for PyMuPDF4LLM. Both reached 1.0 numeric-token F1. Token counts cannot tell whether a number was attached to the correct setting, unit or table row. Keep the current parser. Build a blind human-reviewed benchmark including scanned tables, revisions and diagrams, and score value–unit–setting associations and unsupported answers.

## Follow-up experiment 1 · Which defects leave without review?

Replayed the saved logistic models on the same chronological synthetic development windows. The alternative uses separate 90% split-conformal quantiles for each class fitted only on the preceding calibration block. An ambiguous or empty set requests review. A positive label excluded by a negative singleton is a missed positive without review.

| Policy | Positives covered out of 749 | Unreviewed positive misses | Review decisions out of 11,400 |
|---|---:|---:|---:|
| Fixed marginal | 77 | 376 | 949 (8.32%) |
| Adaptive marginal | 115 | 406 | 742 (6.51%) |
| Class-conditional | 664 | 85 | 5,797 (50.85%) |

Class-conditional sets avoided 321 unreviewed misses at the cost of 5,055 additional review decisions, roughly 16 extra reviews per avoided miss. These are per-label decisions. The workload per garment may be lower if reviews are bundled. Fabric-damage positive coverage improved from 0/125 to 111/125. Class-conditional positive coverage overall was 88.65%, below the nominal 90%. Do not assume the target holds under shift.

## Follow-up experiment 2 · Can we reduce unnecessary alarms?

The 48 policies per seed varied the last observed stitch, consecutive readings required and nominal calibration false-alarm rate. Thresholds came only from normal calibration seams. These examples use all 86 readings and the same 344 normal and 100 anomalous evaluation seams across three training seeds.

| Calibration target | Consecutive readings | Mean recall | Mean false alarms on normals | Mean fraction flagged |
|---|---:|---:|---:|---:|
| 5% | 1 | 79.00% | 31.49% | 42.19% |
| 5% | 5 | 78.33% | 30.43% | 41.22% |
| 1% | 1 | 75.33% | 12.31% | 26.50% |
| 1% | 5 | 75.33% | 11.24% | 25.68% |

Most of the reduction came from changing the calibration target. Requiring five readings alone had a small effect. Even the stricter example missed roughly one in four anomalies and exceeded the original 5% false-alarm goal. The comparison is retrospective. Validate these policies on new recordings before selecting one.

## Recommended order

1. Keep all automatic clearance and hardware actions disabled. Review the 406 excluded positive labels and the 1,238 missed positive images in fabric pair GH.
2. Agree with quality staff on the maximum misses per defect, referrals per shift and tolerable false alarms per 1,000 normal seams. Measure both per-label and per-garment workload.
3. Collect linked production records with consent and appropriate governance. Split by lot, recording and time before tuning. Reserve one future cohort.
4. Compare the two conformal policies and the four alarm examples at fixed operating budgets. Use paired uncertainty by production group. Keep the core tabular blend and simple telemetry mean as baselines.
5. Run a limited shadow evaluation with documented rollback criteria. Revisit sequential control only after the prerequisites in the table are met.

Local reproduction uses `scripts/review_campaign_thresholds.py` in the campaign environment and `scripts/review_tabpfn_retry.py` in the inference environment. Results are in `artifacts/hypothesis_campaign/reports/threshold_review/` and `reports/tabpfn_paired.csv`. The isolated parser script is `scripts/mineru_retry.py`. Its environment and local model cache are required.
