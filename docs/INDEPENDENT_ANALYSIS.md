# SeamGuard-Omni | Independent evidence review

**23 December 2026 • Independent campaign review**

See the [retry and threshold experiments](BLOCKED_RETRY.md) for the subsequent TabPFN and MinerU results and a retrospective test of the class-conditional policy proposed below. The original analysis below describes the campaign before those retries.

Keep the serving models unchanged. The next investment should be a controlled validation of **missed defects and false alarms**. Several strong ranking scores hide poor decisions at the actual operating thresholds. The most promising improvement for a new validation run is modality dropout on linked records. The clearest evidence against immediate deployment comes from the fabric-damage and early-warning tests.

## Decisions that matter most

| Decision | Evidence from saved outputs | Next test |
|---|---|---|
| Stop automatic clearance based on the adaptive prediction sets | Overall coverage was 90.39%, yet **0 of 125 fabric-damage positives** were covered. | Test class-conditional sets and a separate missed-defect policy on a fresh time block. Record every missed positive and every referral. |
| Keep live seam alarms in shadow mode | A nominal 5% calibration false-alarm target produced **31.49%** false alarms on held-out normal seams. | Split by recording, tune the alarm policy on calibration sequences and evaluate once on later recordings. |
| Retain the simple ensemble as the benchmark | Neither the telemetry stacking advantage nor the tabular TabICL blend advantage was clear under paired resampling. | Measure ensemble latency, calibration and cost at a fixed recall alongside the simplest competitive model. |
| Continue the visual transfer study | Frozen DINOv2 averaged 40.56% accuracy and D-FINE Nano averaged 28.13% mAP50. Both remain weak across unseen fabrics. | Re-score boxes with a shared evaluator and compare defect-level misses across additional independent fabric groups. |
| Preserve human review | The only linked multimodal gain is from synthetic data. The optimization gain is uncertain. | Collect linked real examples before considering any operational changes. |

## 1. Reliability and the hidden cost of errors

The three rolling development windows contained 11,400 distinct record–defect pairs, including 749 positives and 10,651 negatives. Each record has four possible labels. These counts describe label decisions, not independent garments.

| Metric | Fixed sets | Adaptive sets |
|---|---:|---:|
| Overall coverage | 88.27% | 90.39% |
| Coverage among negatives | 93.76% | 95.66% |
| Coverage among positives | 10.28% | 15.35% |
| Overall review rate | 8.33% | 6.51% |
| Review among positives | 39.52% | 32.98% |

Of 749 positive labels, the adaptive method included the true class in 115 cases. It excluded the true class in 634 cases, including 228 flagged for review and **406 unflagged errors**. The latter represent 54.2% of all positives. Inspecting the four targets separately shows 97/313 skipped stitches covered, 16/179 open seams, 0/125 fabric damage and 2/132 uneven stitches. The aggregate target is dominated by the much larger negative class.

Coverage is the fraction of sets containing the true label. It is distinct from the sensitivity of a particular decision policy. The unflagged-error count uses the actual stored review field. A deployment review should separately define what happens for empty sets, ambiguous sets, positive singletons and negative singletons. Select a tolerable missed-defect rate by defect type with quality staff. Use held-out calibration data to set the policy and check its upper uncertainty bound on later lots. Where positive examples are too sparse, require human review and gather more labels.

## 2. Real sensor evidence

The evaluation block includes 444 seams, 100 anomalous and 344 normal. Calibration includes 46 anomalous and 344 normal. Thus observed anomaly prevalence rises from 11.79% to 22.52%. The complete collection contains 206/3,642 anomalous seams, about 5.66%. A threshold tuned in one population could create a very different workload elsewhere.

| Whole-seam model | Mean average precision | Mean Brier score |
|---|---:|---:|
| Seven-model stack | 0.84286 | 0.07474 |
| Mean of the same family | 0.84167 | 0.07666 |
| LSTM | 0.83144 | 0.09032 |
| TCN | 0.78430 | 0.08987 |

MultiRocket achieved 0.82883 AP, the local TS2Vec variant 0.75382 and MOMENT 0.73031. Higher AP means better ranking. Lower Brier score means smaller squared probability errors. The small stack advantage over averaging was 0.00119 AP. Exploratory paired seam resampling put the seed 11 difference between −0.00493 and +0.00952. The other two intervals also crossed zero. Both ensemble files contain labels in matching order but lack explicit IDs, so a row-order assumption remains. Add IDs to future exports.

The prefix TCN caught 78, 79 and 80 of 100 anomalous seams across three seeds. It incorrectly flagged 118, 94 and 113 of 344 normal seams. Mean workload reached 42.19% of evaluation seams. Median first alarm was stitch 10, the first monitored stitch, in every run. Check the baseline normalization and startup transient before interpreting this as early detection. Fault-onset times are unavailable. At 5.66% prevalence, if sensitivity and false-positive rates stayed constant, only about **13% of alarms** would correspond to faults. This calculation illustrates prevalence sensitivity, not an estimate of production performance.

Compare minimum prefix lengths, consecutive exceedances and hysteresis using separate calibration recordings. Preserve the same sensitivity or alert budget across policies. Log alarms per 1,000 normal seams, missed anomalies, earliest usable detection and operator workload. Require recording IDs before interpreting repeated seams as independent evidence.

## 3. Tabular prediction and fusion

The earlier leaderboard omitted a competitive four-member blend. The synthetic development results below include the holdout blends alongside the general stack.

| Candidate | Mean macro AP | Mean Brier |
|---|---:|---:|
| Core plus TabICLv2 | 0.39390 | 0.04114 |
| Core blend of engineered logistic, CatBoost and LightGBM | 0.39280 | 0.04122 |
| General stack | 0.39179 | 0.04543 |
| General mean | 0.39149 | 0.04127 |
| TabICLv2 alone | 0.39060 | 0.04135 |
| Engineered logistic alone | 0.38961 | 0.04139 |
| Reference TabM | 0.38903 | 0.04157 |
| Reference FT-Transformer | 0.36492 | 0.04240 |

Adding TabICL to the core changed AP by +0.00424, +0.00037 and −0.00133. Corresponding approximate 95% paired lot-bootstrap intervals were [−0.00459, 0.01111], [−0.00874, 0.01104] and [−0.00384, 0.00106]. The blend fitted weights on a calibration holdout. Repeat with grouped out-of-fold weights and separate calibration. Use the same unseen lots for all alternatives. The general stack's weaker probability calibration deserves investigation even if its ranking looks competitive.

### Where fusion helped

The historical temporal evaluation uses 2,400 synthetic rows. Dropout increased mean macro AP from 0.42807 to 0.48367. The three recorded paired intervals for the gain all had lower endpoints above +0.023. The following figures average each subgroup across seeds.

| Available extra inputs | Rows | Setup alone | Modality dropout |
|---|---:|---:|---:|
| Neither | 1,189 | 0.4385 | 0.4385 |
| Telemetry only | 849 | 0.4404 | 0.4874 |
| Image only | 211 | 0.3933 | 0.5252 |
| Both | 151 | 0.4472 | 0.7392 |

The largest gain occurs on the smallest subgroup. AP is nonlinear, so these rows should not be averaged to recover overall AP. Half the records have no extra signal. Test whether the availability pattern itself predicts defects, and whether the gain survives random masking and realistic outages. Recheck on linked real seams where availability was recorded before outcomes. Standalone image and sensor collections cannot be combined by matching row numbers.

## 4. Real-fabric inspection

The three evaluated fabric pairs were AB, DE and GH. Each pair also changes the seed. Differences between runs include both training variability and fabric shifts.

| Method | AB | DE | GH | Mean |
|---|---:|---:|---:|---:|
| Frozen DINOv2 accuracy | 36.0% | 44.5% | 41.2% | 40.56% |
| DINOv3 classifier accuracy | 31.6% | 42.0% | 42.7% | 38.78% |
| D-FINE Nano mAP50 | 28.1% | 29.9% | 26.4% | 28.13% |
| YOLO11s mAP50 | 26.4% | 19.7% | 20.3% | 22.12% |
| YOLO11x mAP50 | 17.7% | 9.1% | 18.9% | 15.23% |

DINOv3 wins accuracy on GH. D-FINE led all three detection folds but used 384-pixel inputs, while YOLO used 320. D-FINE excluded DEIM. Require equal resolution and identical evaluation code before attributing differences to architecture. Whole-image and tiled evaluations of the same YOLO weights used a separate scoring path. Within that matched comparison, tiling lowered mAP50–95 on all six runs. Deprioritize it until a small-object subgroup supports the added cost. Mask2Former defect IoU was 0.2839.

**Anomaly ranking hides a serious threshold failure.** The local AnomalyDINO variant achieved 0.9011 image AP, 0.6923 image AUROC and 0.1193 binned pixel AP. The image sets were already 77.4%, 80.4% and 78.0% positive. Their prevalence supplies a much higher AP reference than a rare-defect factory line would have.

| Fabric pair | Evaluation positives | Recall at validation threshold | False-positive rate |
|---|---:|---:|---:|
| AB | 1,272 | 10.3% | 0.8% |
| DE | 1,133 | 65.9% | 44.2% |
| GH | 1,238 | 0.0% | 0.0% |

On GH, the selected threshold detected none of the 1,238 positive examples despite 0.919 image AP. This is a threshold transfer failure. Recalibrate using independently collected normal examples for a new fabric and separately test on later production. Do not select a new threshold using these three evaluation pairs. Keep the DINOv3 feature bank distinct from the unavailable specialized AD-DINOv3 model.

The overlap report showed no exact cross-partition matches on these folds. Perceptual-hash overlaps between training and evaluation were 4, 0 and 21. They are review candidates, not proof of leakage. Audit related crops and adjacent frames, cluster by source roll or recording, and reserve a fresh holdout after selecting a model.

## 5. Search, proposed edits and manuals

- Synthetic search compared 24 evaluations per context. The trust-region SCBO variant averaged 0.01909 regret versus Sobol at 0.02132. It won 14 contexts, tied six and lost ten. A paired context-bootstrap interval for the mean reduction was [−0.00205, 0.00639]. Keep Sobol as a low-cost reference. Use more independent simulator worlds before claiming a search advantage.
- Mean net benefit versus predictive recourse was +0.00217 for structural simulation, −0.00072 for probabilistic recourse and −0.01272 for the cross-model acceptance rule. These values depend on an illustrative intervention cost. Evaluate costs, feasibility and abstentions with operators before drawing operational conclusions.
- On 22 supported synthetic questions BGE-M3 retrieved the top passage in 21 cases versus 15 for Qwen3 embedding 0.6B. BGE reranking got 22 versus 21 for Qwen3 reranking. A single question changes the percentage by 4.55 points. Retain BGE provisionally. Add reviewed real manuals, revision-conflict questions, unanswerable requests and numeric-unit checks. Retrieval success does not establish answer accuracy.

## 6. Action order and audit trail

1. **Hold promotion.** Review the 406 unflagged positive exclusions, zero fabric-damage coverage, GH threshold failure and prefix workload first. Treat unresolved cases as review-only.
2. **Recover missing comparisons.** Fix the shared Triton dependency for ColQwen and Qwen generation, then resolve RF-DETR's missing kernel before rerunning matching weighted-box fusion. A failed dependency carries no performance score.
3. **Collect independent evaluation units.** Prioritize recording IDs, roll IDs, timestamps, onset annotations, linked setup and image records, and current reviewed manuals. Preserve original provenance and use a locked chronological test.
4. **Define acceptance before testing.** Specify a maximum missed-defect rate, allowed referrals, latency and cost for each use case. Compare fixed operating points on matched IDs. Require uncertainty by production group, calibrated scores, a human review path and rollback tests.
5. **Run a limited shadow evaluation.** Compare DINOv2 and DINOv3, D-FINE against YOLO11s, the simple telemetry mean against stacking and LSTM, and dropout fusion against setup-only predictions. Recommendations remain advisory.

**Reconstruction method.** This review used only the stored campaign results. Files are relative to `artifacts/hypothesis_campaign/` in the experiment workspace. Per-run numbers come from `runs/*/result.json`. Means are unweighted across the three seeds unless explicitly pooled. Additional sources are `CAL_ADAPTIVE_CONFORMAL_seed*/stream.csv`, `TEL_PREFIX_ALARMS_seed*/first_alarm.csv`, `AD_ANOMALYDINO_LOCAL_seed*/scores.csv`, `FUSION_DROPOUT_seed*/availability.csv`, `BO_*_seed*/regret.csv`, `reports/shadow.csv` and `reports/vision_overlap.csv`.

The new exploratory intervals use paired percentile resampling, random seed 23, 1,000 replicates per tabular or telemetry fold and 5,000 for search. Tabular resampling used 29 lots per split after checking IDs, labels and lot membership in both saved prediction files. Sensor resampling uses individual seams and cannot account for unrecorded dependence. Search resampling uses the 30 seed–context pairs, which share three worlds. All intervals condition on the fitted models and omit selection and multiple-comparison adjustments. They support prioritization only. No model was trained or deployed during this review.
