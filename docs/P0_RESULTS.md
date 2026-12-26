# SeamGuard P0 reliability experiments

26 December 2026 • Development evaluation • No deployment changes

**Keep the current deployment unchanged.** No tested approach met the joint operating targets. The most useful finding was that references from a new fabric can reduce false alarms, but the classifier then misses more defects. A second concern is that a review budget per defect decision can hide a much larger workload per garment.

## Missed defects and human review

We used 2,850 distinct synthetic process rows from three chronological evaluation windows, each with four binary decisions. Of 11,400 decisions, 749 were positive. Each training window contributed its last 20% of lots for Platt calibration. Separate calibration lots set the decision thresholds. Evaluation lots were disjoint from both within each window.

We trained logistic regression and LightGBM with and without cost weights, plus four MLP variants using standard, weighted, effective-number balanced and asymmetric losses. Each MLP used two hidden layers of 64 and 32 units, four outputs, AdamW at 0.002, batches of 256 and 30 fixed epochs. There were 24 fits across windows and six policies per model.

| Model and policy | Direct hits | Positive referrals | Missed | False alarms | All decisions referred | Rows with any referral |
|---|---:|---:|---:|---:|---:|---:|
| Logistic, expected cost |132|290|327|33|12.71%|1,081|
| Logistic, budgeted review |377|148|224|631|21.90%|1,836|
| Weighted LightGBM, weave thresholds |354|320|75|539|64.98%|2,769|

The budgeted logistic policy had the fewest misses among variants referring at most 25% of decisions. It directly detected 50.33% of positives. Even if reviewers catch every referred defect, coverage reaches only 70.09%. Some 64.4% of rows still require review. It missed 33 of 125 fabric damage cases and 70 of 132 uneven stitches. No uneven stitches were referred under this cost allocation. A per-class minimum and a row-level workload constraint deserve testing.

The fewest misses overall gave 674/749 or 89.987% alerted or referred, just below 90%. Fabric damage reached 110/125 or 88%. Class-conditional sets used a 10% per-class error target and referred both ambiguous and empty sets. Selective rules used a 5% negative tail and 10% positive tail. Weave thresholds fall back to pooled thresholds below 20 positives. These empirical targets can drift. The budget rule estimates its cutoff on calibration data and cannot enforce a fixed future workload.

Illustrative miss costs were 10 for skipped stitches, 15 for open seams, 25 for damage and 5 for uneven stitching, versus 2 per false alarm and 1 per referral. Validate them with inspectors. Calibration reduced weighted logistic Brier error from 0.0755 to 0.0476, but ordinary logistic changed from 0.0472 to 0.0474. Lower is better.

[All 48 combinations](p0/reliability.csv) · [Review trade-off and training curves](p0/evaluation.png)

## Telemetry alarms

We replayed nine policies on saved real ASM TCN prefix scores for three seeds and three calibration false-alarm budgets. Each evaluation contained 100 anomalous and 344 normal seams. Results are means across seeds. The lowest observed false-alarm rate was 10.85% with end-only scoring at a 1% calibration budget and 74.33% recall. This gives no advance warning. The highest recall was 82% from immediate scoring starting at reading 10, with 43.60% false alarms. Neither target of 90% recall and at most 5% false alarms was reached. Investigate calibration versus evaluation seam distributions before tuning persistence again.

[All alarm settings](p0/alarms.csv) · [Alarm trade-offs](p0/alarm_tradeoffs.png)

## Dynamic ensembles

On matched synthetic development predictions, TabPFN 3.5 averaged 0.3926 average precision, uncertainty weighting 0.3922, fabric weighting 0.3919, stacking 0.3917, the earlier eight-member mean 0.3915 and dynamic gating 0.3802. Average precision measures ranking. It is not accuracy. Overlapping splits and small differences provide little reason to replace the current ensemble. This experiment used different splits from the missed-defect experiment.

[All models](p0/ensemble.csv) · [Comparison](p0/comparison.png) · [Paired comparisons](p0/paired.png)

## Adapting to new fabrics

StitchingNet-Seg development folds covered A, B, D, E, G and H. Each fabric had a fixed reference pool of verified normal images, separate from query images. We repeated nested draws 30 times per fabric. The draws share queries and are not independent trials. Fabric D had only 78 normals, so the six-fabric comparison stops at 50. The 100-image comparison excludes D at every size.

Shifting cached DINOv3 embeddings by the difference between target and training normal means improved eight-class accuracy from 40.71% to 54.44% with 50 references. The false-alarm rate fell from 71.32% to 7.30%, but binary defect recall fell from 91.41% to 70.74%. On five matched fabrics, 50 to 100 references changed accuracy from 54.14% to 54.18%. The 70% multiclass target remains unmet. Binary DINOv2 and DINOv3 bank thresholds and the DINOv3 normal prototype address a different task. The five-shot prototype reached 87.83% recall with 39.68% false alarms. Normal-only reference removal changes query prevalence, so these accuracies should only be compared on matched queries.

[Six fabrics](p0/vision.csv) · [Five matched fabrics](p0/matched100.csv) · [Adaptation curves](p0/adaptation.png)

## Next decision

Collect independently labeled normal and defective examples from new lots, machines and fabrics. Set an inspector-approved review budget per garment and minimum recall per defect. Select thresholds on calibration lots, freeze them and measure direct recall, referrals, confirmed misses and false alarms on a later untouched lot. Keep automatic clearance disabled for experimental policies.

## Reproduction

From the repository root in a maximized PowerShell window run `.\.venv\Scripts\python.exe -u -X utf8 pipelines/p0_terminal.py`. This requires the local synthetic parquet, prior campaign splits, model predictions, ASM prefix scores, cached DINO embeddings and anomaly scores. Only load trusted local model files. The alarm and vision runs reuse existing models. The ensemble run fits combinations on stored predictions. Checkpoints, per-window predictions, events and detailed reports remain under `artifacts/p0/`. Neural checkpoints update every epoch with snapshots every ten epochs. The dashboard waits for Enter at completion.
