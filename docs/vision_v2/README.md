# Vision V2 development results

Open **Model Ledger → Vision V2** for the three comparisons. Under **Telemetry and Vision → Mode 3**, the upload tool accepts a manual crop to remove borders or focus on a seam. It displays numbered candidate regions and requires human review. The upload classifier still has five synthetic-data categories. It cannot identify a hole or open seam by name. The 60% top-score and 15-point margin warnings are display heuristics. No rule authorizes clearance.

## DINO classification

Nine 128-unit neural heads trained for 30 epochs each on cached, frozen DINOv2 and DINOv3 embeddings, separately and concatenated. Each training fabric was centered using its normal images. The held fabrics used 25 verified normal references per draw, excluded from scoring. We repeated inference across 30 saved draws on each of six fabrics. The same images appear across draws, so they are not independent trials. Metrics are unweighted fabric and draw means. No backbone was fine-tuned.

| Method | Eight-class accuracy | Macro F1 | Binary recall | False alarms |
|---|---:|---:|---:|---:|
| DINOv2 |55.92%|53.52%|76.47%|10.19%|
| DINOv3 |54.55%|52.63%|70.99%|12.96%|
| Concatenated features |59.17%|56.64%|74.05%|10.66%|
| Mean class scores |58.37%|56.70%|70.68%|5.31%|

The earlier [DINOv3 centering comparison](../p0/vision.csv) achieved 54.16% at the matched 25-reference setting. The combined head gained 5.01 percentage points of accuracy while increasing false alarms from 7.99% to 10.66%. Keep this change experimental. These are previously explored development splits, with possible near duplicates. New production lots and whole-garment photos need separate tests.

[Training loss](learning.png) · [Epoch data](epochs.csv) · [All reference draws](repeat_folds.csv) · [Comparison](repeat.png). The heads files report only the first reference draw.

## Detector

The old code passed an RGB NumPy array to a BGR interface. The demo now sends PIL RGB directly. We compared 24 images per class per fabric for eight classes and six fabrics. Of 1,152 development images, 144 were normal. Any non-normal YOLO box at confidence 0.15 counted as an image flag, regardless of location or class. This is a screen for detection activity, not mAP or proof of localization.

[All detector settings](detector_summary.csv) · [Fold counts](detector_folds.csv) · [Graph](detector.png)

The demo detector at 256 pixels flagged 7.94% of defective images, versus 6.94% before the correction. Neither setting flagged a normal image on this sample. The 1024 setting produced 74.31% false alarms. On separately trained real-data detectors at 256, correcting channel order reduced false alarms from 35.42% to 20.83% and recall from 65.58% to 57.64%. The centered crop retained 75% of each dimension. These are already cropped seams, so this does not establish performance on whole shirts.

## Dinomaly

We fitted upper-tail thresholds to validation normal images, using rank ceil((n+1)(1-alpha)), then tested on held fabrics. At a 5% target, false alarms averaged 6.09% and recall 24.20%. The demo therefore continues to display the raw distance without treating it as a probability or a decision threshold.

[Thresholds](anomaly_folds.csv) · [Graph](anomaly.png)

## Reproduction and remaining work

Run from PowerShell at the project root with the existing local datasets, model checkpoints, campaign feature caches and P0 reference draws.

    .\.venv\Scripts\python.exe -u -X utf8 pipelines/p0_terminal.py vision_v2 detector heads anomaly repeat

Run RF-DETR and then weighted box fusion per fold with the separate command below. It uses the existing local weights and native attention. Successful folds are skipped. Training resumes from the latest compatible epoch checkpoint. Previous failure logs may remain after a retry. Use the live queue and progress file for current state. Run one queue at a time.

    .\.venv\Scripts\python.exe -u -X utf8 pipelines/p0_terminal.py vision_v2 rf

Vision diagnostics write to `artifacts/vision_v2`. RF-DETR and fusion checkpoints and metrics use `artifacts/hypothesis_campaign/runs/VIS_RFDETR_seed*` and `VIS_WBF_seed*`. The console shows training batches, epoch loss and validation scores. The detector budget is 60 epochs per fold with early stopping. Pending tasks include validating detector fusion, acquiring garment-level annotations for holes, tears and seam separation, and comparing learned segmentation on whole garments. The dataset used here contains no distinct labels for those three defects.
