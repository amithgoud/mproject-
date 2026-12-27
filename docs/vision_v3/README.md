# SeamGuard Vision V3 · Garment seam classification

We completed 48 epochs across six fits and compared 15 methods on the same seam crops. **The hybrid is the strongest candidate for a supervised pilot with verified normal references.** It improves exact classification by 15.48 percentage points over V2, raises defect recall by 7.06 points and cuts false alarms by 9.69 points. It needs 25 verified normal examples from each target fabric.

| Method | Eight-class accuracy | Macro F1 | Defect recall | False alarms on normals |
|---|---:|---:|---:|---:|
| V2 baseline | 59.17% | 56.64% | 74.05% | 10.66% |
| DINOv2 with flip averaging | 70.82% | 68.25% | 91.84% | 34.66% |
| DINOv3 with flip averaging | 69.35% | 67.59% | 95.81% | 42.22% |
| Equal average with flips | 75.93% | 73.97% | 93.42% | 32.55% |
| Hybrid | 74.65% | 73.53% | 81.10% | 0.97% |

The equal average gave the highest exact accuracy and beat V2 on all six fabrics. It missed 246 defects and flagged 147 normal controls. The hybrid missed about 717 defects and flagged about four normal controls per draw. V2 missed about 949 and flagged about 47. The high proportion of defective queries makes accuracy alone a poor guide to the workload on a production line.

The hybrid improved accuracy on five fabrics. H slipped from 67.78% to 67.68%. Fabric A remained difficult at 52.47% accuracy. The hybrid called roughly 217 of 508 thread-sagging examples normal and identified just 51.10% by the correct class. Its next weakest classes were overlapped stitch (52.01%) and skipped stitch (53.44%). Prioritize these cases and fabrics A and H in a new blind evaluation. Keep human review for uncertain cases. Whole-shirt phone photos require a separate evaluation with representative examples and appropriate labels.

![Accuracy and error rates](results.png)

![Learning curves](epochs.png)

## Evaluation protocol

This is an exploratory comparison on the six previously studied StitchingNet-Seg fabrics. The official test set stayed reserved. We reused development splits, so these numbers require confirmation on a fresh independent collection. Each fold trains on eight other fabrics, validates on C, F or I and evaluates AB, DE or GH respectively. Seed and fabric change together.

The 4,089 evaluation queries contain 3,643 defective images and 446 normal controls. Each method faced identical query IDs. Exact accuracy requires the right one of eight classes. Binary recall counts any non-normal prediction on a defective image. False-positive rate counts a non-normal prediction on a normal control. Rates average the six fabrics equally over 30 reference draws. Counts sum queries first, then average the draws. Direct models use no support images, so their predictions repeat across draws. The draws are dependent. Fabric D has only 28 normal queries.

## What changed

The V2 baseline joins frozen DINOv2 and DINOv3 embeddings after subtracting a fabric-specific normal mean. We recovered this head and compared all 180 fabric-by-draw rows with the previous report. The V3 backbones update all trainable layers on real images. Both combine a class token with the average patch embedding and apply layer normalization, dropout 0.15 and a linear classifier. Random horizontal flips, brightness and colour changes, occasional grayscale conversion and label smoothing of 0.04 discourage visual shortcuts.

- DINOv2-S/14 uses 224-pixel images and initial backbone learning rate 0.00002.
- DINOv3-S/16 resizes inputs to 256 and starts at 0.00001. Its auxiliary head predicts which of the 16 × 16 patches overlap annotated damage. The objective adds one quarter of the binary mask loss with positive weight four. Only training masks are used. This is image classification with auxiliary supervision. We did not benchmark localization here.
- Each run uses eight epochs, batch size 64, AdamW with weight decay 0.03, head learning rate 0.001, cosine decay, gradient clipping at one and BF16 autocasting. We select the first highest validation accuracy and retain the best weights and latest resumable state. Because several factors differ, this experiment does not isolate the causal effect of mask supervision.

## How the ensembles work

The suffix **tta** means averaging predictions on the original and its horizontal flip. **mean_tta** gives equal weight to the two resulting distributions. **linear** and **centroid** use concatenated, flip-averaged features from both fine-tuned encoders. They subtract a verified normal mean for each fabric and divide by training scales. The linear head is logistic regression with C = 0.01. Centroid scoring uses scaled negative squared distances.

**validation_blend** fits nonnegative weights summing to one on the validation fabric, using log loss with a fixed penalty toward equal weights. That same fabric selects the checkpoints. **new_mean** averages the logistic and mean_tta outputs. **hybrid** averages the logistic, previous head and mean_tta outputs. **two_stage** uses the logistic normal probability and divides the remaining mass according to the mean_tta defect scores. **mixed_gate** uses the average of the baseline and logistic normal probabilities, then the new_mean conditional defect scores.

The two **screen** rules retain direct defect calls only above a 10% nominal normal-tail threshold estimated from 25 verified normal images per draw. These are experimental decisions. They do not certify that a garment is safe to pass. We added the screening and two-stage comparisons after observing preliminary DINOv2 results. None of the evaluation labels was used to fit the ensemble weights.

## Files and reproduction

[Model comparison](results.png) · [Learning curves](epochs.png) · [All rates](summary.csv) · [Counts](counts.csv) · [By fabric](by_fabric.csv) · [By class](classes.csv) · [Selected epochs](checkpoints.csv) · [Validation weights](weights.csv) · [Training log](epochs.csv) · [All draws](draws.csv)

Run from the repository root with the existing local checkpoints, audited archive, DINO weights, prior fold caches and P0 and V2 results. Use a maximized Windows terminal.

    .\.venv\Scripts\python.exe -u -X utf8 pipelines/p0_terminal.py vision_v3
    .\.venv\Scripts\python.exe scripts/export_vision_v3.py
    .\.venv\Scripts\python.exe scripts/model_inventory.py

All intermediate models, probability arrays and logs remain in `artifacts/vision_v3`. The queue skips completed fits and resumes interrupted training from the latest compatible epoch. The ledger displays the experimental results separately from the original upload classifier. These eight classes still have no dedicated hole, tear or open-seam labels.
