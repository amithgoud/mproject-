# Whole-garment photo screening

This pilot asks whether a front and back photograph can help prioritize inspection of second-hand clothing. There are two independent targets. Each combines minor and major ratings for one defect. A garment can have both. A negative hole label says nothing about other damage.

## Findings on 629 held-out garments

| Validation choice | Correct alerts | Missed | False alerts | Recall | Precision | Accuracy | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Holes · paired | 22 | 12 | 248 | 64.71% | 8.15% | 58.66% | 10.85% |
| Stains · ensemble | 183 | 29 | 270 | 86.32% | 40.40% | 52.46% | 56.17% |

At the validation thresholds, 41.68% of garments without a hole and 64.75% without a stain triggered false alerts. Always predicting no damage for each target would give 94.59% and 66.30% accuracy respectively while missing every positive. Front-only average precision reached 11.03% and 56.23% on the holdout. Neither selected method demonstrated a clear average precision advantage over front-only scoring. The V3 seam benchmark uses different labels, images and metrics. It cannot establish improvement here.

![Precision and recall for each approach](precision_recall.png)

## How to interpret the demo

Open **Garment Photos** in Streamlit and provide two different views of the same garment. Each percentile ranks the score against 622 validation garments. Never use a low rank to clear an item. We explored review cutoffs after seeing the initial errors. Above the validation 90th percentile, 11 of 78 hole alerts and 48 of 76 stain alerts were correct. This missed 23 holes and 164 stains. The page has no connection to automatic line decisions.

## Data and methods

Source credit goes to Nauman et al., RISE, Wargön Innovation and Myrorna, [Zenodo dataset](https://doi.org/10.5281/zenodo.13788681), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via [chibifire's repack](https://huggingface.co/datasets/chibifire/zenodo-second-hand-fashion-v3). This study uses the first six training shards only. The upstream test and gold evaluation splits were left unused.

We processed 7,520 images of 3,760 garments. We required unique garment IDs and dropped 12 pairs with equivalent view features within or across garments. This check cannot rule out near duplicates. Shards 0–3 trained the models on 2,497 garments, shard 4 supplied 622 validation garments, and shard 5 supplied 629 held-out garments. The ordering may introduce distribution shifts. Only 34 held-out garments had a hole rating above none.

Images were oriented, padded to 512 pixels square and normalized. A frozen DINOv3-S/16 encoder supplied class tokens, mean patch features and maximum patch features. We trained six class-balanced logistic heads with training-only standardization and C = 0.001. The front head uses front class and mean features. The paired head averages those features across views. The texture head takes per-channel maxima over patches and views. The ensemble averages the paired and texture scores. Each target uses the highest validation average precision and a validation threshold maximizing recall minus false positive rate. The heads use a convergent optimizer with iteration counts in the training log. No backbone fine-tuning was performed.

The ratings apply to the entire garment. We cannot infer defect location, distinguish open seams from tears or validate phone snapshots from these results. Next collect close-ups linked to both full views with boxes for holes, tears, open seams and stains. Keep each garment and capture session in a single split. Test high-resolution patch detection on a fresh collection before considering any acceptance decision.

## Reproduction

Use the project training environment with PyArrow, timm, safetensors, CUDA and the existing DINOv3 weights at `artifacts/external_vision/dino/model.safetensors`. Run from the repository root in PowerShell. Clear or move old feature caches before changing inputs or preprocessing.

    $base = "https://huggingface.co/datasets/chibifire/zenodo-second-hand-fashion-v3/resolve/1975649e0a779890a74018a995a8fb0732249caf"
    foreach ($i in 0..5) {
        curl.exe -fLsS "$base/data/train-0000$i-of-00039.parquet" -o "artifacts/shf$i.parquet"
        if ($LASTEXITCODE) { throw "Download failed" }
    }
    .\.venv\Scripts\python.exe -u -X utf8 pipelines/p0_terminal.py garments
    .\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py

Features are checkpointed every 12 pairs. The local heads, reference scores and logs live under `artifacts/garments`. Only aggregate results are published.

[Split counts](splits.csv) · [All eight comparisons](results.csv) · [Exploratory review thresholds](review.csv)
