# Serial campaign | 17 December 2026

The user authorized training and evaluation in order. Serving checkpoints remain separate. The [coverage ledger](../artifacts/hypothesis_campaign/reports/coverage.md) separates runnable work from registered research ideas. A scheduled row can be a partial comparison. The [queue](../artifacts/hypothesis_campaign/queue.json) lists jobs. Each job can include several trials. The queue continues after individual failures. Read [events](../artifacts/hypothesis_campaign/queue_events.jsonl), trial result.json and queue_logs together.

## Live files

Under [artifacts/hypothesis_campaign](../artifacts/hypothesis_campaign/), campaign_state.json gives the current job and worker PID. runs/<trial>/progress.json shows the model, seed, phase and latest metrics. Use [the read-only monitor](../scripts/campaign_monitor.py) for a full-window display. Closing it leaves training active.

- [Trial table](../artifacts/hypothesis_campaign/reports/trials.csv) and reports/<trial>/ contain training history, plots and task-specific diagnostics. The recorder checks for changes every ten seconds. Some plots need finished evaluation predictions. Detector plots and labels are in the detector trial. The coverage ledger refreshes at job boundaries.
- [Dataset distribution](../artifacts/hypothesis_campaign/reports/dataset.png), [overlap checks](../artifacts/hypothesis_campaign/reports/vision_overlap.csv) and manifest snapshots document the available evidence. The initial audit covers 10,836 images, 134 repeated copies and 65 exact duplicate groups spanning publisher partitions. Equal perceptual hashes need manual review. The official test partition is reserved. Seeds 11, 22 and 33 rotate evaluation fabrics AB, DE and GH, with validation C, F and I respectively. Report run variation as combined fold and seed variation.
- Each classifier keeps best.pt, latest.pt and every tenth epoch. Telemetry neural models use last.pt, best.pt and ten-epoch snapshots. The detectors keep periodic copies and best weights. The QLoRA worker saves every five optimizer steps and at epoch boundaries. Individual tree and library fits checkpoint at completed output heads or fit boundaries. An interrupted single fit may need to repeat.
- Image novelty diagnostics reuse familiar fabrics and can be optimistic. The one-step bandit uses simulated data. The chatbot evaluates loss on research text, which does not measure answer accuracy. No experiment should automatically replace serving artifacts.

## Recovery

The continuation queue uses `--continue` to wait for the previous writer, then run reliability, fusion, manual evidence diagnostics, the six detector trials and tiled evaluation. `--research` selects the first three stages and `--detectors` selects detectors and tiling only. The inventory marks a row recorded as soon as a trial status exists, including failed and running attempts. Consult the trial status column before counting completions.

The separate milestone watcher in scripts/campaign_milestones.py previews without arguments. With explicit push authorization, `--watch-publish QUEUE_PID` follows only that queue. Each completed three-fold detector family and the final six tiled comparisons produce one new Markdown file under docs. It stops on branch or remote divergence, staged work, an existing target file, a queue change or a stale job. No weights, individual predictions or raw logs are included.

Before restarting, verify that neither a queue nor a training child remains active. The queue takes an exclusive Windows file lock. Launch from the project root with `.\.venv\Scripts\python.exe scripts/campaign_queue.py`. It revisits the plan, skips completed trials where supported and resumes compatible local checkpoints. Preserve failed logs and incompatible runs before retrying. The internal handover option is for a controlled queue change only. A file named pause_after_job in the campaign directory requests a stop between jobs. A restart requires that pause request to be cleared first.

For reporting only, use the same Python environment with scripts/campaign_plots.py --once, scripts/campaign_inventory.py --once or scripts/campaign_audit.py. Avoid duplicate report writers while the queue is active. Plots summarize development runs. Check that split IDs and populations match before drawing conclusions.
