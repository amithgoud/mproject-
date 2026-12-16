# SeamGuard hypothesis campaign

This campaign tests candidate changes independently before any production checkpoint is replaced. The user requested multiple testing/recording agents, sufficient training time, saved results for later analysis, and explicit RNN/RL exploration. The full inventory is `artifacts/hypothesis_campaign/registry.json` (also exported as CSV).

## Reading the evidence

| Artifact | Meaning |
| --- | --- |
| `registry.json` / `registry.csv` | Every hypothesis, baseline, candidate, rationale, source, data prerequisites, planned budget, protocol, decision criterion and status. |
| `summary.json` | Machine-readable index of actual result and progress records; refreshable. |
| `results.csv` | One measured/attempted trial per row, including model, seed, metrics, source and failures. |
| `historical_baselines.json` | Earlier measured runs copied from source files. These are context, not matched new comparisons. |
| `runs/<trial>/result.json` | Final outcome of an individual experiment. Source logs, predictions, split IDs and configuration should accompany it. |
| `runs/<trial>/progress.json` | Current model, epoch/maximum epochs, training loss, validation metric, elapsed time and status for the terminal monitor. |
| `causal_rl/` | Earlier CPU comparison of LinearDML and CausalForestDML; attempted contextual-bandit runs and explicit failure traces. |

Refresh the index without retraining:

```powershell
.\.venv\Scripts\python.exe scripts\summarize_hypothesis_campaign.py
```

`--check` validates and summarizes source records without rewriting the index. JSON index updates use a temporary file followed by replacement, so monitors need not read partially written files.

## Status definitions

- `not_run`: listed but not yet attempted.
- `ready`: prerequisites acquired; downstream quality comparisons have not completed.
- `running`: an active progress/stage record exists. A stale record must be checked against its process before assuming work continues.
- `partial`: some measured trials exist, but the planned comparison is incomplete or a related attempt failed.
- `completed`: the declared comparison completed. This is **not** a promotion decision or a claim that the candidate won.
- `failed`: execution failed; error evidence is saved and is not converted to an accuracy score.
- `blocked`: a specific prerequisite is absent. Installable packages and downloads are tasks to resolve, not scientific evidence against a model.

The per-run executed configuration is authoritative about actual epochs, seed count, batch size, selection rule, data, time and hardware. Planning budgets in the registry are targets, not proof of work completed.

## Comparison protocol

1. Freeze and save splits before model selection. Fit preprocessing on training data only. Keep early-stopping and calibration data separate from evaluated data.
2. Use identical development splits and comparable tuning budgets for baseline and candidate. Keep raw per-example predictions for paired analysis.
3. Give neural training a meaningful convergence budget and record full curves, selected epoch and stopping reason. A successful one-epoch smoke test is only an engineering check.
4. Target at least three matched seeds for shortlisted comparisons. Compare ensembles against their strongest member and fit ensemble weights only on out-of-fold/development predictions.
5. Report class/fabric/style subgroups, uncertainty and deployment cost. A single aggregate accuracy number is inadequate for rare defects.
6. Keep historical tests already inspected during model decisions separate from a new untouched confirmatory test.
7. Do not replace production artifacts automatically. Promotion requires review of quality, calibration, runtime, reproducibility and real-data validity.

## Data and interpretation boundaries

- The Stage-1 process data and existing garment images are synthetic. Results on them measure the simulator, including its shared assumptions with hand-engineered features.
- Real ASM telemetry has 86 measurements per seam but lacks recording IDs. Contiguous within-class blocks reduce some leakage risks; they cannot establish recording-independent generalization.
- The official StitchingNet-Seg archive was acquired from figshare article `31222708`, file `71541556` (479,011,280 bytes; published MD5 `4a72707e58069a793ebd85287c4e81e9`). Original metadata is `data/raw/vision/stitchingnet_seg/source.json`. Acquisition does not replace extraction, label/mask integrity checks, duplicate audit or fabric-group split construction.
- The existing RAG suite covers a very small synthetic manual corpus. Results measure pipeline mechanics; real-manual applicability requires reviewed questions and supporting passages.
- Causal comparisons use freshly generated worlds and privileged oracle outcomes only for environment feedback/evaluation. A lower simulator effect error is not validation of a real sewing intervention.

## RNN and reinforcement-learning questions

Vanilla RNN, GRU and LSTM are registered as causal sequence baselines alongside TCN, PatchTST and MultiRocket. Whole-seam classification must be distinguished from prefix-only live alarming: future measurements may not be used to advertise early detection.

The current simulator supports one-step action-outcome evaluations. A contextual bandit such as LinUCB is therefore a defensible **synthetic one-step** experiment, with matched interactions and held-out contexts. It is not sequential reinforcement learning.

Offline RL/PPO remain blocked until there are logged state/action/reward/next-state trajectories or a justified sequential transition simulator with delayed effects. Static process records cannot be relabeled as RL trajectories. No experiment controls a physical machine.

## Minimum result contract for experiment workers

```json
{
  "hypothesis_id": "TEL_GRU",
  "model": "GRU",
  "status": "completed",
  "seed": 11,
  "split_id": "asm_contiguous_development",
  "is_synthetic": false,
  "metrics": {"pr_auc": 0.0},
  "artifacts": {"predictions": "predictions.npz", "config": "config.json"},
  "limitations": ["Recording IDs unavailable"],
  "comparison_complete": false
}
```

The `0.0` above is a schema example, not a measurement. An individual successful trial must not set `comparison_complete=true` unless the declared matched comparison and its budget are actually fulfilled. Failed trials use `error` and do not populate invented metrics.

The recorder preserves results rather than selecting a winner prematurely. Final analysis should use paired differences, repeated seeds, relevant operating points, and explicit costs. Data acquisition, software checks and model-quality experiments remain distinguishable in the inventory.
