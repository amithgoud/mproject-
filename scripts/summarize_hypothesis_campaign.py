"""Read experiment artifacts and refresh the auditable campaign index.

Never reads or modifies production checkpoints. Missing/unfinished work is not a result.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "artifacts/hypothesis_campaign"


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temp.replace(path)


def relative(path):
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def historical():
    entries = []
    folder = ROOT / "artifacts/large_models/run_20261210_03"
    for stage, model in (("vision", "YOLO11x"), ("telemetry", "PatchTST_512x8"), ("tabular", "TabM_large")):
        p = folder / stage / "metrics.json"
        payload = read(p)
        if payload:
            entries.append(dict(model=model, section=stage, evidence="historical_measured_run",
                                source=relative(p), metrics=payload,
                                comparability="Not a matched campaign comparison; do not mix with new development-fold scores."))
    status = read(folder / "status.json", {})
    if "chatbot" in status:
        entries.append(dict(model="Qwen2.5-14B_QloRA", section="rag", evidence="historical_run_status",
                            source=relative(folder / "status.json"), status=status["chatbot"]["status"],
                            metrics=None, note="Failed run provides no trained-model accuracy or quality evidence."))
    return dict(schema_version=1, entries=entries,
                notes=["Historical values are copied from their source artifacts, not re-estimated.",
                       "Earlier v2 benchmark prose remains in docs/ML_CHANGELOG.md; it is not promoted to a new experiment."])


def normalized_trial(payload, path):
    if not isinstance(payload, dict):
        return None
    ident = payload.get("hypothesis_id") or payload.get("hypothesis")
    if not ident:
        return None
    metrics = payload.get("metrics", {})
    return dict(hypothesis_id=ident, model=payload.get("model", payload.get("model_name", "unspecified")),
                status=payload.get("status", "unknown"), seed=payload.get("seed"),
                split_id=payload.get("split_id", payload.get("fold")), metrics=metrics,
                is_synthetic=payload.get("is_synthetic"), source=relative(path),
                error=payload.get("error"), comparison_complete=payload.get("comparison_complete", False),
                limitations=payload.get("limitations", []))


def collect():
    trials = []
    # One result.json per trial; multiple filenames allow independent experiment workers.
    for path in sorted(CAMPAIGN.rglob("result.json")):
        payload = read(path)
        trial = normalized_trial(payload, path)
        if trial:
            trials.append(trial)
    # Legacy causal worker saves all treatment/model results in one file.
    for path in sorted(CAMPAIGN.glob("causal*/results.json")):
        for row in read(path, []) or []:
            section = row.get("section")
            ident = "CAUSAL_FOREST" if section == "causal" else "RL_CONTEXTUAL_BANDIT"
            metrics = {k: v for k, v in row.items() if isinstance(v, (int, float)) and k != "seed"}
            trials.append(dict(hypothesis_id=ident, model=row.get("model"), status=row.get("status", "completed"),
                               seed=row.get("seed"), split_id=row.get("treatment", "heldout_contexts"), metrics=metrics,
                               is_synthetic=True, source=relative(path), comparison_complete=False,
                               limitations=["Synthetic intervention environment only; not real factory evidence."]))
    # Failed stages may have no result rows; preserve that evidence instead of hiding it.
    for path in sorted(CAMPAIGN.glob("causal*/status.json")):
        for key, row in read(path, {}).items():
            if row.get("status") not in {"failed", "running", "blocked"}:
                continue
            trials.append(dict(hypothesis_id="CAUSAL_FOREST" if key.endswith("causal") else "RL_CONTEXTUAL_BANDIT",
                               model=key, status=row["status"], seed=key.split("_")[0], metrics={},
                               source=relative(path), error=row.get("error"), is_synthetic=True))
    progress = []
    for path in sorted(CAMPAIGN.rglob("progress.json")):
        payload = read(path)
        if isinstance(payload, dict):
            progress.append({**payload, "source": relative(path)})
    return trials, progress


def update(registry, trials, progress):
    by_id = defaultdict(list)
    for trial in trials:
        by_id[trial["hypothesis_id"]].append(trial)
    active = {p.get("hypothesis_id") for p in progress if p.get("status") == "running"}
    for item in registry["hypotheses"]:
        ident = item["hypothesis_id"]
        records = by_id[ident]
        item["run_artifacts"] = sorted({r["source"] for r in records})
        item["measured_results"] = [r for r in records if r["status"] == "completed"]
        item["trial_counts"] = dict(Counter(r["status"] for r in records))
        if records:
            completed = item["measured_results"]
            if ident in active or any(r["status"] == "running" for r in records):
                item["status"] = "running"
            elif any(r["status"] == "failed" for r in records):
                item["status"] = "partial" if completed else "failed"
            elif any(r.get("comparison_complete") for r in completed):
                item["status"] = "completed"
            elif ident == "CAUSAL_FOREST" and len({r["seed"] for r in completed}) >= 3 and len(completed) >= 30:
                item["status"] = "completed"
            else:
                item["status"] = "partial" if completed else records[-1]["status"]
            item["evidence_level"] = "measured_experiment" if completed else "attempt_recorded"
            item["blocker"] = next((r.get("error") for r in reversed(records) if r.get("error")), None)
        elif ident in active:
            item["status"] = "running"
    # Acquisition status is separate from downstream model experiment completion.
    archive = ROOT / "data/raw/vision/stitchingnet_seg/StitchingNet-Seg.zip"
    if archive.exists() and archive.stat().st_size == 479011280:
        for item in registry["hypotheses"]:
            if item["hypothesis_id"] == "DATA_REAL_VISION":
                item.update(status="ready", blocker=None,
                            evidence_level="dataset_acquired_pending_split_audit",
                            dataset_artifact=relative(archive))
            if item["hypothesis_id"] == "VIS_MASK2FORMER" and item["status"] == "blocked":
                item.update(status="not_run", blocker=None,
                            prerequisite_note="Archive is present; inspect mask integrity and split metadata before training.")
    registry["updated_utc"] = datetime.now(timezone.utc).isoformat()
    return registry


def csv_dump(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(row.get(k), ensure_ascii=False) if isinstance(row.get(k), (list, dict)) else row.get(k) for k in columns})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Validate source records without writing outputs")
    args = parser.parse_args()
    registry = read(CAMPAIGN / "registry.json")
    if not registry:
        raise SystemExit("No readable registry.json; initialize it first.")
    ids = [r["hypothesis_id"] for r in registry["hypotheses"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate hypothesis IDs")
    trials, progress = collect()
    unknown = sorted({r["hypothesis_id"] for r in trials} - set(ids))
    if unknown:
        raise ValueError(f"Unregistered result IDs: {unknown}")
    registry = update(registry, trials, progress)
    counts = dict(Counter(h["status"] for h in registry["hypotheses"]))
    summary = dict(schema_version=1, updated_utc=registry["updated_utc"], hypothesis_count=len(ids),
                   hypothesis_status_counts=counts, trial_status_counts=dict(Counter(r["status"] for r in trials)),
                   trials=trials, progress=progress,
                   interpretation="Completed records establish that an experiment ran, not that a candidate is superior or ready for deployment.")
    if not args.check:
        write(CAMPAIGN / "registry.json", registry)
        write(CAMPAIGN / "summary.json", summary)
        write(CAMPAIGN / "historical_baselines.json", historical())
        csv_dump(CAMPAIGN / "registry.csv", registry["hypotheses"],
                 ["hypothesis_id", "section", "baseline", "candidate", "status", "trial_counts", "blocker", "data_required", "source_urls", "validation_protocol", "planned_budget", "decision_criterion", "run_artifacts"])
        csv_dump(CAMPAIGN / "results.csv", trials,
                 ["hypothesis_id", "model", "status", "seed", "split_id", "is_synthetic", "metrics", "error", "source"])
    print(json.dumps(dict(hypotheses=len(ids), statuses=counts, result_records=len(trials), active_progress=len(progress)), indent=2))


if __name__ == "__main__":
    main()
