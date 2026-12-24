"""Project registry, queue intent and recorded attempts into read-only coverage reports."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import io
import json
import os
import time
from campaign_extension import MAP, NOTES, VARIANTS, VISION

BASE = Path(__file__).resolve().parents[1] / "artifacts/hypothesis_campaign"
CPU = "LR_raw LR_eng CatBoost LightGBM ExtraTrees EBM RealMLP HGB NGBoost StatsLR MultiRocket".split()
GPU = "TCN PatchTST RNN GRU LSTM".split()
MEMBERS = {
    "TAB_LR_RAW": ["TAB_BASELINES", "TAB_FEATURE_ABLATION"],
    "TAB_LR_ENG": ["TAB_BASELINES", "TAB_FEATURE_ABLATION"],
    "TAB_CATBOOST": ["TAB_BASELINES"], "TAB_LIGHTGBM": ["TAB_BASELINES"],
    "TAB_EXTRA_TREES": ["TAB_BASELINES"], "TEL_STATSLR": ["TEL_SUMMARY_STATS"],
    "TAB_HOLDOUT_REALMLP": ["TAB_ENSEMBLE_REALMLP"],
    "TAB_HOLDOUT_TABICLV2": ["TAB_ENSEMBLE_TABICLV2"],
    "OOD_TABULAR_IF": ["OOD_TABULAR_BASELINES"], "OOD_TABULAR_KNN": ["OOD_TABULAR_BASELINES"],
    "REG_NGBOOST": ["TAB_NGBOOST"],
}


def read(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def scope(script, args):
    if script=='campaign_vision_external.py':
        return [VISION[args[args.index('--model')+1]]]
    if script=='campaign_pending_tabular.py' and '--jobs' in args:
        return [args[args.index('--jobs')+1]]
    if script in MAP:
        return MAP[script]
    extensions={
        'campaign_sahi.py':['VIS_SAHI'],
        'campaign_rag.py':['RAG_STRUCTURED_CHUNKS','RAG_REVISIONS','RAG_TYPED_NUMBERS','RAG_ABSTENTION','RAG_CHECKER'],
        'campaign_fusion.py':['FUSION_STACKING','FUSION_DROPOUT','FUSION_EMBRACENET'],
        'campaign_reliability.py':['CAL_ADAPTIVE_CONFORMAL','XAI_ALE']}
    if script in extensions:
        return extensions[script]
    def option(name, default):
        return args[args.index(name)+1] if name in args else default
    if script == "campaign_vision.py":
        return ["VIS_CONVNEXT" if option("--train", "").startswith("conv") else "DATA_REAL_VISION"]
    if script == "campaign_detector.py":
        return ["DATA_REAL_VISION"]
    if script == "campaign_vision_ood.py":
        return ["OOD_IMAGE_KNN", "OOD_IMAGE_REACT"]
    if script == "campaign_extra.py":
        return ["LOSS_SEPARATE_TASKS", "LOSS_PCGRAD", "LOSS_ASYMMETRIC", "REG_QUANTILE_TREES",
                "OOD_TABULAR_BASELINES", "TAB_ENSEMBLE_REALMLP", "TAB_ENSEMBLE_TABICLV2", "CAL_RISK_POLICY"]
    if script == "campaign_tabular_telemetry.py":
        stage = option("--stage", "cpu")
        if stage == "postprocess":
            return ["CAL_BETA", "TEL_PREFIX_ALARMS", "TEL_ENSEMBLE_MULTIROCKET", "TEL_ENSEMBLE_STATS"]
        models = CPU if stage == "cpu" else GPU
        if "--models" in args:
            models = []
            for arg in args[args.index("--models")+1:]:
                if arg.startswith("--"):
                    break
                models.append(arg)
        keys = []
        for model in models:
            prefix = "TEL_" if model in GPU + ["StatsLR", "MultiRocket"] else "REG_" if model in ("HGB","NGBoost") else "TAB_"
            key = prefix + model.upper().replace("EXTRATREES", "EXTRA_TREES")
            keys.extend(MEMBERS.get(key, [key]))
        return keys
    return []


def publish(path, body):
    if path.exists() and path.read_text(encoding="utf-8") == body:
        return
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(body, encoding="utf-8", newline="")
    temp.replace(path)


def refresh():
    out = BASE / "reports"
    out.mkdir(parents=True, exist_ok=True)
    registry = read(BASE / "registry.json")["hypotheses"]
    ids = {x["hypothesis_id"] for x in registry}
    scheduled, attempts, retry = defaultdict(set), defaultdict(dict), defaultdict(dict)
    unmapped = []
    jobs = read(BASE / "queue.json", []) + read(BASE / "queue_extension.json", [])
    for job, interpreter, script, *args in jobs:
        keys = set(scope(Path(script).name, args)) & ids
        if not keys:
            unmapped.append(str(job))
        for key in keys:
            scheduled[key].add(str(job))
    for member in ("REALMLP", "TABICLV2"):
        if not scheduled["TAB_"+member] and not any((BASE/"runs").glob(f"TAB_{member}_seed*/predictions.npz")):
            scheduled["TAB_ENSEMBLE_"+member].clear()
    for folder in ("causal_rl", "bandit_retry"):
        for label, state in read(BASE / folder / "status.json", {}).items():
            key = "CAUSAL_FOREST" if label.endswith("_causal") else "RL_CONTEXTUAL_BANDIT"
            (retry if folder == "bandit_retry" else attempts)[key][folder + "/" + label] = state["status"]
    supplemental = []
    missing = {}
    for run in sorted((BASE / "runs").glob("*")):
        paths = [p for p in (run/"progress.json", run/"result.json") if p.exists()]
        if not paths:
            continue
        state = read(max(paths, key=lambda p: p.stat().st_mtime_ns))
        trial = state.get("hypothesis_id", "")
        keys = set(MEMBERS.get(trial, [VARIANTS.get(trial,trial)])) & ids
        if "_CAL_BETA_" in trial:
            keys.add("CAL_BETA")
        if (run / "risk_workload.csv").is_file():
            keys.add("CAL_RISK_POLICY")
        if not keys:
            supplemental.append(run.name + " (" + state["status"] + ")")
        for key in keys:
            attempts[key][run.name] = state["status"]
            if state['status']=='blocked':
                missing[key]=str(state.get('blocker') or state.get('error') or 'See dependency manifest.')[:190]

    mineru_retry = read(BASE / 'blocked_retry/mineru/result.json', {})
    if mineru_retry.get('hypothesis_id') == 'RAG_MINERU':
        retry['RAG_MINERU']['blocked_retry/mineru'] = mineru_retry['status']

    def summary(items):
        return ", ".join(f"{k} {v}" for k,v in sorted(Counter(items.values()).items()))

    notes = {
        "TAB_NGBOOST": "Regression only. Check candidate target before closing.",
        "TAB_FEATURE_ABLATION": "Raw vs engineered logistic only.",
        "TAB_BASELINES": "Recomputed subset excludes TabM.",
        "CAL_BETA": "Conditional on usable member predictions.",
        "CAL_RISK_POLICY": "Workload sweep attached to loss training.",
        "TEL_ENSEMBLE_MULTIROCKET": "Requires successful matched member runs.",
        "TEL_ENSEMBLE_STATS": "Requires successful matched member runs.",
        "TEL_PREFIX_ALARMS": "Requires successful prefix-capable model runs.",
        "DATA_REAL_VISION": "Audit is a preparation step.",
    }
    notes.update(NOTES)
    if mineru_retry.get('status') == 'completed':
        notes['RAG_MINERU']='Isolated retry on three synthetic pages. No independent human review.'
    if 'completed' in attempts['TAB_TABPFN35'].values():
        notes['TAB_TABPFN35']='Local research retry with verified official weights. Synthetic development only.'
    rows = []
    for x in registry:
        h = x["hypothesis_id"]
        first, later = attempts[h], retry[h]
        plan = "blocked" if x["status"]=="blocked" else "recorded" if first or later else "scheduled" if scheduled[h] else "unimplemented in queue"
        note = x.get("blocker") or notes.get(h, "")
        if h in missing and set(first.values())=={'blocked'} and 'completed' not in later.values():
            plan='blocked'
            note=missing[h].replace('|','/').replace('\n',' ')
        if h.startswith("TAB_ENSEMBLE_") and scheduled[h]:
            note = "Conditional holdout blend only. OOF comparison pending."
        rows.append(dict(hypothesis_id=h, section=x["section"], candidate=x["candidate"],
                         registry_status=x["status"], scope=plan, jobs=", ".join(sorted(scheduled[h])),
                         trial_status=summary(first), retry_status=summary(later), note=note,
                         attempts=json.dumps(first, sort_keys=True), retries=json.dumps(later, sort_keys=True)))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    publish(out / "coverage.csv", stream.getvalue())
    lines = ["# Campaign coverage", "", f"{len(rows)} registered hypotheses. " +
             ", ".join(f"{v} {k}" for k,v in sorted(Counter(r["scope"] for r in rows).items())), "",
             "Scheduled means listed in the queue, including conditional steps. Trial states are the latest saved records and can be stale. A completed trial does not establish a completed comparison. Shared baselines may appear under several hypotheses. The CSV lists individual trial paths and job identifiers.", "",
             "| Hypothesis | Candidate | Scope | Original trials | Retry | Notes |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join((r[k] or "—").replace("|", "/") for k in
                   ["hypothesis_id","candidate","scope","trial_status","retry_status","note"])+" |")
    for title, entries in [("Jobs without a direct registry match", unmapped), ("Supplementary trials", supplemental)]:
        if entries:
            lines.extend(["", "## " + title, ""] + ["- " + item for item in entries])
    publish(out / "coverage.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not args.once and not args.watch:
        state = read(BASE / "campaign_state.json", {})
        if state.get("status") == "Queue ended":
            from campaign_audit import check
            check()
    while True:
        try:
            refresh()
        except (OSError, ValueError) as exc:
            if not args.watch:
                raise
            print(exc, flush=True)
        if not args.watch:
            break
        time.sleep(15)
