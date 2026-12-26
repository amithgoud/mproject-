"""Replay fixed online policies on saved ASM TCN prefixes, with calibration-only thresholds."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p0_common import progress

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/hypothesis_campaign/runs"
OUT = ROOT / "artifacts/p0/alarms"
SEEDS = (11, 22, 33)
BUDGETS = (.01, .05, .10)
# Predefined before replay. Reset all state at the start of each seam.
POLICIES = [
    ("instant10", 10, "instant", 1),
    ("instant20", 20, "instant", 1),
    ("instant30", 30, "instant", 1),
    ("persist3", 20, "persist", 3),
    ("persist5", 20, "persist", 5),
    ("EWMA", 20, "ewma", .25),
    ("CUSUM", 20, "cusum", .5),
    ("hysteresis", 20, "hysteresis", 3),
    ("end_only", 86, "instant", 1),
]


def evidence(prob, lengths, start, rule, param):
    """Return online decision statistics. Alert once when statistic > threshold."""
    z = prob[:, lengths >= start].astype(float)
    if rule == "instant":
        return z
    out = np.full_like(z, -np.inf)
    if rule in ("persist", "hysteresis"):
        windows = np.lib.stride_tricks.sliding_window_view(z, param, axis=1)
        if rule == "persist":
            out[:, param-1:] = windows.min(axis=2)
        else:
            # Candidate starts above h, then must stay above 0.8*h for two more samples.
            # Candidates restart on any new high. Stop monitoring after one confirmed alert.
            out[:, param-1:] = np.minimum(windows[:, :, 0], windows[:, :, 1:].min(axis=2)/.8)
    else:
        state = np.zeros(len(z))
        for i, sample in enumerate(z.T):
            if rule == "ewma":
                state = param*sample + (1-param)*state
            elif rule == "cusum":
                state = np.maximum(0., state + sample - param)
            else:
                raise ValueError(rule)
            out[:, i] = state
    return out


def read(seed):
    path = SOURCE/f"TEL_PREFIX_ALARMS_seed{seed}"/"prefix_scores.npz"
    with np.load(path, allow_pickle=False) as z:
        data = {k:z[k] for k in z.files}
    np.testing.assert_array_equal(data["lengths"], np.arange(10, 87))
    for key in ("cal", "eval"):
        ids, labels, scores = (data[f"{key}_{suffix}"] for suffix in ("ids", "y", "p"))
        if (ids.ndim != 1 or labels.shape != ids.shape or len(np.unique(ids)) != len(ids)
                or scores.shape != (len(ids),77) or set(labels.tolist()) != {0,1}
                or not np.isfinite(scores).all() or scores.min()<0 or scores.max()>1):
            raise ValueError(f"Invalid saved prefixes for {seed} {key}")
    if np.intersect1d(data["cal_ids"],data["eval_ids"]).size:
        raise ValueError("Calibration and evaluation seam IDs overlap")
    return data, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hashes, summary, curves, details = {}, [], [], []
    identity = None
    total = len(SEEDS)*len(POLICIES)
    for s, seed in enumerate(SEEDS):
        data, hashes[seed] = read(seed)
        if identity is None:
            identity = data
        for key in ("cal_ids","eval_ids","cal_y","eval_y"):
            np.testing.assert_array_equal(identity[key],data[key])
        lengths = data["lengths"]
        normal = data["cal_y"] == 0
        truth = data["eval_y"].astype(bool)
        for i,(name,start,rule,param) in enumerate(POLICIES):
            progress("TCN alarm replay", s*len(POLICIES)+i+1, total, detail=f"{name} seed {seed}")
            cal_peaks = evidence(data["cal_p"][normal],lengths,start,rule,param).max(axis=1)
            stats = evidence(data["eval_p"],lengths,start,rule,param)
            times = lengths[lengths>=start]
            for budget in BUDGETS:
                # Same quantile and strict comparison as the archived instant10 baseline.
                threshold = float(np.quantile(cal_peaks,1-budget,method="higher"))
                above = stats>threshold
                hit = above.any(axis=1)
                first = np.where(hit,times[above.argmax(axis=1)],-1)
                tp = hit & truth
                fp = hit & ~truth
                recall = hit[truth].mean()
                fpr = hit[~truth].mean()
                prevalence = 206/3642
                rate = prevalence*recall+(1-prevalence)*fpr
                run = dict(seed=seed,method=name,budget=budget)
                summary.append(dict(**run, start=start,threshold=threshold,
                    calibration_fpr=(cal_peaks>threshold).mean(),normal_seams=(~truth).sum(),
                    anomalies=truth.sum(),detected=tp.sum(),misses=(truth & ~hit).sum(),
                    false_alarms=fp.sum(),false_per_1000_normal=1000*fpr,recall=recall,
                    workload=hit.mean(),precision=tp.sum()/hit.sum() if hit.any() else np.nan,
                    recall_by_43=((first[truth]>=0)&(first[truth]<=43)).mean(),
                    median_first_true=np.median(first[tp]) if tp.any() else np.nan,
                    median_lead_to_end=np.median(86-first[tp]) if tp.any() else np.nan,
                    scenario_workload=rate,scenario_precision=prevalence*recall/rate if rate else np.nan))
                details.append(pd.DataFrame(dict(**run,seam_id=data["eval_ids"],label=truth.astype(int),
                                                 first_alarm=first,alert=hit)))
                cumulative = hit[:,None] & (first[:,None]<=lengths)
                curves.append(pd.DataFrame(dict(**run,stitch=lengths,recall=cumulative[truth].mean(axis=0),
                    false_per_1000_normal=1000*cumulative[~truth].mean(axis=0),
                    workload=cumulative.mean(axis=0))))
        pd.DataFrame(summary).to_csv(OUT/"by_seed.csv",index=False)
    raw = pd.DataFrame(summary)
    per_stitch = pd.concat(curves,ignore_index=True)
    per_stitch.to_csv(OUT/"by_stitch.csv",index=False)
    pd.concat(details,ignore_index=True).to_csv(OUT/"first_alarm.csv",index=False)
    means = raw.drop(columns=["seed","threshold"]).groupby(["method","budget"],as_index=False).mean()
    means.to_csv(OUT/"summary.csv",index=False)
    fig,axes = plt.subplots(2,2,figsize=(13,9),layout="constrained")
    for name,*_ in POLICIES:
        trace = per_stitch[(per_stitch.method==name)&(per_stitch.budget==.05)].groupby("stitch").mean(numeric_only=True)
        scores = means[means.method==name].sort_values("budget")
        axes[0,0].plot(trace.index,trace.recall,label=name)
        axes[0,1].plot(trace.index,trace.false_per_1000_normal)
        axes[1,0].plot(scores.false_per_1000_normal,scores.recall,"o-")
        axes[1,1].plot(scores.workload,scores.recall_by_43,"o-")
    axes[0,0].set(xlabel="Stitches observed",ylabel="Cumulative recall",title="5% calibration budget")
    axes[0,1].set(xlabel="Stitches observed",ylabel="False alerts per 1,000 normal seams",title="5% calibration budget")
    axes[1,0].set(xlabel="False alerts per 1,000 normal seams",ylabel="Recall",title="1%, 5%, 10% calibration budgets")
    axes[1,1].set(xlabel="Fraction of seams flagged",ylabel="Recall by stitch 43",title="1%, 5%, 10% calibration budgets")
    for ax in axes.flat:ax.grid(alpha=.25)
    axes[0,0].legend(ncol=3,fontsize=8)
    fig.suptitle("ASM TCN prefix replay | seed means on one shared evaluation split")
    fig.savefig(OUT/"alarm_tradeoffs.png",dpi=160)
    plt.close(fig)
    results=dict(seeds=SEEDS,source_sha256=hashes,policies=POLICIES,budgets=BUDGETS,
        calibration="Per-policy quantile of calibration normal seam maxima. Strict exceedance. One alarm per seam.",
        rules="EWMA starts at zero. CUSUM accumulates probability minus 0.5 with zero floor. Hysteresis confirms high then two above 80% of high.",
        scenario_prevalence=206/3642,limitations=[
            "No policy selected on evaluation data. All policies and budgets were specified before replay.",
            "Shared split across seeds. No recording IDs. Calibration and evaluation may differ in prevalence and difficulty.",
            "No fault onset labels. Lead time is relative to seam end. First alarm -1 means none.",
            "The scenario uses overall dataset prevalence with evaluation rates held constant. It is not a deployment estimate."],
        mean_results=json.loads(means.to_json(orient="records")))
    (OUT/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    main()
