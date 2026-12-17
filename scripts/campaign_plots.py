"""Read saved campaign outputs, never models. Watch for atomic progress updates."""
import argparse
import json
import os
from pathlib import Path
import re
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics as m

BASE = Path(__file__).resolve().parents[1] / "artifacts/hypothesis_campaign"
OUT = BASE / "reports"
HEADS = ["skipped stitch", "open seam", "fabric damage", "uneven stitching"]
plt.rcParams.update({"axes.grid": True, "grid.alpha": .2, "font.size": 9})


def save(path, data=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp{path.suffix}")
    if data is None:
        plt.savefig(tmp, dpi=115, bbox_inches="tight")
        plt.close()
    else:
        data.to_csv(tmp, index=False)
    tmp.replace(path)


def history(path, out):
    data = pd.read_json(path)
    save(out / "history.csv", data)
    if "epoch" not in data or "train_loss" not in data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    fig.suptitle(out.name)
    for name in ["train_loss", "val_loss", "val_pr_auc", "val_metric_value"]:
        if name in data:
            ax = axes[int("loss" not in name)]
            ax.plot(data.epoch, data[name], ".-", label=name)
            ax.set_xlabel("Epoch")
            ax.legend()
    save(out / "training.png")


def classification(y, p, out, meta):
    y, p = [v.reshape(len(v), -1) for v in (y, p)]
    if y.shape != p.shape or not np.isin(y, [0, 1]).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Expected aligned binary labels and probabilities")
    k = y.shape[1]
    single = k > 1 and np.all(y.sum(1) == 1) and np.allclose(p.sum(1), 1, atol=.001)
    names = meta.get("class_names") or (HEADS if k == 4 and not single else list(map(str, range(k))))
    pred = np.eye(k)[p.argmax(1)] if single else p >= .5
    fig, (pr, roc, cal) = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(out.name + " | evaluation")
    scores, curves, bins = [], [], []
    for j in range(k):
        label = str(names[j])
        a, b, c = y[:, j], p[:, j], pred[:, j]
        tn, fp, fn, tp = m.confusion_matrix(a, c, labels=[0, 1]).ravel()
        row = dict(target=label, count=len(a), prevalence=a.mean(), tn=tn, fp=fp, fn=fn, tp=tp,
                   decision="argmax" if single else "0.5", accuracy=m.accuracy_score(a, c),
                   brier=np.mean((a-b)**2), log_loss=m.log_loss(a, b, labels=[0, 1]),
                   precision=m.precision_score(a, c, zero_division=0),
                   recall=m.recall_score(a, c, zero_division=0), f1=m.f1_score(a, c, zero_division=0))
        if len(np.unique(a)) == 2:
            row.update(ap=m.average_precision_score(a, b), auroc=m.roc_auc_score(a, b))
            precision, recall, thresholds = m.precision_recall_curve(a, b)
            fpr, tpr, thresholds_roc = m.roc_curve(a, b)
            pr.plot(recall, precision, label=label)
            roc.plot(fpr, tpr, label=label)
            for kind, x, z, t in [("PR", recall, precision, np.r_[thresholds, np.nan]),
                                  ("ROC", fpr, tpr, thresholds_roc)]:
                curves.append(pd.DataFrame(dict(target=label, curve=kind, x=x, y=z, threshold=t)))
        table = pd.DataFrame(dict(predicted=b, observed=a)).groupby(np.minimum((b*10).astype(int), 9))
        points = table.mean().assign(count=table.size(), target=label)
        bins.append(points)
        row["ece10"] = np.average(abs(points.observed - points.predicted), weights=points["count"])
        cal.plot(points.predicted, points.observed, ".-", label=label)
        scores.append(row)
    for ax, x, z in ((pr, "Recall", "Precision"), (roc, "False positive rate", "True positive rate"),
                     (cal, "Mean predicted risk", "Observed frequency")):
        ax.set(xlabel=x, ylabel=z, xlim=(-.02, 1.02), ylim=(-.02, 1.02))
        if ax != pr:
            ax.plot([0, 1], [0, 1], "k--", alpha=.45)
    cal.legend(fontsize=7)
    save(out / "curves.png")
    if curves:
        save(out / "curves.csv", pd.concat(curves))
    save(out / "calibration.csv", pd.concat(bins))
    data = pd.DataFrame(scores)
    save(out / "classification.csv", data)
    if single:
        matrix = m.confusion_matrix(y.argmax(1), pred.argmax(1), labels=range(k))
        save(out / "confusion.csv", pd.DataFrame(matrix, columns=names).assign(actual=names))
        m.ConfusionMatrixDisplay(matrix, display_labels=names).plot(xticks_rotation=60, colorbar=False)
        plt.title(f"Top-1 accuracy {np.trace(matrix)/len(y):.3f}")
    else:
        fig, axes = plt.subplots(1, k, figsize=(3*k, 3), squeeze=False)
        for ax, row in zip(axes.flat, scores):
            matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
            m.ConfusionMatrixDisplay(matrix).plot(ax=ax, colorbar=False)
            ax.set_title(row["target"] + " @ 0.5")
    save(out / "confusion.png")
    return {"macro_" + col: data[col].mean() for col in ("ap", "auroc", "f1", "brier", "ece10") if col in data}


def evaluate(path, out, meta):
    with np.load(path, allow_pickle=False) as d:
        if "ids" in d and "class_names" in meta and "y" in d:
            names=np.array(meta["class_names"])
            truth=d["y"].argmax(1)
            prob=d["p"]
            pred=prob.argmax(1)
            fabrics=np.array([name[0] for name in d["ids"]])
            examples=pd.DataFrame(dict(image=d["ids"],fabric=fabrics,actual=names[truth],
                                       predicted=names[pred],confidence=prob.max(1),correct=truth==pred))
            save(out/"predictions.csv",examples)
            save(out/"errors.csv",examples[~examples.correct].sort_values("confidence",ascending=False))
            stats=[]
            for fabric in sorted(set(fabrics)):
                ix=fabrics==fabric
                stats.append(dict(fabric=fabric,count=int(ix.sum()),accuracy=float((truth[ix]==pred[ix]).mean()),
                                  macro_f1=m.f1_score(truth[ix],pred[ix],labels=range(len(names)),average="macro",zero_division=0)))
            save(out/"by_fabric.csv",pd.DataFrame(stats))
            table=examples.groupby(["actual","fabric"]).correct.mean().unstack().reindex(names)
            plt.figure(figsize=(6,5))
            plt.imshow(table,cmap="Blues",vmin=0,vmax=1,aspect="auto")
            plt.yticks(range(len(names)),names)
            plt.xticks(range(len(table.columns)),table.columns)
            plt.xlabel("Held-out fabric")
            plt.colorbar(label="Recall")
            plt.title(out.name)
            for (i,j),v in np.ndenumerate(table.values):
                if np.isfinite(v):
                    plt.text(j,i,f"{v:.1%}",ha="center",va="center",color="white" if v>.55 else "black")
            save(out/"by_fabric.png")
        if "raw_score" in d and out.name.startswith("OOD_"):
            a,b = d["y"],d["raw_score"]
            precision, recall, _ = m.precision_recall_curve(a,b)
            fpr,tpr,_ = m.roc_curve(a,b)
            fig,(pr,roc) = plt.subplots(1,2,figsize=(9,3))
            pr.plot(recall,precision)
            pr.set(xlabel="Recall",ylabel="Precision")
            roc.plot(fpr,tpr)
            roc.set(xlabel="False positive rate",ylabel="True positive rate")
            save(out / "anomaly.png")
            save(out / "style_fpr.csv", pd.read_csv(path.parent/"style_fpr.csv"))
            return {"macro_ood_ap": m.average_precision_score(a,b), "macro_ood_auroc": m.roc_auc_score(a,b)}
        if "eval_p" in d:
            return classification(d["eval_y"], d["eval_p"], out, meta)
        if "p" in d:
            return classification(d["y"], d["p"], out, meta)
        rows = []
        for name, stats in meta["metrics"].items():
            if not isinstance(stats, dict):
                continue
            rows.append(dict(target=name, **stats))
            if name + "_true" in d or name + "_interval" in d:
                y = d[name + "_true"] if name + "_true" in d else d[name + "_interval"][:,2]
                p = d[name]
                fig, (fit, residual) = plt.subplots(1, 2, figsize=(9, 3))
                fig.suptitle(name)
                fit.scatter(y, p, s=4, alpha=.4)
                fit.plot([y.min(), y.max()], [y.min(), y.max()], "k--")
                fit.set(xlabel="Observed", ylabel="Prediction")
                residual.scatter(p, p-y, s=4, alpha=.4)
                residual.axhline(0, color="k")
                residual.set(xlabel="Prediction", ylabel="Prediction minus observed")
                save(out / (name + ".png"))
        save(out / "regression.csv", pd.DataFrame(rows))
        return {r["target"] + "_rmse": r["rmse"] for r in rows if "rmse" in r}


def compare(df, name, metric):
    stats = df.groupby("model")[metric].agg(["mean", "std", "count"]).reset_index()
    save(OUT / (name + ".csv"), stats)
    fig, ax = plt.subplots(figsize=(8, 2 + len(stats)*.35))
    ax.barh(stats.model, stats["mean"], xerr=stats["std"].fillna(0), color="#287d87", capsize=3)
    ax.set(xlabel=metric + " | mean ± run SD", title=name)
    save(OUT / (name + ".png"))


def historical():
    for section, fn, metrics in [
        ("causal_rl", "causal_metrics", ["effect_rmse", "effect_mae", "ate_bias", "individual_sign_accuracy"]),
        ("bandit_retry", "bandit_metrics", ["expected_regret", "expected_reward", "invalid_action_rate"])]:
        paths = sorted((BASE / section).glob(f"seed_*/{fn}.csv"))
        if not paths:
            continue
        data = pd.concat([pd.read_csv(p) for p in paths])
        save(OUT / (fn + ".csv"), data)
        data = data[data.status == "completed"].copy()
        if "treatment" in data:
            data["model"] = data.treatment + " / " + data.model
        for metric in metrics:
            compare(data, "synthetic_" + metric, metric)
    paths = sorted((BASE / "bandit_retry").glob("seed_*/bandit_learning_curve.csv"))
    if paths:
        plt.figure()
        for path in paths:
            d = pd.read_csv(path)
            plt.plot(d.n_contexts, d.recent_reward, label=path.parent.name)
        plt.legend()
        plt.xlabel("Synthetic contexts")
        plt.ylabel("Recent reward")
        save(OUT / "bandit_learning.png")


def scan(cache):
    dirty = False
    errors = []
    for run in sorted((BASE / "runs").glob("*")):
        out = OUT / run.name
        for file in ("history.json", "result.json"):
            path = run / file
            if not path.exists() or cache.get(path) == path.stat().st_mtime_ns:
                continue
            try:
                stamp = path.stat().st_mtime_ns
                if file == "history.json":
                    history(path, out)
                else:
                    meta = json.loads(path.read_text(encoding="utf-8-sig"))
                    row = {k: meta.get(k) for k in ("model", "seed", "status", "split_id", "is_synthetic", "elapsed_seconds", "error")}
                    if "_CAL_" in run.name:
                        row["model"] = run.name.split("_seed")[0]
                    if row["status"] == "completed":
                        for f in ("evaluation_predictions.npz", "predictions.npz"):
                            if (run / f).exists():
                                row.update(evaluate(run / f, out, meta))
                                break
                    save(out / "summary.csv", pd.DataFrame([dict(trial=run.name, **row)]))
                    dirty = True
                cache[path] = stamp
            except Exception:
                errors.append(str(path) + "\n" + traceback.format_exc())
                plt.close("all")
    if dirty:
        data = pd.concat([pd.read_csv(p) for p in OUT.glob("*/summary.csv")], ignore_index=True)
        save(OUT / "trials.csv", data)
        done = data[data.status == "completed"]
        split = done.split_id.astype(str).str.replace(r"^tab_dev_lots_\d+$", "tab_dev_lots", regex=True)
        for (name, synth), group in done.groupby([split, "is_synthetic"], dropna=False):
            for metric in data.columns:
                if metric.startswith("macro_") or metric.endswith("_rmse"):
                    subset = group.dropna(subset=[metric])
                    if len(subset):
                        slug = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
                        compare(subset, f"{slug}_synthetic_{synth}_{metric}", metric)
    for error in errors:
        print(error, flush=True)
    return len(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--once", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    historical()
    cache = {}
    while True:
        try:
            failures = scan(cache)
            if args.once:
                raise SystemExit(int(bool(failures)))
        except Exception:
            if args.once:
                raise
            traceback.print_exc()
            cache.clear()
            plt.close("all")
        time.sleep(10)
