"""Phase 2a: HONEST tabular benchmark.

 * Bayes-oracle ceilings (feature-level and full-latent) from the generator, with lift over prevalence.
 * Optuna tuning on dev lots only; repeated StratifiedGroupKFold (lots) x seeds; group-bootstrap CIs; paired bootstrap.
 * Untouched final test = last 20% of lots (chronological). LOGO (style folds) and LOFO (weave folds) OOF protocols.
 * Generator-difficulty worlds (easy / realistic / hard) to check ranking stability.
 * TabPFN is attempted and its status recorded loudly (no silent fallback).
Outputs: artifacts/presentation/02_tabular/*.csv, artifacts/cache/oof_*.npz
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.schemas.data_contracts import STAGE1_DEFECT_TARGETS
from src.schemas.splits import repeated_group_kfold
from src.tabular.generator_v2 import generate_stage1_v2, load_meta, oracle_feature_probs
from src.tabular.tuning import _inner, tune_all
from src.tabular.zoo import BackendUnavailable, Y_COLS, fit_predict, logit
from src.tracking.ledger import ExperimentLedger
from src.utils.config import ROOT_DIR, get_device, load_all_configs, set_global_seed
from src.utils.metrics import eval_heads
from src.utils.stats import group_bootstrap, macro_pr_auc, macro_roc_auc, paired_group_bootstrap

CACHE = ROOT_DIR / "artifacts" / "cache"
HEADS = [t.replace("y_", "") for t in STAGE1_DEFECT_TARGETS]
CV_MODELS = ["Prevalence", "LR_raw", "LR_eng", "CatBoost_v1style", "CatBoost_tuned", "LightGBM_tuned", "RandomForest", "MLP", "TabM"]
OOD_PROTOCOL_MODELS = ["LR_eng", "CatBoost_v1style", "CatBoost_tuned", "LightGBM_tuned", "TabM", "Ensemble"]
ENSEMBLE_MEMBERS = ["CatBoost_tuned", "LightGBM_tuned", "LR_eng", "TabM"]


def ens_logit(preds: dict[str, np.ndarray], members=ENSEMBLE_MEMBERS) -> np.ndarray:
    return np.mean([logit(preds[m]) for m in members], axis=0)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def row_metrics(y: np.ndarray, p: np.ndarray, groups: np.ndarray, orc_p: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    bs = group_bootstrap(y, p, groups, macro_pr_auc, n_boot, seed)
    orc_ap = np.array([average_precision_score(y[:, k], orc_p[:, k]) for k in range(y.shape[1])])
    h = eval_heads(y, p, oracle_pr=orc_ap, head_names=HEADS)
    return {"macro_pr_auc": bs["est"], "pr_auc_lo": bs["lo"], "pr_auc_hi": bs["hi"], "macro_lift": h["macro"]["lift"],
            "macro_roc_auc": h["macro"]["roc_auc"], "macro_brier_skill_raw": h["macro"]["brier_skill"], "macro_log_loss_raw": h["macro"]["log_loss"],
            "oracle_macro_pr_auc": float(orc_ap.mean()), "frac_of_ceiling": float(bs["est"] / orc_ap.mean()),
            "per_task_pr_auc": [round(h["per_head"][n]["pr_auc"], 4) for n in HEADS], "per_task_oracle_pr_auc": [round(float(v), 4) for v in orc_ap],
            "per_task_n_pos": [h["per_head"][n]["n_pos"] for n in HEADS], "prevalence": float(y.mean())}


def main() -> None:
    t_start = time.time()
    cfgs = load_all_configs()
    bcfg = cfgs["base"]["benchmark"]
    set_global_seed(int(cfgs["base"]["project"]["seed"]))
    device = get_device(True)
    CACHE.mkdir(parents=True, exist_ok=True)
    n_boot = int(bcfg["n_boot"])
    seeds = tuple(int(s) for s in bcfg["seeds"])
    t_cfg = cfgs["tabular_tabm"]["tabm"]

    df = pd.read_parquet(ROOT_DIR / "data" / "synthetic" / "stage1_process.parquet")
    orc = pd.read_parquet(ROOT_DIR / "data" / "synthetic" / "stage1_oracle.parquet")
    meta = load_meta()
    sp = json.loads((ROOT_DIR / "data" / "processed" / "stage1_splits.json").read_text())
    dev_idx, test_idx = np.array(sp["dev_idx"]), np.array(sp["final_test_idx"])
    Y = df[Y_COLS].to_numpy(dtype=int)
    lots = df["lot_id"].to_numpy()

    # ---------- 0. oracle ceilings ----------
    feat_cache = ROOT_DIR / "data" / "synthetic" / "stage1_oracle_feat.parquet"
    if feat_cache.exists():
        pf = pd.read_parquet(feat_cache)
    else:
        pf = oracle_feature_probs(df, meta, n_draws=256, oracle=orc)
        pf.insert(0, "record_id", df["record_id"].to_numpy())
        pf.to_parquet(feat_cache, index=False)
    P_feat = pf[[f"p_feat_{h}" for h in ("skipped_stitch", "open_seam", "fabric_damage", "uneven_stitching")]].to_numpy()
    P_full = orc[[f"p_true_{h}" for h in ("skipped_stitch", "open_seam", "fabric_damage", "uneven_stitching")]].to_numpy()
    P_full_obs = P_full * (1 - meta["label_miss_rate"]) + (1 - P_full) * meta["label_false_alarm"]

    ceil_rows = []
    for nm, idx in (("dev", dev_idx), ("final_test_temporal", test_idx)):
        for kind, P in (("feature_oracle", P_feat), ("full_latent_oracle", P_full_obs), ("prevalence_only", np.tile(Y[idx].mean(0), (len(idx), 1)))):
            y = Y[idx]
            bs = group_bootstrap(y, P[idx] if kind != "prevalence_only" else P, lots[idx], macro_pr_auc, n_boot, 1)
            for k, h in enumerate(HEADS):
                pk = (P[idx] if kind != "prevalence_only" else P)[:, k]
                ceil_rows.append({"split": nm, "oracle": kind, "head": h, "prevalence": float(y[:, k].mean()), "n_pos": int(y[:, k].sum()),
                                  "pr_auc": float(average_precision_score(y[:, k], pk)) if kind != "prevalence_only" else float(y[:, k].mean()),
                                  "roc_auc": float(roc_auc_score(y[:, k], pk)) if kind != "prevalence_only" else 0.5})
            ceil_rows.append({"split": nm, "oracle": kind, "head": "MACRO", "prevalence": float(y.mean()), "n_pos": int(y.sum()),
                              "pr_auc": bs["est"], "pr_auc_lo": bs["lo"], "pr_auc_hi": bs["hi"], "roc_auc": float(macro_roc_auc(y, P[idx] if kind != "prevalence_only" else P))})
    ledger = ExperimentLedger("phase2_tabular", "02_tabular")
    pd.DataFrame(ceil_rows).to_csv(ledger.pres_dir / "oracle_ceiling.csv", index=False)
    print("[02] oracle ceilings done", flush=True)

    # ---------- 1. tuning (dev only) ----------
    hp = tune_all(df, dev_idx, t_cfg, device, n_cb=int(bcfg["tune_trials_catboost"]), n_lgb=int(bcfg["tune_trials_lgbm"]), n_tabm=10, cache=CACHE / "tuned_hp.json")
    t_cfg_tuned = {**t_cfg, **hp["tabm_cfg"]}
    print("[02] tuned hp:", json.dumps({k: v for k, v in hp.items() if k != "tuning_log"}, default=str)[:600], flush=True)
    status: dict[str, str] = {}

    # ---------- 2. repeated grouped CV on dev ----------
    rep_folds = repeated_group_kfold(df, dev_idx, int(bcfg["cv_folds"]), seeds)
    oof_path = CACHE / "oof_cv.pkl"
    if oof_path.exists():
        oof = pickle.load(open(oof_path, "rb"))
    else:
        oof = {}
        for r, folds in enumerate(rep_folds):
            for name in CV_MODELS + (["TabICL", "TabPFN"] if r == 0 else []):
                arr = np.full((len(df), 4), np.nan)
                try:
                    for f, (tr_ids, va_ids) in enumerate(folds):
                        fit_ids, es_ids = _inner(df, tr_ids, seed=100 * r + f)
                        p = fit_predict(name, df.iloc[fit_ids].reset_index(drop=True), df.iloc[es_ids].reset_index(drop=True),
                                        [df.iloc[va_ids].reset_index(drop=True)], seed=seeds[r] + f, hp=hp, device=device, t_cfg=t_cfg_tuned)[0]
                        arr[va_ids] = p
                    oof[(name, r)] = arr
                except BackendUnavailable as e:
                    status[name] = f"UNAVAILABLE: {e}"
                    print(f"[02] !!! {name} UNAVAILABLE: {e}", flush=True)
                    break
                except Exception:
                    status[name] = "ERROR: " + traceback.format_exc().splitlines()[-1]
                    print(f"[02] !!! {name} ERROR", traceback.format_exc(), flush=True)
                    break
            print(f"[02] CV repeat {r} done ({time.time() - t_start:.0f}s)", flush=True)
        pickle.dump(oof, open(oof_path, "wb"))
        (CACHE / "backend_status.json").write_text(json.dumps(status, indent=2))
    status = json.loads((CACHE / "backend_status.json").read_text()) if (CACHE / "backend_status.json").exists() else status
    for r in range(len(seeds)):  # ensemble from member OOFs
        if all((m, r) in oof for m in ENSEMBLE_MEMBERS):
            oof[("Ensemble", r)] = sigmoid(ens_logit({m: oof[(m, r)] for m in ENSEMBLE_MEMBERS}))
    if all((m, 0) in oof for m in ENSEMBLE_MEMBERS) and ("TabICL", 0) in oof:
        oof[("Ensemble+TabICL", 0)] = sigmoid(ens_logit({**{m: oof[(m, 0)] for m in ENSEMBLE_MEMBERS}, "TabICL": oof[("TabICL", 0)]}, ENSEMBLE_MEMBERS + ["TabICL"]))
    pickle.dump(oof, open(oof_path, "wb"))

    rows = []
    models_cv = sorted({k[0] for k in oof})
    for name in models_cv:
        reps = sorted(r for (n_, r) in oof if n_ == name)
        per_rep = [macro_pr_auc(Y[dev_idx], oof[(name, r)][dev_idx]) for r in reps]
        m0 = row_metrics(Y[dev_idx], oof[(name, reps[0])][dev_idx], lots[dev_idx], P_feat[dev_idx], n_boot, 3)
        rows.append({"split": "cv_dev_oof", "model": name, "status": "ok", "n_repeats": len(reps), "pr_auc_mean_over_repeats": float(np.mean(per_rep)),
                     "pr_auc_sd_over_repeats": float(np.std(per_rep)), **m0, "is_synthetic": True})
    for nm, st in status.items():
        rows.append({"split": "cv_dev_oof", "model": nm, "status": st, "is_synthetic": True})
    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(ledger.pres_dir / "tabular_benchmark_cv.csv", index=False)

    # paired comparisons (repeat-0 OOF, lot bootstrap)
    pair_rows = []
    ref_list = ["Ensemble", "CatBoost_v1style", "LR_eng"]
    for ref in ref_list:
        for name in models_cv:
            if name == ref or (ref, 0) not in oof or (name, 0) not in oof:
                continue
            d = paired_group_bootstrap(Y[dev_idx], oof[(name, 0)][dev_idx], oof[(ref, 0)][dev_idx], lots[dev_idx], macro_pr_auc, n_boot, 5)
            pair_rows.append({"model": name, "reference": ref, "metric": "macro_pr_auc", "diff": d["diff"], "ci_lo": d["lo"], "ci_hi": d["hi"],
                              "p_model_better": d["p_gt0"], "significant_95": d["sig"], "split": "cv_dev_oof"})
    pd.DataFrame(pair_rows).to_csv(ledger.pres_dir / "tabular_paired_comparisons.csv", index=False)
    print("[02] CV tables done", flush=True)

    # ---------- 3. final test (train on all dev) ----------
    fin_path = CACHE / "final_preds.pkl"
    if fin_path.exists():
        fin = pickle.load(open(fin_path, "rb"))
    else:
        fin, fin_models = {}, {}
        fit_ids, es_ids = _inner(df, dev_idx, seed=777)
        trf, vaf, tef = (df.iloc[i].reset_index(drop=True) for i in (fit_ids, es_ids, test_idx))
        for name in CV_MODELS + ["TabICL", "TabPFN"]:
            try:
                p, m = fit_predict(name, trf, vaf, [tef], seed=5, hp=hp, device=device, t_cfg=t_cfg_tuned, return_models=True)
                fin[name] = p[0]
                fin_models[name] = m
            except BackendUnavailable as e:
                status[name] = f"UNAVAILABLE: {e}"
        fin["Ensemble"] = sigmoid(ens_logit(fin))
        if "TabICL" in fin:
            fin["Ensemble+TabICL"] = sigmoid(ens_logit(fin, ENSEMBLE_MEMBERS + ["TabICL"]))
        pickle.dump(fin, open(fin_path, "wb"))
        (CACHE / "backend_status.json").write_text(json.dumps(status, indent=2))
    fin_rows = []
    for name, p in fin.items():
        fin_rows.append({"split": "final_test_temporal", "model": name, "status": "ok", **row_metrics(Y[test_idx], p, lots[test_idx], P_feat[test_idx], n_boot, 9), "is_synthetic": True})
    for nm, st in status.items():
        fin_rows.append({"split": "final_test_temporal", "model": nm, "status": st, "is_synthetic": True})
    # full-latent oracle row for reference
    fin_rows.append({"split": "final_test_temporal", "model": "ORACLE_feature_level", "status": "ceiling", **row_metrics(Y[test_idx], P_feat[test_idx], lots[test_idx], P_feat[test_idx], n_boot, 9), "is_synthetic": True})
    fin_rows.append({"split": "final_test_temporal", "model": "ORACLE_full_latent(not attainable)", "status": "ceiling", **row_metrics(Y[test_idx], P_full_obs[test_idx], lots[test_idx], P_feat[test_idx], n_boot, 9), "is_synthetic": True})
    final_df = pd.DataFrame(fin_rows)
    pair_f = []
    for ref in ["Ensemble", "CatBoost_v1style"]:
        for name in fin:
            if name != ref and ref in fin:
                d = paired_group_bootstrap(Y[test_idx], fin[name], fin[ref], lots[test_idx], macro_pr_auc, n_boot, 6)
                pair_f.append({"model": name, "reference": ref, "metric": "macro_pr_auc", "diff": d["diff"], "ci_lo": d["lo"], "ci_hi": d["hi"],
                               "p_model_better": d["p_gt0"], "significant_95": d["sig"], "split": "final_test_temporal"})
    pd.concat([pd.read_csv(ledger.pres_dir / "tabular_paired_comparisons.csv"), pd.DataFrame(pair_f)]).to_csv(ledger.pres_dir / "tabular_paired_comparisons.csv", index=False)
    print("[02] final test done", flush=True)

    # ---------- 4. LOGO / LOFO protocols (OOF over domain folds on dev) ----------
    ood_rows = []
    for proto, key in (("logo_style_folds", "logo_folds"), ("lofo_weave_folds", "lofo_folds")):
        cache_f = CACHE / f"{proto}.pkl"
        if cache_f.exists():
            ood_oof = pickle.load(open(cache_f, "rb"))
        else:
            ood_oof = {m: np.full((len(df), 4), np.nan) for m in ["LR_eng", "CatBoost_v1style", "CatBoost_tuned", "LightGBM_tuned", "TabM"]}
            for fi, fd in enumerate(sp[key]):
                tr_ids, te_ids = np.array(fd["train"]), np.array(fd["test"])
                fit_ids, es_ids = _inner(df, tr_ids, seed=300 + fi)
                for m in ood_oof:
                    p = fit_predict(m, df.iloc[fit_ids].reset_index(drop=True), df.iloc[es_ids].reset_index(drop=True), [df.iloc[te_ids].reset_index(drop=True)],
                                    seed=fi, hp=hp, device=device, t_cfg=t_cfg_tuned)[0]
                    ood_oof[m][te_ids] = p
            ood_oof["Ensemble"] = sigmoid(ens_logit(ood_oof))
            pickle.dump(ood_oof, open(cache_f, "wb"))
        te_all = np.concatenate([np.array(fd["test"]) for fd in sp[key]])
        for m, p in list(ood_oof.items()) + [("ORACLE_feature_level", P_feat)]:
            r = row_metrics(Y[te_all], p[te_all], lots[te_all], P_feat[te_all], n_boot, 11)
            fold_aps = []
            for fd in sp[key]:
                ti = np.array(fd["test"])
                if Y[ti].sum(0).min() > 0:
                    fold_aps.append(macro_pr_auc(Y[ti], p[ti]))
            ood_rows.append({"split": proto, "model": m, "status": "ok", **r, "worst_fold_pr_auc": float(np.min(fold_aps)), "fold_pr_auc_sd": float(np.std(fold_aps)),
                             "n_folds": len(sp[key]), "is_synthetic": True})
    pd.DataFrame(ood_rows).to_csv(ledger.pres_dir / "tabular_domain_shift_protocols.csv", index=False)
    print("[02] LOGO/LOFO done", flush=True)

    # ---------- 5. difficulty worlds ----------
    world_rows = []
    wmeta = {}
    for wname, sc in cfgs["base"]["generator"]["worlds"].items():
        wdf, worc, wm = generate_stage1_v2(12000, 4242, signal_scale=float(sc), out_dir=CACHE / f"world_{wname}", write=True)
        wpf = oracle_feature_probs(wdf, wm, n_draws=96, oracle=worc)
        wP = wpf[[f"p_feat_{h}" for h in ("skipped_stitch", "open_seam", "fabric_damage", "uneven_stitching")]].to_numpy()
        ts = wdf.groupby("lot_id")["timestamp"].min().sort_values().index.to_numpy()
        n_dev = int(0.8 * len(ts))
        is_dev = wdf["lot_id"].isin(set(ts[:n_dev])).to_numpy()
        di, ti = np.where(is_dev)[0], np.where(~is_dev)[0]
        fit_ids, es_ids = _inner(wdf, di, seed=1)
        wy = wdf[Y_COLS].to_numpy(dtype=int)
        wp = {}
        for m in ["Prevalence", "LR_eng", "CatBoost_v1style", "LightGBM_tuned", "TabM"]:
            wp[m] = fit_predict(m, wdf.iloc[fit_ids].reset_index(drop=True), wdf.iloc[es_ids].reset_index(drop=True), [wdf.iloc[ti].reset_index(drop=True)], seed=3, hp=hp, device=device, t_cfg=t_cfg_tuned)[0]
        wp["CatBoost_tuned(hp from realistic world)"] = fit_predict("CatBoost_tuned", wdf.iloc[fit_ids].reset_index(drop=True), wdf.iloc[es_ids].reset_index(drop=True), [wdf.iloc[ti].reset_index(drop=True)], seed=3, hp=hp, device=device)[0]
        wp["ORACLE_feature_level"] = wP[ti]
        for m, p in wp.items():
            world_rows.append({"split": f"world_{wname}", "model": m, "signal_scale": sc, **row_metrics(wy[ti], p, wdf["lot_id"].to_numpy()[ti], wP[ti], max(100, n_boot // 2), 13), "is_synthetic": True})
    pd.DataFrame(world_rows).to_csv(ledger.pres_dir / "tabular_generator_worlds.csv", index=False)

    # master table (back-compat with exporter/UI): final test + dev CV + protocols
    allt = pd.concat([final_df, cv_df, pd.DataFrame(ood_rows), pd.DataFrame(world_rows)], ignore_index=True)
    allt.to_csv(ledger.pres_dir / "tabular_benchmark_results.csv", index=False)
    (ledger.pres_dir / "tabpfn_status.json").write_text(json.dumps({"TabPFN": status.get("TabPFN", "ok"), "TabICL": status.get("TabICL", "ok"),
        "note": "tabpfn 10.3.0 requires one-time license acceptance + TABPFN_TOKEN (priorlabs.ai) to download weights; none available in this environment. v1 silently substituted logistic regression; v2 refuses to."}, indent=2))
    ledger.update_master_ledger("phase2_tabular", {"final_test": final_df[["model", "macro_pr_auc", "frac_of_ceiling"]].dropna().to_dict("records"), "backend_status": status,
                                                   "tuned_hp": {k: v for k, v in hp.items() if k != "tuning_log"}})
    print(f"[02 Complete] {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
