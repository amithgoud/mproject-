"""Optuna tuning on DEV lots only (grouped 3-fold CV, objective = macro log-loss). The final test lots are never touched."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.tabular.zoo import DEFAULT_HP, Y_COLS, fit_predict
from src.utils.metrics import log_loss_np

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _folds(df: pd.DataFrame, idx: np.ndarray, n: int = 3, seed: int = 999):
    sub = df.iloc[idx]
    sg = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    return [(idx[a], idx[b]) for a, b in sg.split(sub, sub["y_any_defect"], sub["lot_id"])]


def _inner(df: pd.DataFrame, ids: np.ndarray, seed: int, frac: float = 0.15):
    lots = df.iloc[ids]["lot_id"].unique()
    rng = np.random.default_rng(seed)
    vl = set(rng.choice(lots, max(1, int(frac * len(lots))), replace=False))
    m = df.iloc[ids]["lot_id"].isin(vl).to_numpy()
    return ids[~m], ids[m]


def _score(df: pd.DataFrame, idx: np.ndarray, name: str, hp: dict[str, Any], t_cfg: dict[str, Any], device: str) -> float:
    lls = []
    for k, (tr_ids, va_ids) in enumerate(_folds(df, idx)):
        fit_ids, es_ids = _inner(df, tr_ids, seed=k)
        p = fit_predict(name, df.iloc[fit_ids].reset_index(drop=True), df.iloc[es_ids].reset_index(drop=True), [df.iloc[va_ids].reset_index(drop=True)],
                        seed=k, hp=hp, device=device, t_cfg=t_cfg)[0]
        y = df.iloc[va_ids][Y_COLS].to_numpy()
        lls.append(np.mean([log_loss_np(y[:, j], p[:, j]) for j in range(y.shape[1])]))
    return float(np.mean(lls))


def tune_all(df: pd.DataFrame, dev_idx: np.ndarray, t_cfg: dict[str, Any], device: str, n_cb: int = 20, n_lgb: int = 30, n_tabm: int = 10,
             cache: Path | None = None, seed: int = 0) -> dict[str, Any]:
    if cache is not None and cache.exists():
        return json.loads(cache.read_text())
    hp = json.loads(json.dumps(DEFAULT_HP))
    log: dict[str, Any] = {}

    # LR regularisation
    best = min([0.03, 0.1, 0.3, 1.0], key=lambda C: _score(df, dev_idx, "LR_eng", {"lr_C": C}, t_cfg, device))
    hp["lr_C"] = best

    def run(name: str, space, n: int, key: str):
        def obj(tr):
            cand = space(tr)
            return _score(df, dev_idx, name, {key: cand}, t_cfg, device)
        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        st.optimize(obj, n_trials=n)
        log[name] = {"best_value": st.best_value, "n_trials": n, "baseline_default": None}
        return st.best_params

    hp["lgbm_tuned"] = {**hp["lgbm_tuned"], **run("LightGBM_tuned", lambda t: {**DEFAULT_HP["lgbm_tuned"],
        "num_leaves": t.suggest_int("num_leaves", 4, 24), "learning_rate": t.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "min_child_samples": t.suggest_int("min_child_samples", 15, 120), "reg_lambda": t.suggest_float("reg_lambda", 1.0, 50.0, log=True),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0), "subsample": t.suggest_float("subsample", 0.5, 1.0)}, n_lgb, "lgbm_tuned")}
    hp["catboost_tuned"] = {**hp["catboost_tuned"], **run("CatBoost_tuned", lambda t: {**DEFAULT_HP["catboost_tuned"],
        "depth": t.suggest_int("depth", 3, 7), "learning_rate": t.suggest_float("learning_rate", 0.02, 0.1, log=True),
        "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1.0, 40.0, log=True), "rsm": t.suggest_float("rsm", 0.5, 1.0)}, n_cb, "catboost_tuned")}
    # TabM: random search over the few knobs that matter at this data size
    rng = np.random.default_rng(seed)
    best_t, best_v = dict(t_cfg), 1e9
    trials = []
    for i in range(n_tabm):
        cand = dict(t_cfg)
        cand.update(dropout=float(rng.choice([0.2, 0.3, 0.4])), weight_decay=float(rng.choice([1e-3, 1e-2, 5e-2])), lr=float(rng.choice([3e-4, 1e-3])),
                    hidden_dims=[[128, 128], [256, 128], [256, 256, 128]][int(rng.integers(0, 3))],
                    plr_n_bins=int(rng.choice([8, 16, 32])), k_ensemble=int(rng.choice([8, 16, 32])))
        v = _score(df, dev_idx, "TabM", {}, cand, device)
        trials.append({"cfg": {k: cand[k] for k in ("dropout", "weight_decay", "lr", "hidden_dims", "plr_n_bins", "k_ensemble")}, "val_logloss": v})
        if v < best_v:
            best_v, best_t = v, cand
    hp["tabm_cfg"] = best_t
    log["TabM"] = {"best_value": best_v, "n_trials": n_tabm, "trials": trials}
    hp["tuning_log"] = log
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(hp, indent=2, default=str))
    return hp
