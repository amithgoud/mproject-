"""Model zoo for the honest tabular benchmark. Every model: fit on `tr`, (optionally early-stop on `va`), predict raw
probabilities [N, 4] for each frame in `te_list`. NO calibration is applied here.

Backends that cannot run raise BackendUnavailable (never a silent fallback). `status` is recorded in result tables.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.schemas.data_contracts import STAGE1_DEFECT_TARGETS
from src.tabular.features import GBDT_CAT_COLS, flat_matrix, gbdt_frame
from src.tabular.preprocessing import TabularStage1Preprocessor
from src.tabular.train_nn import predict_mlp, predict_tabm, train_mlp, train_tabm

Y_COLS = list(STAGE1_DEFECT_TARGETS)


class BackendUnavailable(RuntimeError):
    pass


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


DEFAULT_HP: dict[str, Any] = {
    "catboost_tuned": {"depth": 4, "learning_rate": 0.04, "l2_leaf_reg": 10.0, "iterations": 1200, "rsm": 0.8},
    "lgbm_tuned": {"num_leaves": 8, "learning_rate": 0.03, "min_child_samples": 40, "reg_lambda": 10.0, "colsample_bytree": 0.7,
                   "subsample": 0.8, "n_estimators": 1500},
    "lr_C": 0.3,
}


def _targets(df: pd.DataFrame) -> np.ndarray:
    return df[Y_COLS].to_numpy(dtype=int)


def fit_predict(name: str, tr: pd.DataFrame, va: pd.DataFrame | None, te_list: list[pd.DataFrame], seed: int = 0,
                hp: dict[str, Any] | None = None, device: str = "cuda", t_cfg: dict[str, Any] | None = None,
                return_models: bool = False) -> list[np.ndarray] | tuple[list[np.ndarray], Any]:
    hp = {**DEFAULT_HP, **(hp or {})}
    Ytr = _targets(tr)
    K = Ytr.shape[1]
    models: Any = None
    if name == "Prevalence":
        outs = [np.tile(Ytr.mean(0), (len(t), 1)) for t in te_list]

    elif name in ("LR_raw", "LR_eng"):
        eng = name == "LR_eng"
        Xtr = flat_matrix(tr, eng)
        mdls = []
        for k in range(K):
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=hp["lr_C"], max_iter=2000))
            m.fit(Xtr.to_numpy(), Ytr[:, k])
            mdls.append(m)
        outs = [np.column_stack([m.predict_proba(flat_matrix(t, eng).to_numpy())[:, 1] for m in mdls]) for t in te_list]
        models = mdls

    elif name == "RandomForest":
        Xtr = flat_matrix(tr, False).fillna(-1).to_numpy()
        mdls = [RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features=0.5, n_jobs=-1, random_state=seed + k).fit(Xtr, Ytr[:, k]) for k in range(K)]
        outs = [np.column_stack([m.predict_proba(flat_matrix(t, False).fillna(-1).to_numpy())[:, 1] for m in mdls]) for t in te_list]
        models = mdls

    elif name in ("CatBoost_v1style", "CatBoost_tuned"):
        from catboost import CatBoostClassifier

        v1 = name == "CatBoost_v1style"
        mdls = []
        Xtr = flat_matrix(tr, False) if v1 else gbdt_frame(tr, as_category=False)
        Xva = None if va is None else (flat_matrix(va, False) if v1 else gbdt_frame(va, as_category=False))
        cat_feats = None if v1 else list(GBDT_CAT_COLS)
        for k in range(K):
            yk = Ytr[:, k]
            if v1:  # replicates the legacy configuration (class-weighted, depth 6, flat one-hot)
                kw = dict(iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=5.0, scale_pos_weight=float((len(yk) - yk.sum()) / max(1, yk.sum())))
            else:
                p = hp["catboost_tuned"]
                kw = dict(iterations=p["iterations"], depth=p["depth"], learning_rate=p["learning_rate"], l2_leaf_reg=p["l2_leaf_reg"], rsm=p["rsm"])
            m = CatBoostClassifier(random_seed=seed + k, verbose=0, thread_count=-1, **kw)
            if Xva is not None:
                m.fit(Xtr, yk, cat_features=cat_feats, eval_set=(Xva, _targets(va)[:, k]), early_stopping_rounds=80)
            else:
                m.fit(Xtr, yk, cat_features=cat_feats)
            mdls.append(m)
        outs = [np.column_stack([m.predict_proba(flat_matrix(t, False) if v1 else gbdt_frame(t, False))[:, 1] for m in mdls]) for t in te_list]
        models = mdls

    elif name == "LightGBM_tuned":
        import lightgbm as lgb

        p = hp["lgbm_tuned"]
        Xtr = gbdt_frame(tr, as_category=True)
        mdls = []
        for k in range(K):
            m = lgb.LGBMClassifier(num_leaves=p["num_leaves"], learning_rate=p["learning_rate"], min_child_samples=p["min_child_samples"],
                                   reg_lambda=p["reg_lambda"], colsample_bytree=p["colsample_bytree"], subsample=p["subsample"], subsample_freq=1,
                                   n_estimators=p["n_estimators"], random_state=seed + k, verbose=-1, n_jobs=8)
            if va is not None:
                m.fit(Xtr, Ytr[:, k], eval_set=[(gbdt_frame(va, True), _targets(va)[:, k])], callbacks=[lgb.early_stopping(80, verbose=False)])
            else:
                m.fit(Xtr, Ytr[:, k])
            mdls.append(m)
        outs = [np.column_stack([m.predict_proba(gbdt_frame(t, True))[:, 1] for m in mdls]) for t in te_list]
        models = mdls

    elif name == "TabM":
        prep = TabularStage1Preprocessor(n_bins=int((t_cfg or {}).get("plr_n_bins", 48))).fit(tr)
        model, info = train_tabm(prep, tr, va if va is not None else tr, t_cfg, device, seed=seed)
        outs = [predict_tabm(model, prep, t, device)["probs_mean"] for t in te_list]
        models = {"prep": prep, "model": model, "info": info}

    elif name == "MLP":
        Xtr = flat_matrix(tr, False)
        med = Xtr.median()
        Xv = (flat_matrix(va, False) if va is not None else Xtr).fillna(med).to_numpy(dtype=np.float32)
        net = train_mlp(Xtr.fillna(med).to_numpy(dtype=np.float32), Ytr.astype(np.float32), Xv, _targets(va if va is not None else tr).astype(np.float32), device, seed=seed)
        outs = [predict_mlp(net, flat_matrix(t, False).fillna(med).to_numpy(dtype=np.float32), device) for t in te_list]
        models = net

    elif name == "TabICL":
        try:
            from tabicl import TabICLClassifier
        except Exception as e:  # pragma: no cover
            raise BackendUnavailable(f"tabicl import failed: {e!r}")
        Xtr = flat_matrix(tr, True)
        med = Xtr.median()
        cols = []
        for k in range(K):
            c = TabICLClassifier(device=device, random_state=seed + k)
            c.fit(Xtr.fillna(med).to_numpy(dtype=np.float32), Ytr[:, k])
            cols.append(c)
        outs = [np.column_stack([c.predict_proba(flat_matrix(t, True).fillna(med).to_numpy(dtype=np.float32))[:, 1] for c in cols]) for t in te_list]

    elif name == "TabPFN":
        try:
            from tabpfn import TabPFNClassifier

            Xtr = flat_matrix(tr, True)
            med = Xtr.median()
            cols = []
            for k in range(K):
                c = TabPFNClassifier(device=device)
                c.fit(Xtr.fillna(med).to_numpy(dtype=np.float32), Ytr[:, k])
                cols.append(c)
            outs = [np.column_stack([c.predict_proba(flat_matrix(t, True).fillna(med).to_numpy(dtype=np.float32))[:, 1] for c in cols]) for t in te_list]
        except Exception as e:
            raise BackendUnavailable(f"TabPFN could not run: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
    else:
        raise KeyError(name)
    return (outs, models) if return_models else outs


def predict_component(name: str, model: Any, df: pd.DataFrame) -> np.ndarray:
    """Probabilities [N,4] of an already-fitted production component (CatBoost_tuned / LightGBM_tuned / LR_eng)."""
    if name == "LR_eng":
        X = flat_matrix(df, True).to_numpy()
        return np.column_stack([m.predict_proba(X)[:, 1] for m in model])
    if name == "CatBoost_tuned":
        X = gbdt_frame(df, False)
        return np.column_stack([m.predict_proba(X)[:, 1] for m in model])
    if name == "LightGBM_tuned":
        X = gbdt_frame(df, True)
        return np.column_stack([m.predict_proba(X)[:, 1] for m in model])
    raise KeyError(name)
