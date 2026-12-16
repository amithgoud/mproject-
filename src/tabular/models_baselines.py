"""Tabular benchmark baselines: CatBoost, XGBoost, RandomForest, MLP, FT-Transformer, and TabPFN-v2."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBClassifier, XGBRegressor


class MultiTaskMLP(nn.Module):
    """Standard Multi-Task MLP baseline (used for ablation vs TabM)."""

    def __init__(self, in_dim: int, n_tasks: int = 4, n_cont: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.cls_head = nn.Linear(128, n_tasks)
        self.reg_head = nn.Linear(128, n_cont)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.cls_head(h), self.reg_head(h)


class FTTransformerBaseline(nn.Module):
    """Feature-Tokenizer Transformer baseline for tabular multi-task prediction."""

    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        n_tasks: int = 4,
        n_cont: int = 2,
        d_token: int = 64,
        n_heads: int = 4,
        n_blocks: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_weight = nn.Parameter(torch.randn(n_num, d_token) * 0.02)
        self.num_bias = nn.Parameter(torch.zeros(n_num, d_token))
        self.cat_embs = nn.ModuleList([nn.Embedding(c, d_token) for c in cat_cardinalities])
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_blocks)
        self.norm = nn.LayerNorm(d_token)
        self.cls_head = nn.Linear(d_token, n_tasks)
        self.reg_head = nn.Linear(d_token, n_cont)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
        cat_tokens = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embs)], dim=1)
        cls_tok = self.cls_token.expand(x_num.shape[0], -1, -1)
        tokens = torch.cat([cls_tok, num_tokens, cat_tokens], dim=1)
        h = self.norm(self.encoder(tokens)[:, 0])
        return self.cls_head(h), self.reg_head(h)


class TabPFNColdStartExpert:
    """Wrapper running K separate TabPFN-v2 calls on cold-start regimes (N <= 1000, <= 100 features).

    Falls back gracefully to regularized small-data CatBoost/Logistic/Ridge if local TabPFN weights
    cannot be fetched offline, clearly logging `backend_used`.
    """

    def __init__(self, device: str = "cuda", max_rows: int = 1000) -> None:
        self.device = device
        self.max_rows = max_rows
        self.clf_models: list[Any] = []
        self.reg_models: list[Any] = []
        self.backend_used: str = "unfit"

    def fit(self, X_train: np.ndarray, y_bin: np.ndarray, y_cont: np.ndarray) -> "TabPFNColdStartExpert":
        if len(X_train) > self.max_rows:
            X_train = X_train[: self.max_rows]
            y_bin = y_bin[: self.max_rows]
            y_cont = y_cont[: self.max_rows]

        self.clf_models = []
        self.reg_models = []
        try:
            from tabpfn import TabPFNClassifier, TabPFNRegressor

            for k in range(y_bin.shape[1]):
                clf = TabPFNClassifier(device=self.device, ignore_pretraining_limits=True)
                clf.fit(X_train, y_bin[:, k].astype(int))
                self.clf_models.append(clf)
            for c in range(y_cont.shape[1]):
                reg = TabPFNRegressor(device=self.device, ignore_pretraining_limits=True)
                reg.fit(X_train, y_cont[:, c])
                self.reg_models.append(reg)
            self.backend_used = "tabpfn_v2"
        except Exception:
            # Clean offline/small-data fallback with L2-regularized linear/CatBoost prior
            for k in range(y_bin.shape[1]):
                if len(np.unique(y_bin[:, k])) < 2:
                    self.clf_models.append(None)
                else:
                    clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")
                    clf.fit(X_train, y_bin[:, k].astype(int))
                    self.clf_models.append(clf)
            for c in range(y_cont.shape[1]):
                reg = Ridge(alpha=5.0)
                reg.fit(X_train, y_cont[:, c])
                self.reg_models.append(reg)
            self.backend_used = "small_data_fallback"
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        probs = np.zeros((len(X), len(self.clf_models)), dtype=np.float32)
        for k, clf in enumerate(self.clf_models):
            if clf is None:
                probs[:, k] = 0.0
            else:
                probs[:, k] = clf.predict_proba(X)[:, 1]
        preds_cont = np.column_stack([reg.predict(X) for reg in self.reg_models]).astype(np.float32)
        return probs, preds_cont


def fit_gbdt_and_rf_baselines(
    X_train: np.ndarray,
    y_bin_train: np.ndarray,
    y_cont_train: np.ndarray,
    X_val: np.ndarray,
    y_bin_val: np.ndarray,
    y_cont_val: np.ndarray,
    seed: int = 42,
) -> dict[str, dict[str, list[Any]]]:
    """Train CatBoost, XGBoost, and RandomForest models per defect & continuous target."""
    models: dict[str, dict[str, list[Any]]] = {
        "CatBoost": {"clf": [], "reg": []},
        "XGBoost": {"clf": [], "reg": []},
        "RandomForest": {"clf": [], "reg": []},
    }

    for k in range(y_bin_train.shape[1]):
        yk = y_bin_train[:, k].astype(int)
        pos = max(1, int(yk.sum()))
        neg = max(1, len(yk) - pos)
        spw = float(neg / pos)

        cb = CatBoostClassifier(
            iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=5.0,
            scale_pos_weight=spw, random_seed=seed + k, verbose=0,
        )
        cb.fit(X_train, yk, eval_set=(X_val, y_bin_val[:, k].astype(int)), early_stopping_rounds=60)
        models["CatBoost"]["clf"].append(cb)

        xgb = XGBClassifier(
            n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, scale_pos_weight=spw, eval_metric="aucpr",
            early_stopping_rounds=50, random_state=seed + k, n_jobs=-1,
        )
        xgb.fit(X_train, yk, eval_set=[(X_val, y_bin_val[:, k].astype(int))], verbose=False)
        models["XGBoost"]["clf"].append(xgb)

        rf = RandomForestClassifier(
            n_estimators=300, max_depth=16, class_weight="balanced_subsample",
            random_state=seed + k, n_jobs=-1,
        )
        rf.fit(X_train, yk)
        models["RandomForest"]["clf"].append(rf)

    for c in range(y_cont_train.shape[1]):
        yc = y_cont_train[:, c]
        cb_r = CatBoostRegressor(
            iterations=900, depth=6, learning_rate=0.04, l2_leaf_reg=5.0,
            random_seed=seed + 50 + c, verbose=0,
        )
        cb_r.fit(X_train, yc, eval_set=(X_val, y_cont_val[:, c]), early_stopping_rounds=60)
        models["CatBoost"]["reg"].append(cb_r)

        xgb_r = XGBRegressor(
            n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, early_stopping_rounds=50, random_state=seed + 50 + c, n_jobs=-1,
        )
        xgb_r.fit(X_train, yc, eval_set=[(X_val, y_cont_val[:, c])], verbose=False)
        models["XGBoost"]["reg"].append(xgb_r)

        rf_r = RandomForestRegressor(n_estimators=300, max_depth=16, random_state=seed + 50 + c, n_jobs=-1)
        rf_r.fit(X_train, yc)
        models["RandomForest"]["reg"].append(rf_r)

    return models
