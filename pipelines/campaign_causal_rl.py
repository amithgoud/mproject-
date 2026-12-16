"""CPU-only causal and one-step policy experiments; never controls a machine.

Fresh synthetic worlds and temporal lot holdouts. Oracle latents are confined to
environment rewards/evaluation. This is a contextual bandit, NOT sequential RL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from src.tabular.generator_v2 import (
    generate_stage1_v2, _feature_dict, defect_linear_parts, full_logits,
    _obs_prob, _sigmoid, HEADS, SHIFTS, SHIFT_DEFECT_EFFECT,
)
from src.schemas.data_contracts import OEMLimitValidator

SOURCES = {
    "generalized_random_forests": "https://arxiv.org/abs/1610.01271",
    "LinUCB": "https://arxiv.org/abs/1003.0146",
    "offline_RL_review": "https://arxiv.org/abs/2005.01643",
    "CQL": "https://arxiv.org/abs/2006.04779",
    "causal_recourse": "https://arxiv.org/abs/2002.06278",
}
TREATMENTS = {
    "speed": ("machine_speed_spm", 300., 1250., 4950.),
    "hours": ("needle_hours_used", 3., .1, 22.),
    "spi": ("stitch_density_spi", 1., 6.2, 17.8),
    "foot": ("presser_foot_pressure_n", 5., 15.5, 64.),
    "imbalance": ("bobbin_tension_cn", -10. / 3.8, 12.5, 64.),
}
NUMERIC = ["fabric_gsm", "fabric_stretch_pct", "ply_count", "thread_tex", "ambient_temp_c",
           "ambient_rh_pct", "needle_size_nm", "machine_speed_spm", "upper_tension_cn",
           "bobbin_tension_cn", "stitch_density_spi", "presser_foot_pressure_n", "needle_hours_used"]
CATEGORICAL = ["fabric_weave", "needle_point_type", "operator_shift", "seam_type", "stitch_type"]
ACTIONS = [("no_change", None, 0.), ("speed_down", "machine_speed_spm", -300.),
           ("speed_up", "machine_speed_spm", 300.), ("upper_down", "upper_tension_cn", -10.),
           ("upper_up", "upper_tension_cn", 10.), ("bobbin_down", "bobbin_tension_cn", -3.),
           ("bobbin_up", "bobbin_tension_cn", 3.), ("spi_down", "stitch_density_spi", -1.),
           ("spi_up", "stitch_density_spi", 1.), ("foot_down", "presser_foot_pressure_n", -5.),
           ("foot_up", "presser_foot_pressure_n", 5.), ("replace_needle", "needle_hours_used", None)]


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def oracle_risk(df, oracle, meta):
    """Exact generator expected observed-defect risk, preserving intervention edits."""
    o = oracle.set_index("record_id").loc[df.record_id].reset_index()
    f = _feature_dict(df)
    for name, key, hidden in [("needle_hours_used", "hours", "hours_true"), ("ambient_rh_pct", "rh", "rh_true")]:
        missing = df[name].isna().to_numpy()
        f[key][missing] = o[hidden].to_numpy()[missing]
    latent = {k: o[k].to_numpy() for k in ["wear_resid", "tens_off", "feed_slip", "lint"]}
    shift = np.array([SHIFT_DEFECT_EFFECT[SHIFTS[i]] for i in o.shift_idx])
    noise = o[[f"rown_{k}" for k in range(len(HEADS))]].to_numpy()
    z = full_logits(defect_linear_parts(f, latent, shift), meta["intercepts"], meta["signal_scale"], noise)
    return 1 - np.prod([1 - _obs_prob(_sigmoid(z[h])) for h in HEADS], axis=0)


def design(train, test, exclude=()):
    cols = [c for c in NUMERIC if c not in exclude]
    a = pd.get_dummies(train[cols + CATEGORICAL], columns=CATEGORICAL, dtype=float)
    b = pd.get_dummies(test[cols + CATEGORICAL], columns=CATEGORICAL, dtype=float).reindex(columns=a.columns, fill_value=0.)
    imp = SimpleImputer(strategy="median")
    return imp.fit_transform(a), imp.transform(b), {"columns": list(a.columns), "imputer": imp}


def temporal(df):
    lots = df.lot_id.drop_duplicates().to_numpy()
    fit_lots = set(lots[:int(.8 * len(lots))])
    tr = df.lot_id.isin(fit_lots).to_numpy()
    assert not set(df.loc[tr, "lot_id"]) & set(df.loc[~tr, "lot_id"])
    return tr


def cluster_ci(values, groups, seed, n_boot=1000):
    """Lot bootstrap of mean paired evaluation quantity; not fit uncertainty."""
    rng = np.random.default_rng(seed)
    keys = np.unique(groups)
    parts = [np.flatnonzero(groups == k) for k in keys]
    means = []
    for _ in range(n_boot):
        ii = np.concatenate([parts[j] for j in rng.integers(0, len(parts), len(parts))])
        means.append(float(np.mean(values[ii])))
    return [float(x) for x in np.quantile(means, [.025, .975])]


def causal(df, oracle, meta, seed, out):
    from econml.dml import LinearDML, CausalForestDML
    rows = []
    for treatment, (column, delta, lo, hi) in TREATMENTS.items():
        started = time.time()
        d = df[df[column].notna()].reset_index(drop=True)
        tr = temporal(d)
        fit, test = d.loc[tr].copy(), d.loc[~tr].copy()
        # Both models use the same observed adjustment variables and treatment spline.
        wtr, wte, prep = design(fit, test, exclude=(column,))
        t = fit[column].to_numpy().reshape(-1, 1)
        t0 = test[column].to_numpy().reshape(-1, 1)
        t1 = np.clip(t0 + delta, lo, hi)
        support = ((t0 >= t.min()) & (t0 <= t.max()) & (t1 >= t.min()) & (t1 <= t.max())).ravel()
        fit_outcome = fit.y_any_defect.to_numpy(dtype=float)
        groups = fit.lot_id.to_numpy()
        target = test.copy()
        target[column] = t1.ravel()
        truth = oracle_risk(target, oracle, meta) - oracle_risk(test, oracle, meta)
        predictions = {}
        for method in ("LinearDML_spline", "CausalForestDML_spline"):
            begin = time.time()
            nuisance = dict(model_y=HistGradientBoostingRegressor(max_depth=4, max_iter=150, learning_rate=.06, random_state=seed),
                model_t=MultiOutputRegressor(HistGradientBoostingRegressor(max_depth=4, max_iter=100, learning_rate=.08, random_state=seed)),
                treatment_featurizer=SplineTransformer(n_knots=4, degree=1, include_bias=False, extrapolation="linear"),
                cv=GroupKFold(4), random_state=seed)
            if method.startswith("Linear"):
                model = LinearDML(**nuisance)
                model.fit(fit_outcome, t, W=wtr, groups=groups)
                pred = np.asarray(model.effect(None, T0=t0, T1=t1)).reshape(-1)
            else:
                model = CausalForestDML(**nuisance, n_estimators=400, max_depth=12, min_samples_leaf=20,
                                       n_jobs=3, inference=False)
                model.fit(fit_outcome, t, X=wtr, groups=groups)
                pred = np.asarray(model.effect(wte, T0=t0, T1=t1)).reshape(-1)
            predictions[method] = pred
            errors = pred[support] - truth[support]
            stable = support & (np.abs(truth) >= .001)
            row = dict(section="causal", seed=seed, treatment=treatment, model=method,
                is_synthetic=True, n_train=len(fit), n_test=len(test), n_supported=int(support.sum()),
                effect_rmse=float(np.sqrt(np.mean(errors**2))), effect_mae=float(np.mean(np.abs(errors))),
                ate_pred=float(pred[support].mean()), ate_oracle=float(truth[support].mean()),
                ate_bias=float(errors.mean()), individual_sign_accuracy=float(np.mean(np.sign(pred[stable]) == np.sign(truth[stable]))),
                fit_seconds=time.time()-begin, status="completed")
            rows.append(row)
            print(json.dumps(row), flush=True)
            with (out / f"{treatment}_{method}.pkl").open("wb") as f:
                pickle.dump({"model": model, "preprocessor": prep}, f)
            pd.DataFrame(rows).to_csv(out / "causal_metrics.csv", index=False)
        result = pd.DataFrame({"record_id": test.record_id, "lot_id": test.lot_id, "supported": support,
                               "oracle_effect": truth, **predictions})
        result.to_parquet(out / f"causal_{treatment}_predictions.parquet", index=False)
        diff = (predictions["CausalForestDML_spline"]-truth)**2 - (predictions["LinearDML_spline"]-truth)**2
        save(out / f"causal_{treatment}_paired.json", {"forest_minus_linear_MSE": float(diff[support].mean()),
             "lot_bootstrap_CI": cluster_ci(diff[support], test.lot_id.to_numpy()[support], seed),
             "interpretation": "Negative favors forest. Conditional evaluation CI; does not account for refitting uncertainty.",
             "total_seconds": time.time()-started})
    return rows


def action_data(df, oracle, meta, oem):
    risk, valid, costs = [], [], []
    baselines = df.to_dict("records")
    for name, col, delta in ACTIONS:
        candidate = df.copy()
        if col:
            candidate[col] = 0. if delta is None else candidate[col] + delta
        ok = np.array([oem.validate(c, b).is_valid for c, b in zip(candidate.to_dict("records"), baselines)])
        # Fixed normalized intervention penalty, not an empirically measured factory cost.
        penalty = .01 if col is not None else 0.
        risk.append(oracle_risk(candidate, oracle, meta))
        valid.append(ok)
        costs.append(np.full(len(df), penalty))
    return np.array(risk).T, np.array(valid).T, np.array(costs).T


def bandit(df, oracle, meta, seed, out):
    started = time.time()
    rng = np.random.default_rng(seed)
    oem = OEMLimitValidator()
    # Missing action variables cannot define interventions safely; eligible population is explicit.
    # pandas Copy-on-Write may expose a read-only NumPy view.
    eligible = df[NUMERIC].notna().all(axis=1).to_numpy(copy=True)
    eligible &= np.array([oem.validate(row).is_valid for row in df.to_dict("records")])
    d = df.loc[eligible].reset_index(drop=True)
    tr = temporal(d)
    train, test = d.loc[tr], d.loc[~tr]
    if len(train) < 100 or len(test) < 50:
        raise ValueError(f"Insufficient eligible contexts: train={len(train)}, test={len(test)}")
    save(out / "progress.json", dict(status="running", model="LinUCB contextual bandit", seed=seed,
         phase="preparing action rewards", step=0, max_steps=len(train), updated=time.time()))
    xtr, xte, prep = design(train, test)
    scaler = StandardScaler().fit(xtr)
    xtr = np.column_stack([np.ones(len(xtr)), np.clip(scaler.transform(xtr), -5, 5)])
    xte = np.column_stack([np.ones(len(xte)), np.clip(scaler.transform(xte), -5, 5)])
    risk, valid, costs = action_data(d, oracle, meta, oem)
    assert valid[:, 0].all()
    rt, re, vt, ve, ct, ce = risk[tr], risk[~tr], valid[tr], valid[~tr], costs[tr], costs[~tr]
    arms, dim = len(ACTIONS), xtr.shape[1]
    inv = np.repeat(np.eye(dim)[None], arms, axis=0)
    b = np.zeros((arms, dim))
    logs, curves = [], []
    # Exactly one observed Bernoulli outcome per training context, no repeated episodes.
    random_action = np.array([rng.choice(np.flatnonzero(v)) for v in vt])
    uniforms = rng.random(len(xtr))
    random_defect = (uniforms < rt[np.arange(len(xtr)), random_action]).astype(float)
    for i, x in enumerate(xtr):
        theta = np.einsum("aij,aj->ai", inv, b)
        upper = theta @ x + .5 * np.sqrt(np.maximum(0, np.einsum("i,aij,j->a", x, inv, x)))
        upper[~vt[i]] = -np.inf
        action = int(np.argmax(upper))
        defect = float(uniforms[i] < rt[i, action])
        reward = -defect - ct[i, action]
        ax = inv[action] @ x
        inv[action] -= np.outer(ax, ax) / (1 + x @ ax)
        b[action] += reward * x
        logs.append(dict(record_id=train.iloc[i].record_id, lot_id=train.iloc[i].lot_id, action=action,
                         observed_defect=defect, reward=reward, random_logged_action=int(random_action[i]),
                         random_logged_defect=float(random_defect[i])))
        if (i + 1) % 500 == 0 or i == len(xtr)-1:
            recent = logs[-500:]
            curves.append(dict(n_contexts=i+1, recent_reward=float(np.mean([v["reward"] for v in recent]))))
            save(out / "progress.json", dict(status="running", model="LinUCB contextual bandit", seed=seed,
                 phase="online training", step=i+1, max_steps=len(train),
                 recent_reward=curves[-1]["recent_reward"], updated=time.time()))
    theta = np.einsum("aij,aj->ai", inv, b)
    pred = xte @ theta.T
    pred[~ve] = -np.inf
    actions = {"LinUCB_frozen_greedy": pred.argmax(axis=1), "no_change": np.zeros(len(test), dtype=int),
               "uniform_random": np.array([rng.choice(np.flatnonzero(v)) for v in ve])}
    # Same training-context/outcome budget; supervised policy sees only randomized logged outcomes.
    eye = np.eye(arms)
    logged_x = np.column_stack([xtr, eye[random_action]])
    reward_model = HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=15, learning_rate=.05,
                                                l2_regularization=10., random_state=seed)
    save(out / "progress.json", dict(status="running", model="HGB logged-reward policy", seed=seed,
         phase="training supervised comparator", max_iterations=300, updated=time.time()))
    reward_model.fit(logged_x, -random_defect - ct[np.arange(len(ct)), random_action])
    reward_pred = np.column_stack([reward_model.predict(np.column_stack([xte, np.repeat(eye[j][None], len(xte), axis=0)])) for j in range(arms)])
    reward_pred[~ve] = -np.inf
    actions["HGB_random_logged_reward_policy"] = reward_pred.argmax(axis=1)
    # Observational-model finite action search: same number of observational rows,
    # but different feedback assumptions; reported as a separate comparison track.
    obs = HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=15, learning_rate=.05,
                                       l2_regularization=10., random_state=seed)
    obs.fit(xtr, train.y_any_defect.to_numpy(dtype=float))
    obs_preds = []
    for _, col, delta in ACTIONS:
        candidate = test.copy()
        if col:
            candidate[col] = 0. if delta is None else candidate[col] + delta
        raw = pd.get_dummies(candidate[NUMERIC+CATEGORICAL], columns=CATEGORICAL, dtype=float).reindex(columns=prep["columns"], fill_value=0.)
        xx = prep["imputer"].transform(raw)
        xx = np.column_stack([np.ones(len(xx)), np.clip(scaler.transform(xx), -5, 5)])
        obs_preds.append(obs.predict(xx))
    obs_score = np.array(obs_preds).T + ce
    obs_score[~ve] = np.inf
    actions["observational_HGB_finite_action_search"] = obs_score.argmin(axis=1)
    expected = -re - ce
    expected[~ve] = -np.inf
    actions["oracle_finite_action_upper_bound"] = expected.argmax(axis=1)
    optimal = expected.max(axis=1)
    metrics, predictions = [], []
    for name, act in actions.items():
        rowids = np.arange(len(test))
        value = expected[rowids, act]
        baseline = expected[:, 0]
        advantage = value - baseline
        assert np.isfinite(value).all(), "A policy selected an invalid action"
        assert ve[rowids, act].all(), "OEM-invalid policy action"
        row = dict(section="contextual_bandit", seed=seed, model=name, is_synthetic=True, status="completed",
                   n_train=len(train), n_test=len(test), eligible_contexts=len(d), all_contexts=len(df),
                   n_actions=arms, training_feedback_budget=len(train), expected_reward=float(value.mean()),
                   expected_defect_risk=float(re[rowids, act].mean()), expected_regret=float((optimal-value).mean()),
                   advantage_vs_no_change=float(advantage.mean()), advantage_lot_bootstrap_CI=cluster_ci(advantage, test.lot_id.to_numpy(), seed),
                   fraction_no_change=float(np.mean(act == 0)), invalid_action_rate=float(np.mean(~ve[rowids, act])),
                   feedback_track="observational_associational" if name.startswith("observational") else "one_step_randomized_or_online_simulator")
        metrics.append(row)
        predictions.append(pd.DataFrame(dict(record_id=test.record_id, lot_id=test.lot_id, model=name, action=act,
                    expected_reward=value, expected_defect_risk=re[rowids, act], oracle_best_reward=optimal)))
        print(json.dumps(row), flush=True)
    pd.DataFrame(logs).to_parquet(out / "bandit_training_feedback.parquet", index=False)
    pd.concat(predictions).to_parquet(out / "bandit_heldout_predictions.parquet", index=False)
    pd.DataFrame(curves).to_csv(out / "bandit_learning_curve.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "bandit_metrics.csv", index=False)
    np.savez_compressed(out / "bandit_models.npz", linucb_theta=theta, linucb_inverse=inv)
    with (out / "bandit_preprocessing_and_hgb.pkl").open("wb") as f:
        pickle.dump(dict(preprocessor=prep, scaler=scaler, reward_model=reward_model, observational_model=obs), f)
    save(out / "bandit_protocol.json", dict(actions=ACTIONS, alpha=.5, fixed_action_penalty=.01,
        total_seconds=time.time()-started, training_context_ids=train.record_id.tolist(), test_context_ids=test.record_id.tolist(),
        sequential_RL=False, oracle_access="Environment supplies only selected stochastic reward during learning. Full expected rewards accessible only to evaluation.",
        limitations=["Synthetic, one-step finite-action decision problem; no learned machine transitions or delayed outcomes.",
                     "No real action-outcome logs or external validation. OEM rules themselves are project assumptions.",
                     "The oracle upper bound is not a trainable model and uses privileged evaluation information.",
                     "Observational HGB is associational and uses a different feedback track; it is not an unbiased causal policy.",
                     "Only complete, initially OEM-valid contexts included. Penalty .01 is illustrative, not a measured factory cost."]))
    save(out / "progress.json", dict(status="completed", model="Contextual-bandit comparison", seed=seed,
         phase="held-out evaluation saved", step=len(train), max_steps=len(train), updated=time.time(),
         total_seconds=time.time()-started))
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "artifacts/hypothesis_campaign/causal_rl")
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    p.add_argument("--n-rows", type=int, default=12000)
    p.add_argument("--sections", nargs="+", choices=["causal", "bandit"], default=["bandit", "causal"])
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = dict(seeds=args.seeds, n_rows=args.n_rows, sections=args.sections, is_synthetic=True,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), sources=SOURCES,
                  protocol="Fresh simulator seeds; first 80% of temporal lots fit, last 20% evaluate. No historical test reused.",
                  sequential_RL_status="blocked_missing_transition_model_and_logged_trajectories")
    save(out / "config.json", config)
    state, combined = {}, []
    with threadpool_limits(limits=3):
        for seed in args.seeds:
            folder = out / f"seed_{seed}"
            folder.mkdir(exist_ok=True)
            df, oracle, meta = generate_stage1_v2(n_rows=args.n_rows, seed=seed, write=False)
            df.to_parquet(folder / "synthetic_contexts.parquet", index=False)
            oracle.to_parquet(folder / "oracle_EVALUATION_ONLY.parquet", index=False)
            save(folder / "generator_meta.json", meta)
            for section in args.sections:
                key = f"{seed}_{section}"
                state[key] = dict(status="running", started=time.time())
                save(out / "status.json", state)
                try:
                    combined.extend(globals()[section](df, oracle, meta, seed, folder))
                    state[key].update(status="completed", finished=time.time())
                except Exception as exc:
                    state[key].update(status="failed", error=repr(exc), finished=time.time())
                    (folder / f"{section}_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                    traceback.print_exc()
                save(out / "status.json", state)
                save(out / "results.json", combined)
    if any(v["status"] == "failed" for v in state.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
