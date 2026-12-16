"""Constrained multi-objective BO v2 (BoTorch MixedSingleTaskGP + qLogNEHVI with an outcome constraint).

Changes vs v1: calibrated probabilities (Venn-Abers ensemble scorer), feasibility enters the acquisition as an OUTCOME CONSTRAINT
(not a post-hoc filter), search window = OEM bounds intersected with max-step-delta, restarts/raw samples from config, and a
benchmark harness comparing BO with scrambled-Sobol and uniform-random search under equal evaluation budgets using ORACLE regret
(true generator risk of the configuration each method picks) over many seeds/garments.
Objectives (maximise): [-P_any_calibrated, -adjustment_cost, +normalised_speed]; constraint: max-head Venn-Abers upper prob <= tau.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
from botorch.fit import fit_gpytorch_mll
from botorch.models.gp_regression_mixed import MixedSingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf_mixed
from botorch.utils.multi_objective.hypervolume import Hypervolume
from gpytorch.mlls import ExactMarginalLogLikelihood
from scipy.stats import qmc

from src.optimization.recourse import CONT, _options
from src.schemas.data_contracts import OEMLimitValidator

REF = np.array([-1.0, -1.0, 0.0])


class BOProblem:
    """Black-box over u in [0,1]^5 (OEM window) x needle size. `evaluate` uses the calibrated surrogate scorer."""

    def __init__(self, baseline_row: pd.Series, scorer: Any, oem: OEMLimitValidator, tau: float = 0.15) -> None:
        self.base = {k: (v.item() if hasattr(v, "item") else v) for k, v in baseline_row.to_dict().items()}
        # a worn needle is replaced as part of any recommendation (reported separately); optimisation is over machine settings
        self.base["needle_hours_used"] = 0.0
        self.opt = _options(self.base, oem)
        self.scorer, self.oem, self.tau = scorer, oem, tau
        self.lo = np.array([self.opt["win"][c][0] for c in CONT])
        self.hi = np.array([self.opt["win"][c][1] for c in CONT])
        self.base_cont = np.array([float(self.base[c]) for c in CONT])
        self.base_u = np.clip((self.base_cont - self.lo) / np.maximum(1e-9, self.hi - self.lo), 0, 1)
        self.nm_opts = [float(n) for n in self.opt["nm"]]
        gb = oem.cfg["global_bounds"]["machine_speed_spm"]
        self.speed_rng = (float(gb["min"]), float(gb["max"]))

    def rows(self, X: np.ndarray) -> pd.DataFrame:
        recs = []
        for x in X:
            r = dict(self.base)
            for c, u, lo, hi in zip(CONT, np.clip(x[:5], 0, 1), self.lo, self.hi):
                r[c] = float(lo + u * (hi - lo))
            r["needle_size_nm"] = int(round(float(x[5])))
            recs.append(r)
        return pd.DataFrame(recs)

    def evaluate(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        df = self.rows(X)
        valid = np.array([self.oem.validate(r).is_valid for r in df.to_dict("records")])
        s = self.scorer.predict(df)
        risk = 1 - np.prod(1 - s["prob"], axis=1)
        slack = s["prob_hi"].max(axis=1) - self.tau
        u = np.clip(X[:, :5], 0, 1)
        adj = np.mean(np.abs(u - self.base_u[None, :]), axis=1)
        spd = (df["machine_speed_spm"].to_numpy() - self.speed_rng[0]) / (self.speed_rng[1] - self.speed_rng[0])
        Y = np.column_stack([-risk, -adj, spd])
        return Y, slack, valid, df


def _sobol(rng_seed: int, n: int, nm_opts: list[float]) -> np.ndarray:
    u = qmc.Sobol(6, scramble=True, seed=rng_seed).random(n)
    nm = np.array(nm_opts)[np.minimum((u[:, 5] * len(nm_opts)).astype(int), len(nm_opts) - 1)]
    return np.column_stack([u[:, :5], nm])


def _random(rng: np.random.Generator, n: int, nm_opts: list[float]) -> np.ndarray:
    return np.column_stack([rng.random((n, 5)), rng.choice(nm_opts, n)])


def run_bo(problem: BOProblem, n_initial: int = 12, n_iters: int = 6, q: int = 2, num_restarts: int = 6, raw_samples: int = 256, seed: int = 0) -> dict[str, Any]:
    X0 = _sobol(seed, n_initial, problem.nm_opts)
    Y0, g0, _, _ = problem.evaluate(X0)
    trX = torch.tensor(X0, dtype=torch.double)
    trY = torch.tensor(np.column_stack([Y0, g0]), dtype=torch.double)
    nm_lo, nm_hi = min(problem.nm_opts), max(problem.nm_opts)
    bounds = torch.tensor([[0.0] * 5 + [nm_lo], [1.0] * 5 + [max(nm_hi, nm_lo + 1e-6)]], dtype=torch.double)
    fixed = [{5: float(n)} for n in problem.nm_opts]
    ref = torch.tensor(REF, dtype=torch.double)
    for _ in range(n_iters):
        gp = MixedSingleTaskGP(trX, trY, cat_dims=[5], outcome_transform=Standardize(m=4))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        acq = qLogNoisyExpectedHypervolumeImprovement(
            model=gp, ref_point=ref.tolist(), X_baseline=trX, prune_baseline=True,
            objective=IdentityMCMultiOutputObjective(outcomes=[0, 1, 2]), constraints=[lambda Z: Z[..., 3]])
        cand, _ = optimize_acqf_mixed(acq, bounds=bounds, q=q, num_restarts=num_restarts, raw_samples=raw_samples, fixed_features_list=fixed)
        Xn = cand.detach().cpu().numpy()
        Yn, gn, _, _ = problem.evaluate(Xn)
        trX = torch.cat([trX, torch.tensor(Xn, dtype=torch.double)])
        trY = torch.cat([trY, torch.tensor(np.column_stack([Yn, gn]), dtype=torch.double)])
    Y = trY.numpy()
    return {"X": trX.numpy(), "Y": Y[:, :3], "slack": Y[:, 3]}


def pick_best(Y: np.ndarray, slack: np.ndarray, valid: np.ndarray | None = None) -> int:
    feas = slack <= 0
    if valid is not None:
        feas &= valid
    idx = np.where(feas)[0] if feas.any() else np.arange(len(Y))
    score = Y[idx, 0] - 0.1 * (-Y[idx, 1])  # risk dominates, small penalty on adjustment cost
    return int(idx[int(np.argmax(score))])


def hypervolume(Y: np.ndarray, slack: np.ndarray) -> float:
    feas = Y[slack <= 0]
    if len(feas) == 0:
        return 0.0
    hv = Hypervolume(ref_point=torch.tensor(REF, dtype=torch.double))
    return float(hv.compute(torch.tensor(feas, dtype=torch.double)))


def run_constrained_multiobj_bo(baseline_row: pd.Series, scorer: Any, oem: OEMLimitValidator, n_initial: int = 12, n_trials: int = 12, batch_q: int = 2,
                                tau: float = 0.15, seed: int = 0, num_restarts: int = 6, raw_samples: int = 256, **_: Any) -> dict[str, Any]:
    """Convenience single run (used by the facade-level tooling). Returns best configuration under the calibrated surrogate."""
    prob = BOProblem(baseline_row, scorer, oem, tau)
    res = run_bo(prob, n_initial, max(1, n_trials // batch_q), batch_q, num_restarts, raw_samples, seed)
    _, _, valid, df = prob.evaluate(res["X"])
    b = pick_best(res["Y"], res["slack"], valid)
    row = df.iloc[b]
    return {"best_params": {c: round(float(row[c]), 2) for c in CONT} | {"needle_size_nm": int(row["needle_size_nm"]), "needle_hours_used": 0.0},
            "best_risk_any_calibrated": float(-res["Y"][b, 0]), "best_adj_cost": float(-res["Y"][b, 1]), "constraint_slack": float(res["slack"][b]),
            "feasible_rate": float((res["slack"] <= 0).mean()), "oem_violation_rate": float(1 - valid.mean()), "hypervolume": hypervolume(res["Y"], res["slack"]),
            "n_evaluations": int(len(res["Y"])), "all_Y": res["Y"].tolist()}


def benchmark_garment(baseline_row: pd.Series, scorer: Any, oem: OEMLimitValidator, oracle_risk: Callable[[pd.DataFrame], np.ndarray], seed: int,
                      tau: float = 0.15, n_initial: int = 12, n_iters: int = 6, q: int = 2, n_ref: int = 1024, **kw: Any) -> list[dict[str, Any]]:
    """One garment, equal budgets (n_initial + n_iters*q evaluations) for BO / Sobol / Random. Oracle regret per method."""
    prob = BOProblem(baseline_row, scorer, oem, tau)
    budget = n_initial + n_iters * q
    rng = np.random.default_rng(seed)
    methods = {"BO_qLogNEHVI": run_bo(prob, n_initial, n_iters, q, seed=seed, **kw)}
    Xs = _sobol(seed + 1000, budget, prob.nm_opts)
    Ys, gs, _, _ = prob.evaluate(Xs)
    methods["Sobol"] = {"X": Xs, "Y": Ys, "slack": gs}
    Xr = _random(rng, budget, prob.nm_opts)
    Yr, gr, _, _ = prob.evaluate(Xr)
    methods["Random"] = {"X": Xr, "Y": Yr, "slack": gr}
    # reference: best oracle risk among a large Sobol set (same constraint on the surrogate)
    Xref = _sobol(seed + 2000, n_ref, prob.nm_opts)
    Yref, gref, vref, dref = prob.evaluate(Xref)
    o_ref = oracle_risk(dref)
    feas_ref = (gref <= 0) & vref
    ref_best = float(o_ref[feas_ref].min()) if feas_ref.any() else float(o_ref.min())
    base_df = pd.DataFrame([prob.base])
    o_base = float(oracle_risk(base_df)[0])
    out = []
    for name, r in methods.items():
        _, _, valid, df = prob.evaluate(r["X"])
        b = pick_best(r["Y"], r["slack"], valid)
        o_all = oracle_risk(df)
        out.append({"method": name, "seed": seed, "budget": budget, "picked_surrogate_risk": float(-r["Y"][b, 0]), "picked_oracle_risk": float(o_all[b]),
                    "oracle_regret": float(o_all[b] - ref_best), "oracle_baseline_risk": o_base, "oracle_reduction": o_base - float(o_all[b]),
                    "best_oracle_in_evals": float(o_all[(r["slack"] <= 0) & valid].min()) if ((r["slack"] <= 0) & valid).any() else float(o_all.min()),
                    "feasible_rate": float((r["slack"] <= 0).mean()), "oem_violation_rate": float(1 - valid.mean()), "hypervolume_surrogate": hypervolume(r["Y"], r["slack"]),
                    "picked_constraint_slack": float(r["slack"][b])})
    return out
