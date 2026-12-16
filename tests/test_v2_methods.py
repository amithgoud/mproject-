"""Unit tests for the v2 honest-protocol components (all synthetic, deterministic, no GPU needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.fusion.stage_gated_stacker import OffsetLogitFusion
from src.optimization.botorch_opt import hypervolume, pick_best
from src.uncertainty.calibration import PlattCalibrator, VennAbersCalibrator
from src.uncertainty.conformal import RiskBinnedLAC, RiskControlledTriage
from src.utils.stats import group_bootstrap, macro_pr_auc


def _sim(n, seed):
    r = np.random.default_rng(seed)
    z = r.normal(-2.2, 1.4, size=(n, 3))
    p = 1 / (1 + np.exp(-z))
    return p, (r.random((n, 3)) < p).astype(int)


def test_crc_fnr_controlled_on_average():
    fnrs = []
    for s in range(40):
        pc, yc = _sim(3000, s)
        pt, yt = _sim(6000, 1000 + s)
        t = RiskControlledTriage(alpha_fnr=0.2).fit(pc, yc)
        fnrs.append([r["fnr"] for r in t.evaluate(pt, yt)])
    assert np.mean(fnrs) <= 0.2 + 0.02  # marginal guarantee E[FNR] <= alpha (small MC slack)


def test_crc_flags_everything_when_uncontrollable():
    p = np.random.default_rng(0).random((50, 1))
    y = np.zeros((50, 1), int)
    y[0, 0] = 1  # n=1 positive: alpha=0.1 cannot be controlled -> threshold 0
    assert RiskControlledTriage(alpha_fnr=0.1).fit(p, y).thresholds[0] == 0.0


def test_risk_binned_lac_coverage():
    pc, yc = _sim(8000, 1)
    pt, yt = _sim(8000, 2)
    lac = RiskBinnedLAC(alpha=0.1).fit(pc, yc)
    rows = lac.evaluate(pt, yt, ["a", "b", "c"])
    assert all(r["coverage"] >= 0.88 for r in rows)  # target 0.90, finite-sample slack


def test_venn_abers_interval_ordered_and_calibrated():
    r = np.random.default_rng(0)
    z = r.normal(-2, 1.5, 6000)
    y = (r.random(6000) < 1 / (1 + np.exp(-z))).astype(int)
    va = VennAbersCalibrator().fit(z[:4000], y[:4000])
    p, lo, hi = va.predict(z[4000:])
    assert np.all(lo <= hi + 1e-9) and np.all((p >= lo - 1e-9) & (p <= hi + 1e-9))
    assert abs(p.mean() - y[4000:].mean()) < 0.02
    pl = PlattCalibrator().fit(z[:4000], y[:4000]).predict(z[4000:])
    assert abs((pl[0] if isinstance(pl, tuple) else pl).mean() - y[4000:].mean()) < 0.02


def test_fusion_missing_modality_equals_stage1():
    r = np.random.default_rng(0)
    n = 1500
    z1 = r.normal(-2, 1, (n, 4))
    y = (r.random((n, 4)) < 1 / (1 + np.exp(-z1))).astype(int)
    f2 = r.normal(size=(n, 5)).astype(np.float32)
    f3 = r.normal(size=(n, 5)).astype(np.float32)
    a2 = (r.random(n) < 0.4).astype(np.float32)
    a3 = (r.random(n) < 0.3).astype(np.float32)
    f2[a2 == 0] = 0
    f3[a3 == 0] = 0
    m = OffsetLogitFusion(l2=3.0).fit(z1, y, f2, a2, f3, a3)
    out = m.predict_logit(z1, f2, a2, f3, a3)
    none = (a2 == 0) & (a3 == 0)
    assert none.sum() > 100
    assert np.allclose(out[none], z1[none], atol=1e-6)
    # features of an absent modality must not influence the output
    f2b = f2.copy()
    f2b[a2 == 0] = 99.0
    assert np.allclose(m.predict_logit(z1, f2b, a2, f3, a3), out, atol=1e-6)


def test_bo_pick_best_respects_feasibility_and_hv_monotone():
    Y = np.array([[0.9, -1.0, -0.1], [0.5, -0.5, -0.1], [0.99, -2.0, -0.1]])
    slack = np.array([0.1, -0.1, 0.2])  # only index 1 feasible
    assert pick_best(Y, slack) == 1
    assert hypervolume(Y, np.ones(3)) == 0.0  # no feasible point -> zero HV


def test_group_bootstrap_ci_contains_estimate():
    r = np.random.default_rng(0)
    p, y = _sim(3000, 3)
    lots = r.integers(0, 150, 3000)
    b = group_bootstrap(y, p, lots, macro_pr_auc, 100, 0)
    assert b["lo"] <= b["est"] <= b["hi"]


def test_stage1_isolation_rejects_oracle_columns():
    from src.schemas.data_contracts import assert_stage1_causal_isolation
    with pytest.raises(Exception):
        assert_stage1_causal_isolation(["a", "p_true_open_seam"])


def test_rag_numeric_grounding_and_superseded_gate():
    from src.rag.verifier import is_superseded_doc, numeric_grounding
    ok, miss = numeric_grounding("Replace the needle at 8 hours and keep speed under 3600 SPM.", ["Max continuous hours 8.0 hours", "Speed 1200 - 3600"])
    assert ok and not miss
    ok, miss = numeric_grounding("Run at 4800 SPM.", ["Speed 1200 - 3600"])
    assert not ok and miss == ["4800"]
    assert is_superseded_doc("Legacy_Bulletin_1998_Superseded.pdf") and not is_superseded_doc("OEM_Lockstitch_Manual_Rev2026.pdf")


def test_dml_recovers_oracle_direction_for_needle_hours():
    from src.optimization.causal_dml import estimate_dml_dose_response
    from src.tabular.generator_v2 import generate_stage1_v2
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        df, orc, _ = generate_stage1_v2(5000, 321, 0.7, out_dir=Path(td), write=True)
    tab, _ = estimate_dml_dose_response(df, orc, treatments=["hours"], adjust_shift=True, n_boot=0, seed=0)
    r = tab.iloc[0]
    assert r["oracle_effect"] > 0 and r["dml_effect_on_p_any"] > 0  # more needle hours -> more defects, in both oracle and estimate


def test_yaml_values_are_the_ones_used():
    from src.utils.config import load_all_configs
    c = load_all_configs()
    assert float(c["tabular_tabm"]["tabm"]["focal_gamma"]) == 0.0  # plain BCE, loss really switches off focal
    from src.tabular.losses import FocalBCEWithLogitsLoss
    import torch
    x, y = torch.randn(64, 4), (torch.rand(64, 4) < 0.1).float()
    l0 = FocalBCEWithLogitsLoss(gamma=0.0)(x, y)
    l_bce = torch.nn.functional.binary_cross_entropy_with_logits(x, y)
    assert abs(float(l0) - float(l_bce)) < 1e-6
