from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
from vision_v3_compare import centered, metrics, validate_pool, weights, normal_screen, hierarchical


def test_normal_centering_is_per_fabric():
    x = np.array([[2., 2.], [3., 4.], [10., 10.], [11., 12.]])
    groups = np.array(["A","A","B","B"])
    result = centered(x, groups, np.array([0,1,0,1]))
    np.testing.assert_allclose(result, [[0,0],[1,2],[0,0],[1,2]])
    with pytest.raises(ValueError):
        centered(x, groups, np.array([0,0,1,1]))


def test_pool_requires_disjoint_normal_references():
    ids = np.arange(27)
    y = np.zeros(27)
    pool = {"ids": ids, "query": [25,26], "support": np.tile(np.arange(25), (30,1))}
    assert list(validate_pool(pool, ids, y)) == [25,26]
    with pytest.raises(AssertionError):
        validate_pool({**pool, "query": [24]}, ids, y)
    y[0]=1
    with pytest.raises(AssertionError):
        validate_pool(pool, ids, y)


def test_binary_recall_is_distinct_from_class_accuracy():
    cm = np.eye(8, dtype=int)
    cm[1,2]=1
    cm[2,0]=1
    cm[0,3]=1
    stats = metrics(cm)
    assert stats["accuracy"] == pytest.approx(8/11)
    assert stats["recall"] == pytest.approx(8/9)
    assert stats["fpr"] == pytest.approx(.5)
    assert stats["macro_f1"] == pytest.approx(f1_score([*range(8),1,2,0],[*range(8),2,0,3],average="macro"))


def test_weight_fitting_is_convex_and_prefers_correct_member():
    y = np.array([0,1,0,1])
    good = np.eye(2)[y]*.8+.1
    w = weights(np.stack([good, 1-good]), y)
    assert np.isclose(w.sum(),1) and (w>=0).all() and w[0]>w[1]


def test_normal_screen_uses_only_disjoint_support_and_keeps_ties_normal():
    p = np.array([[.3,.7]]*25+[[.3,.7],[.1,.9]])
    result = normal_screen(p, np.arange(25), np.array([25,26]))
    assert result.argmax(1).tolist()==[0,1]
    assert p[25,0]==.3
    with pytest.raises(ValueError):
        normal_screen(p,np.arange(25),np.array([24]))


def test_hierarchical_preserves_normal_score_and_conditional_ratios():
    p=hierarchical(np.array([[.4,.2,.4]]),np.array([[.2,.6,.2]]))
    np.testing.assert_allclose(p,[[.4,.45,.15]])
