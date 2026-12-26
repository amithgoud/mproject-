"""Regression checks for selective policies."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipelines'))
from p0_reliability import upper,policies


def test_small_calibration_sample():
    assert upper(np.array([]),.1)==1
    assert upper(np.arange(8)/10,.1)==1
    assert upper(np.arange(9)/10,.1)==.8


def test_refer_empty_and_ambiguous_sets():
    y=np.repeat([[0]*4,[1]*4],25,axis=0)
    g=np.array(['a']*50)
    h=np.array(['b']*3)
    p=np.repeat([[0.],[.5],[1.]],4,axis=1)
    for c in [.1+.8*y,.9-.8*y]:
        a=dict(policies(c,y,p,g,h))
        assert (a['conditional']==np.array([[0],[2],[1]])).all()
        assert np.array_equal(a['weave'],a['selective'])
        assert a['cost'][0].sum()==0 and (a['cost'][-1]==1).all()
