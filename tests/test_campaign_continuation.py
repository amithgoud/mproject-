import importlib
import sys
from pathlib import Path
import numpy as np
import pytest


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module


def test_pending_jobs_match_inventory(module):
    jobs=module('campaign_extension').plan()
    scope=module('campaign_inventory').scope
    assert len(jobs)==len({job[0] for job in jobs})==30
    mapped=set()
    for _,_,script,*args in jobs:
        assert (Path(__file__).resolve().parents[1]/script).is_file()
        ids=scope(Path(script).name,args)
        assert ids
        mapped.update(ids)
    assert len(mapped)==33
    assert {'RL_OFFLINE','RL_SIMULATED_PPO','FUSION_TRANSFORMER','TEL_CHRONOS2','DATA_TABDDPM'}.isdisjoint(mapped)


def test_report_boundary_is_private(module,monkeypatch,tmp_path):
    reporter=module('campaign_pending_reports')
    monkeypatch.setattr(reporter,'BASE',tmp_path)
    event={'start':1,'end':2,'returncode':1,'failed':['local/private/path']}
    assert reporter.snapshot(['a','b'],{'a':event}) is None
    result=reporter.snapshot(['a'],{'a':event})
    assert 'private' not in result and '| a | 1 |' in result


def test_interventions_mask_invalid_choices(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'pipelines'))
    from campaign_decisions import choose
    scores=np.array([[.5,.3,.1],[.1,.3,.4]])
    valid=np.array([[True,True,False],[True,True,True]])
    np.testing.assert_array_equal(choose(scores,valid),[1,0])
    valid[0,0]=False
    with pytest.raises(ValueError):
        choose(scores,valid)
