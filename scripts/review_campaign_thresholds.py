"""Retrospective operating-point diagnostics. No fitting to evaluation labels."""
from pathlib import Path
import json
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]/'artifacts/hypothesis_campaign'
RUNS = BASE/'runs'
OUT = BASE/'reports'/'threshold_review'


def alarm_checks():
    records = []
    for seed in (11,22,33):
        folder = RUNS/f'TEL_PREFIX_ALARMS_seed{seed}'
        with np.load(folder/'prefix_scores.npz') as d:
            assert not set(d['eval_ids']) & set(d['cal_ids'])
            y = d['eval_y'].astype(bool)
            for stop in [20,40,60,86]:
                ix = d['lengths'] <= stop
                for persistence in (1,3,5):
                    def score(x):
                        windows = np.lib.stride_tricks.sliding_window_view(x[:,ix],persistence,axis=1)
                        return windows.min(axis=2).max(axis=1)
                    calibration = score(d['cal_p'])[d['cal_y']==0]
                    evaluation = score(d['eval_p'])
                    for target in (.01,.025,.05,.1):
                        threshold = np.quantile(calibration,1-target,method='higher')
                        alert = evaluation>threshold
                        records.append(dict(seed=seed,stop=stop,consecutive=persistence,
                            nominal=target,threshold=threshold,cal_fpr=(calibration>threshold).mean(),
                            recall=alert[y].mean(),fpr=alert[~y].mean(),workload=alert.mean(),
                            false_alarms=int(alert[~y].sum()),misses=int((~alert[y]).sum())))
    return pd.DataFrame(records)


def cover_checks():
    sys.path.insert(0,str(BASE.parents[1]))
    from src.tabular.features import flat_matrix
    table=pd.read_parquet(BASE.parents[1]/'data/synthetic/stage1_process.parquet')
    pieces=[]
    for seed in (11,22,33):
        df=pd.read_csv(RUNS/f'CAL_ADAPTIVE_CONFORMAL_seed{seed}'/'stream.csv')
        pieces.append(df.assign(seed=seed))
        folder=RUNS/f'CAL_ADAPTIVE_CONFORMAL_seed{seed}'
        split=json.loads((folder/'split.json').read_text())
        assert not set(split['cal']) & set(split['stream'])
        cal=table.iloc[split['cal']]
        for col,part in df[df.method=='adaptive'].groupby('head'):
            np.testing.assert_array_equal(part.id,split['stream'])
            np.testing.assert_array_equal(part.label,table.iloc[part.id][col])
            with (folder/f'{col}.pkl').open('rb') as f:
                fitted=pickle.load(f)
            p=fitted.predict_proba(flat_matrix(cal,True))[:,1]
            np.testing.assert_allclose(part.p,fitted.predict_proba(
                flat_matrix(table.iloc[part.id],True))[:,1],atol=1e-6)
            def quantile(scores):
                rank=int(np.ceil(.9*(len(scores)+1)))
                return np.sort(scores)[rank-1] if rank<=len(scores) else 1.
            zero=part.p<=quantile(p[cal[col]==0])
            one=1-part.p<=quantile(1-p[cal[col]==1])
            pieces.append(part.assign(method='class_conditional',seed=seed,
                coverage=np.where(part.label==1,one,zero),review=zero==one,positive_in_set=one))
    data=pd.concat(pieces)
    assert not data.duplicated(['id','head','method']).any()
    data['miss_without_review']=(data.label==1)&~data.positive_in_set&~data.review
    data['positive_coverage']=data.coverage.where(data.label==1)
    return data.groupby(['method','head']).agg(n=('id','size'),positives=('label','sum'),
        coverage=('coverage','mean'),positive_coverage=('positive_coverage','mean'),
        reviews=('review','mean'),missed_unreviewed=('miss_without_review','sum')).reset_index()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    alarms=alarm_checks()
    cover=cover_checks()
    print(cover.assign(covered_pos=cover.positive_coverage*cover.positives,
                       reviewed=cover.reviews*cover.n).groupby('method')[
        ['positives','covered_pos','reviewed','missed_unreviewed']].sum())
    alarms.to_csv(OUT/'alarm_grid.csv',index=False)
    cover.to_csv(OUT/'coverage.csv',index=False)
    avg=alarms.groupby(['stop','consecutive','nominal']).mean().reset_index()
    avg.to_csv(OUT/'mean_over_seeds.csv',index=False)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for n,g in avg[avg.stop==86].groupby('consecutive'):
        ax.plot(g.fpr,g.recall,'o-',label=f'{n} consecutive')
    ax.set(xlabel='False alarm rate on normal seams',ylabel='Recall on anomalous seams',
           title='ASM • 86 readings, calibration-only thresholds',xlim=(0,1),ylim=(0,1))
    ax.axvline(.05,ls=':',color='gray')
    ax.legend()
    g=cover[cover.method=='adaptive']
    pos=np.arange(len(g))
    bx.barh(pos+.18,g.coverage,height=.34,label='Overall')
    bx.barh(pos-.18,g.positive_coverage,height=.34,label='Defects only')
    bx.set_yticks(pos,g['head'].str[2:].str.replace('_',' '))
    bx.set(xlim=(0,1),xlabel='Fraction covered',title='Synthetic • adaptive prediction sets')
    bx.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2)
    fig.savefig(OUT/'operating_points.png',dpi=150)
    print(avg[avg.stop==86][['consecutive','nominal','recall','fpr','workload']].round(4).to_string(index=False))
    print(cover.round(4).to_string(index=False))


if __name__=='__main__':
    main()
