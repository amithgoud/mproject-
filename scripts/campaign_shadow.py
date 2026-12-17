"""Read-only shadow review of matched synthetic branch predictions."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/hypothesis_campaign'


def paired(y, candidate, baseline, lots, n=400):
    if not y.shape==candidate.shape==baseline.shape or len(lots)!=len(y):
        raise ValueError("Inputs must share the same examples and targets")
    unique, codes=np.unique(lots,return_inverse=True)
    groups=[np.flatnonzero(codes==i) for i in range(len(unique))]
    if len(groups)<2:
        raise ValueError("At least two independent lots required")
    rng=np.random.default_rng(42)
    def ap(p,idx):
        return average_precision_score(y[idx],p[idx])
    delta=[]
    for _ in range(n):
        idx=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        if y[idx].sum(axis=0).min()>0:
            delta.append(ap(candidate,idx)-ap(baseline,idx))
    if len(delta)<.9*n:
        raise ValueError("Too few usable resamples")
    lo,hi=np.quantile(delta,[.025,.975])
    gain=ap(candidate,slice(None))-ap(baseline,slice(None))
    brier=np.mean((candidate-y)**2-(baseline-y)**2)
    return dict(ap_change=gain,lo=lo,hi=hi,brier_change=brier,valid_resamples=len(delta),
                statistical_screen=bool(lo>0 and brier<=0))


def main():
    rows=[]
    frame=pd.read_parquet(ROOT/'data/synthetic/stage1_process.parquet')
    ids=json.loads((ROOT/'data/processed/stage1_splits.json').read_text())['final_test_idx']
    ref=frame.iloc[ids]
    truth=ref[['y_skipped_stitch','y_open_seam','y_fabric_damage','y_uneven_stitching']].to_numpy()
    for mode in ['STACKING','DROPOUT','EMBRACENET']:
        for seed in [11,22,33]:
            path=BASE/f'runs/FUSION_{mode}_seed{seed}'
            assert json.loads((path/'result.json').read_text())['status']=='completed'
            with np.load(path/'evaluation_predictions.npz') as d:
                np.testing.assert_array_equal(ids,d['eval_ids'])
                np.testing.assert_array_equal(truth,d['y'])
                rows.append(dict(mode=mode,seed=seed,**paired(truth,d['p'],d['baseline'],ref.lot_id)))
    out=BASE/'reports'
    df=pd.DataFrame(rows)
    df.to_csv(out/'shadow.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    ax.errorbar(df.ap_change,range(len(df)),xerr=[df.ap_change-df.lo,df.hi-df.ap_change],fmt='o')
    ax.set_yticks(range(len(df)),df['mode']+' '+df.seed.astype(str))
    ax.axvline(0,color='grey',linestyle='--')
    ax.set_title('Synthetic temporal set | paired lot bootstrap, 95% intervals')
    ax.set_xlabel('Macro average precision change from tabular ensemble')
    fig.tight_layout()
    fig.savefig(out/'shadow.png')
    result=dict(hypothesis_id='ENG_PROMOTION',model='Offline fusion shadow comparison',
                status='completed',is_synthetic=True,comparison_complete=False,
                split_id='historical_synthetic_temporal',decision='HOLD',
                metrics=dict(trials=len(df),passed_statistical_screen=int(df.statistical_screen.sum())),
                limitations=['Reused synthetic holdout. No live deployment or fresh factory evaluation.',
                             'Intervals conditional on fitted models. Same lots across seeds. No multiplicity adjustment.',
                             'Promotion requires real validation, calibration, runtime and human review.'])
    folder=BASE/'runs/ENG_PROMOTION_shadow'
    folder.mkdir(exist_ok=True)
    tmp=folder/'result.tmp'
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(folder/'result.json')
    print(df.to_string(index=False))


if __name__=='__main__':
    main()
