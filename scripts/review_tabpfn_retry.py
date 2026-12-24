"""Compare saved TabPFN and TabICL blend outputs on identical development lots."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

BASE=Path(__file__).resolve().parents[1]/'artifacts/hypothesis_campaign'


def compare(seed):
    runs=BASE/'runs'
    with np.load(runs/f'TAB_TABPFN35_seed{seed}/predictions.npz') as a, np.load(
            runs/f'TAB_HOLDOUT_TABICLV2_seed{seed}/evaluation_predictions.npz') as b:
        np.testing.assert_array_equal(a['eval_ids'],b['eval_ids'])
        np.testing.assert_array_equal(a['eval_y'],b['y'])
        y,p,q=a['eval_y'],a['eval_p'],b['p']
        lots=b['lots']
    groups,ids=np.unique(lots,return_inverse=True)
    rng=np.random.default_rng(seed)
    diffs=[]
    for _ in range(1000):
        weights=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))[ids]
        if (weights@y).min()==0:
            continue
        diffs.append(average_precision_score(y,p,sample_weight=weights)
                     -average_precision_score(y,q,sample_weight=weights))
    lo,hi=np.quantile(diffs,[.025,.975])
    return dict(seed=seed,lots=len(groups),n=len(y),tabpfn=average_precision_score(y,p),
                blend=average_precision_score(y,q),lo=lo,hi=hi,resamples=len(diffs),
                tabpfn_brier=np.mean((p-y)**2),blend_brier=np.mean((q-y)**2))


if __name__=='__main__':
    frame=pd.DataFrame([compare(seed) for seed in (11,22,33)])
    print(frame.to_string(index=False))
    print(frame.mean())
    frame.to_csv(BASE/'reports/tabpfn_paired.csv',index=False)
