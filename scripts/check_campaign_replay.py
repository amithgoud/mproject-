"""Verify saved recurrent predictions and profile matched CPU batch-one latency."""
from pathlib import Path
import json
import sys
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipelines'))
from campaign_tabular_telemetry import OUT, tel_data, js


def main():
    torch.set_num_threads(2)
    xs,ys,_,_=tel_data()
    x=torch.tensor(xs[3],dtype=torch.float32)
    rows=[]
    for name in ('LSTM','GRU','RNN'):
        for seed in (11,22,33):
            folder=OUT/f'TEL_{name}_seed{seed}'
            if not (folder/'best.pt').exists():
                raise RuntimeError(str(folder))
            begin=perf_counter()
            model=nn.Module()
            model.encoder=getattr(nn,name)(1,128,num_layers=2,batch_first=True,dropout=.2)
            model.head=nn.Linear(128,1)
            model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
            model.eval()
            def score(batch):
                return model.head(model.encoder(batch)[0][:,-1]).sigmoid().flatten()
            with torch.inference_mode():
                score(x[:1])
                cold=1000*(perf_counter()-begin)
                times=[]
                for i in range(110):
                    start=perf_counter()
                    score(x[i:i+1])
                    if i>=10:
                        times.append(1000*(perf_counter()-start))
                replay=score(x).numpy()
                model.cuda()
                gpu=torch.cat([score(b.cuda()).cpu() for b in x.split(128)]).numpy()
            with np.load(folder/'predictions.npz') as saved:
                np.testing.assert_array_equal(saved['eval_y'].flatten(),ys[3])
                delta=np.abs(saved['eval_p'].flatten()-replay)
                rows.append(dict(model=name,seed=seed,n=len(x),cpu_difference=float(delta.max()),
                                 max_difference=float(np.abs(saved['eval_p'].flatten()-gpu).max()),
                                 cpu_threshold_changes=int(((replay>=.5)!=(gpu>=.5)).sum()),
                                 load_first_ms=cold,p50_ms=np.median(times),p95_ms=np.percentile(times,95)))
    report=OUT.parent/'reports/recurrent_replay.csv'
    df=pd.DataFrame(rows)
    df.to_csv(report,index=False)
    print(df.to_string(index=False))
    ok=bool(df.max_difference.max()<1e-4)
    js(OUT/'ENG_RUNTIME_recurrent'/'result.json',dict(model='Recurrent CPU replay',hypothesis_id='ENG_RUNTIME',
       status='completed' if ok else 'failed',comparison_complete=False,is_synthetic=False,
       split_id='asm_contiguous_fit_early_cal_eval_v1',metrics=dict(max_difference=df.max_difference.max()),
       limitations=['CPU model load plus first call, warmed process. Two threads, batch one. No GPU memory profile.']))
    if not ok:
        raise RuntimeError('Prediction mismatch')


if __name__=='__main__':
    main()
