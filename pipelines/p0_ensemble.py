"""P0 synthetic tabular ensembles. Only calibration rows train the combiners."""
import hashlib
import json
import os
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch

from p0_common import progress
from campaign_tabular_telemetry import ROOT, OUT, YCOLS, tab_data, checkpoint, js

DEST = ROOT / 'artifacts/p0/ensemble'
SEEDS = (11, 22, 33)
MEMBERS = ('LR_RAW','LR_ENG','CATBOOST','LIGHTGBM','EXTRA_TREES','EBM','REALMLP','TABICLV2',
           'REFERENCE_FTTRANSFORMER','REFERENCE_TABM','TABPFN35')
EPOCHS = 60
N_BOOT = 500


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def load_seed(seed, folder):
    df, parts = tab_data(seed)
    dev = np.concatenate(parts)
    split = json.loads((ROOT/'data/processed/stage1_splits.json').read_text())
    require(np.array_equal(np.sort(dev), np.sort(split['dev_idx'])), 'Wrong development population')
    require(len(np.unique(dev)) == len(dev) and not set(dev).intersection(split['final_test_idx']), 'ID leakage')
    group_sets = [set(df.iloc[idx].lot_id) for idx in [*parts,split['final_test_idx']]]
    require(sum(map(len,group_sets)) == len(set.union(*group_sets)), 'Lot leakage')
    require(df.iloc[dev].record_id.is_unique and df.iloc[dev].lot_id.notna().all(), 'Bad record IDs or lots')
    frames = [df.iloc[idx] for idx in parts[2:]]
    truth = [d[YCOLS].to_numpy(dtype=int) for d in frames]
    branches = [[],[]]
    hashes = {}
    for member in MEMBERS:
        source = OUT/f'TAB_{member}_seed{seed}'
        meta = json.loads((source/'result.json').read_text())
        require(meta['seed']==seed and meta['status']=='completed' and meta['is_synthetic']
                and meta['split_id']==f'tab_dev_lots_{seed}', str(source))
        cuts = json.loads((source/'split.json').read_text())
        keys = ('fit','validation' if 'validation' in cuts else 'early_stop','calibration',
                'evaluation' if 'evaluation' in cuts else 'development_eval')
        for key, expected in zip(keys, parts):
            require(np.array_equal(cuts[key],expected), f'{source} split {key}')
        file = source/'predictions.npz'
        hashes[member] = hashlib.sha256(file.read_bytes()).hexdigest()
        with np.load(file,allow_pickle=False) as pred:
            for j,prefix in enumerate(['cal','eval']):
                require(np.array_equal(pred[prefix+'_ids'],parts[j+2]), f'{source} ID mismatch')
                require(np.array_equal(pred[prefix+'_y'],truth[j]), f'{source} target mismatch')
                p = pred[prefix+'_p'].astype(float)
                require(p.shape==truth[j].shape and np.all((p>=0)&(p<=1)), f'{source} bad probabilities')
                branches[j].append(p)
    js(folder/'manifest.json',dict(seed=seed,members=MEMBERS,heads=YCOLS,sha256=hashes,
       lot_counts=list(map(len,group_sets)),calibration=parts[2].tolist(),evaluation=parts[3].tolist(),
       epochs=EPOCHS,bootstrap=N_BOOT,worker=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    return frames, truth, [np.stack(v,axis=-1) for v in branches]


def features(df,p,vocab):
    fabric = df.fabric_weave.to_numpy()[:,None] == vocab[None,:]
    context = np.broadcast_to(fabric[:,None,:], (*p.shape[:2],len(vocab)))
    return np.concatenate([context,p.mean(-1,keepdims=True),p.std(-1,keepdims=True),p],axis=2)


def learn_gate(seed,folder,x,z,p,y):
    # Per-head linear gating into convex combinations. No evaluation-driven stopping.
    torch.manual_seed(seed)
    mu,sd = x.mean(0), x.std(0).clip(.01)
    def tensor(a):
        return torch.tensor(a,dtype=torch.float32)
    train = tensor((x-mu)/sd)
    pred,target = tensor(p),tensor(y)
    theta = torch.nn.Parameter(torch.zeros(x.shape[1],x.shape[2],p.shape[2]))
    bias = torch.nn.Parameter(torch.zeros(p.shape[1:]))
    opt = torch.optim.Adam([theta,bias],lr=.015)
    def weights(f):
        return torch.softmax(torch.einsum('nhd,hdm->nhm',f,theta)+bias,-1)
    history = []
    for epoch in range(1,EPOCHS+1):
        opt.zero_grad()
        w = weights(train)
        mixed = (pred*w).sum(-1).clamp(1e-6,1-1e-6)
        loss = torch.nn.functional.binary_cross_entropy(mixed,target)
        objective = loss + .05*((w-1/len(MEMBERS))**2).sum(-1).mean()
        objective.backward()
        opt.step()
        history.append(dict(epoch=epoch,train_loss=loss.item(),objective=objective.item()))
        progress(f'Ensemble gate seed {seed}',epoch,EPOCHS,detail='calibration only',train_loss=loss.item())
        if epoch%10==0 or epoch==1:
            state = dict(epoch=epoch,theta=theta.detach(),bias=bias.detach(),optimizer=opt.state_dict(),
                         mu=tensor(mu),sd=tensor(sd),members=MEMBERS,history=history)
            checkpoint(folder/f'gate_{epoch:03}.pt',state,torch.save)
            pd.DataFrame(history).to_csv(folder/'training.csv',index=False)
    with torch.no_grad():
        return weights(tensor((z-mu)/sd)).numpy()


def combine(seed,folder,frames,cal_y,cal,ev):
    scores = {m:ev[:,:,i] for i,m in enumerate(MEMBERS)}
    scores['legacy_mean'] = ev[:,:,:8].mean(-1)
    scores['equal_mean'] = ev.mean(-1)
    best = np.argmax([average_precision_score(cal_y,cal[:,:,i]) for i in range(len(MEMBERS))])
    scores['calibration_best'] = scores[MEMBERS[best]]
    models = []
    for h,col in enumerate(YCOLS):
        progress(f'Stack seed {seed}',h+1,len(YCOLS),detail=col)
        model = LogisticRegression(C=.1,max_iter=2000).fit(cal[:,h],cal_y[:,h])
        models.append(model)
        checkpoint(folder/f'stack_{h}.pkl',model)
    scores['stack'] = np.column_stack([m.predict_proba(ev[:,h])[:,1] for h,m in enumerate(models)])
    vocab = np.unique(frames[0].fabric_weave)
    squared = (cal-cal_y[:,:,None])**2
    global_loss = squared.mean(0)
    local = {}
    for fabric in vocab:
        keep = frames[0].fabric_weave.to_numpy()==fabric
        local[fabric] = (squared[keep].sum(0)+100*global_loss)/(keep.sum()+100)
    checkpoint(folder/'combiner.pkl',dict(vocab=vocab,global_loss=global_loss,local=local,best=MEMBERS[best]))
    # Inverse smoothed per-weave Brier and disagreement-adjusted global Brier.
    fabric_loss = np.stack([local.get(f,global_loss) for f in frames[1].fabric_weave])
    weights = {}
    for key,err in [('fabric',fabric_loss),('uncertainty',global_loss+(ev-ev.mean(-1,keepdims=True))**2)]:
        progress(f'{key} seed {seed}',1,1,detail='inverse risk weighting')
        raw = 1/(err+1e-4)
        weights[key] = raw/raw.sum(-1,keepdims=True)
    weights['dynamic_gate'] = learn_gate(seed,folder,features(frames[0],cal,vocab),
                                          features(frames[1],ev,vocab),cal,cal_y)
    for key,w in weights.items():
        require(np.allclose(w.sum(-1),1) and np.all(w>=0), 'Invalid weights')
        scores[key] = (ev*w).sum(-1)
    np.savez_compressed(folder/'weights.npz',**weights)
    return scores,MEMBERS[best]


def bootstrap(y,p,w):
    # Multinomial cluster weights. Collapse tied scores before calculating AP.
    values = np.zeros(len(w))
    for a,b in zip(y.T,p.T):
        idx = np.argsort(-b)
        ends = np.flatnonzero(np.r_[np.diff(b[idx])!=0,True])
        ww = w[:,idx]
        tp = np.cumsum(ww*a[idx],axis=1)[:,ends]
        n = np.cumsum(ww,axis=1)[:,ends]
        pos = tp[:,-1].astype(float)
        pos[pos==0] = np.nan
        values += (np.diff(tp,axis=1,prepend=0)*tp/np.maximum(n,1)).sum(1)/pos
    return values/y.shape[1]


def report(seed,frame,y,scores,selected):
    folder = DEST/f'seed{seed}'
    lots,codes = np.unique(frame.lot_id,return_inverse=True)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(lots),np.full(len(lots),1/len(lots)),size=N_BOOT)[:,codes]
    w = np.vstack([np.ones((1,len(y)),dtype=int),w])
    np.savez_compressed(folder/'evaluation.npz',y=y,ids=frame.index.to_numpy(),
                        lots=np.asarray(frame.lot_id,dtype=str),**scores)
    metrics,groups,paired = [],[],[]
    distributions = {}
    for i,(name,p) in enumerate(scores.items(),1):
        progress(f'Ensemble review seed {seed}',i,len(scores),detail=name)
        dist = bootstrap(y,p,w)
        ap = average_precision_score(y,p)
        require(np.isclose(ap,dist[0]), 'AP cross-check failed')
        distributions[name] = dist
        q = p.clip(1e-8,1-1e-8)
        metrics.append(dict(seed=seed,model=name,macro_ap=ap,brier=((p-y)**2).mean(),
                            log_loss=-np.mean(y*np.log(q)+(1-y)*np.log1p(-q)),selected=selected))
        for fabric in ['ALL',*sorted(frame.fabric_weave.unique())]:
            ix = np.ones(len(frame),dtype=bool) if fabric=='ALL' else frame.fabric_weave.to_numpy()==fabric
            for h,label in enumerate(YCOLS):
                a,b = y[ix,h],p[ix,h]
                groups.append(dict(seed=seed,model=name,fabric=fabric,head=label,n=len(a),positives=a.sum(),
                    ap=average_precision_score(a,b) if 0<a.sum()<len(a) else None,brier=((a-b)**2).mean()))
    for name,dist in distributions.items():
        for ref in ['equal_mean','stack','calibration_best','TABICLV2']:
            if ref==name:continue
            diff=dist-distributions[ref]
            valid=diff[1:][np.isfinite(diff[1:])]
            lo,hi=np.quantile(valid,[.025,.975]) if len(valid)>=.9*N_BOOT else (None,None)
            paired.append(dict(seed=seed,model=name,reference=ref,ap_difference=diff[0],low=lo,high=hi,
                               valid_resamples=len(valid),lots=len(lots)))
    for filename,rows in [('metrics',metrics),('subgroups',groups),('paired',paired)]:
        pd.DataFrame(rows).to_csv(folder/(filename+'.csv'),index=False)


def main():
    torch.set_num_threads(2)
    for seed in SEEDS:
        folder=DEST/f'seed{seed}'
        folder.mkdir(parents=True,exist_ok=True)
        progress('Ensemble integrity checks',SEEDS.index(seed)+1,len(SEEDS),detail=str(seed))
        frames,y,(cal,ev)=load_seed(seed,folder)
        scores,selected=combine(seed,folder,frames,y[0],cal,ev)
        report(seed,frames[1],y[1],scores,selected)
    def merged(name):
        df=pd.concat([pd.read_csv(DEST/f'seed{s}'/(name+'.csv')) for s in SEEDS],ignore_index=True)
        df.to_csv(DEST/(name+'.csv'),index=False)
        return df
    metrics=merged('metrics')
    paired=merged('paired')
    merged('subgroups')
    summary=metrics.groupby('model').agg(mean_ap=('macro_ap','mean'),sd_ap=('macro_ap','std'),
        mean_brier=('brier','mean'),mean_log_loss=('log_loss','mean')).sort_values('mean_ap',ascending=False)
    summary.to_csv(DEST/'summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,7),layout='constrained')
    for ax,col in zip(axes,['macro_ap','brier']):
        metrics.pivot(index='model',columns='seed',values=col).loc[summary.index].plot(ax=ax,style='o')
        ax.set_xticks(range(len(summary)),summary.index,rotation=65,ha='right')
        ax.set_ylabel(col)
    fig.savefig(DEST/'comparison.png')
    plt.close(fig)
    rows=paired[paired.model.isin(['fabric','uncertainty','dynamic_gate','stack']) & (paired.reference=='equal_mean')]
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    ax.hlines(range(len(rows)),rows.low,rows.high)
    ax.scatter(rows.ap_difference,range(len(rows)))
    ax.set_yticks(range(len(rows)),rows.model+' '+rows.seed.astype(str))
    ax.axvline(0,ls='--',color='gray')
    ax.set_xlabel('Macro AP change vs equal mean | 95% paired lot bootstrap')
    fig.savefig(DEST/'paired.png')
    plt.close(fig)
    js(DEST/'summary.json',dict(status='completed',seeds=SEEDS,models=summary.reset_index().to_dict('records'),
       limitations=['Synthetic development only. Repeated splits overlap. No production promotion.',
                    'Calibration-only fitting. Historical final test untouched. Conditional intervals exclude training uncertainty.',
                    'Uncertainty is disagreement plus calibration Brier, not a calibrated confidence interval.']))
    progress('Ensemble review',3,3,detail='Reports saved')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
