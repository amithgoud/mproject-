"""Normal-only adaptation on development fabrics with fixed disjoint queries."""
import json,pickle
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
from p0_common import BASE,ROOT,progress,write_json

OUT=BASE/'vision'
HOME=ROOT/'artifacts/hypothesis_campaign'
SIZES=[5,10,25,50,100]


def features(folder,split,n):
    return np.concatenate([torch.load(folder/f'{split}_{i}.pt',map_location='cpu',weights_only=True).numpy()
                           for i in range(0,n,128)])


def metrics(y,p):
    return dict(accuracy=(y==p).mean(),recall=(p[y>0]>0).mean(),fpr=(p[y==0]>0).mean())


def main():
    OUT.mkdir(exist_ok=True)
    all_rows=[]
    for seed in (11,22,33):
        folder=HOME/f'runs/VIS_DINOV3_CLASSIFIER_seed{seed}'
        split=json.loads((folder/'split.json').read_text())
        ids=np.array(split['evaluation'])
        train=split['train']
        data=np.load(folder/'evaluation_predictions.npz')
        assert np.array_equal(ids,data['ids'])
        y=data['y'].argmax(1)
        with (folder/'classifier.pkl').open('rb') as f:
            clf=pickle.load(f)
        x=features(folder,'evaluation',len(ids))
        source=features(folder,'train',len(train))
        mu=source[np.array(['/0. Normal/' in s for s in train])].mean(0)
        assert np.allclose(clf.predict_proba(x),data['p'],atol=1e-5)
        banks={}
        for key,path in [('v2',HOME/f'runs/AD_DINOV2_BANK_seed{seed}'),
                         ('v3',HOME/f'blocked_retry/20261223_220511/AD_DINOV3_BANK_seed{seed}')]:
            a=np.load(path/'anomaly_scores.npz')
            assert np.array_equal(ids,a['ids'])
            normal=np.array(['/0. Normal/' in s for s in a['val_ids']])
            banks[key]=a['score'],np.quantile(a['val_score'][normal],.95)
        groups=np.array([s.split('.')[0] for s in ids])
        for group in np.unique(groups):
            rng=np.random.default_rng(seed+ord(group))
            available=np.flatnonzero((groups==group)&(y==0))
            count=max(k for k in SIZES if k<=len(available)-25)
            support=rng.choice(available,count,replace=False)
            query=np.flatnonzero((groups==group)&~np.isin(np.arange(len(ids)),support))
            assert len(query)>0 and (y[query]==0).sum()>0
            draws=np.stack([rng.permutation(support) for _ in range(30)])
            np.savez(OUT/f'{seed}_{group}.npz',ids=ids,query=query,support=draws)
            rows=[]
            for rep,draw in enumerate(draws):
                def record(model,k,target,pred):
                    rows.append(dict(seed=seed,fabric=group,repeat=rep,model=model,k=k,n=len(query),
                                     normal=(target==0).sum(),**metrics(target,pred)))
                for k in [0]+SIZES:
                    if k>count:
                        continue
                    idx=draw[:k]
                    shift=x[idx].mean(0)-mu if k else 0
                    record('DINOv3 center',k,y[query],clf.predict(x[query]-shift))
                    for key,(scores,cut) in banks.items():
                        threshold=np.quantile(scores[idx],.95) if k else cut
                        record(key+' bank',k,y[query]>0,scores[query]>threshold)
                    if k:
                        prototype=x[idx].mean(0)
                        unit=prototype/np.linalg.norm(prototype)
                        distance=1-x@unit/np.linalg.norm(x,axis=1)
                        record('v3 prototype',k,y[query]>0,distance[query]>np.quantile(distance[idx],.95))
                if (rep+1)%5==0:
                    pd.DataFrame(rows).to_csv(OUT/f'{seed}_{group}.csv',index=False)
                    progress('DINOv2 / DINOv3',rep+1,30,f'Fabric {group} | paired support draws',query=len(query),seed=seed,normals=count)
            all_rows+=rows
    df=pd.DataFrame(all_rows)
    means=df[df.k<=50].groupby(['model','k'])[['accuracy','recall','fpr']].mean()
    full=df[df.k==100].fabric.unique()
    df[df.fabric.isin(full)].groupby(['model','k'])[['accuracy','recall','fpr']].mean().to_csv(OUT/'matched100.csv')
    means.to_csv(OUT/'summary.csv')
    df.groupby(['model','k','fabric'])[['accuracy','recall','fpr']].mean().to_csv(OUT/'fabric.csv')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,col in zip(axes,means.columns):
        for key,g in means.reset_index().groupby('model'):
            if col!='accuracy' or key=='DINOv3 center':
                ax.plot(g.k,g[col],'-o',label=key)
        ax.set(xlabel='Normal reference images',ylabel=col,ylim=(0,1))
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/'adaptation.png')
    write_json(OUT/'summary.json',means.reset_index().to_dict('records'))
    progress('Vision',6,6,'Fabric evaluation complete')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
