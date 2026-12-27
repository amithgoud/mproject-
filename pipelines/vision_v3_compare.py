"""Compare fixed ensembles on identical fabric queries with held-out validation weights."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
import joblib
import matplotlib.pyplot as plt
from p0_common import BASE, ROOT, progress, write_json
from vision_v2 import features, RUNS, SEEDS

OLD=ROOT/'artifacts/vision_v2'
REF=ROOT/'artifacts/p0/vision'
LABELS=np.arange(8)
SOURCES=('dino2','dino3')
MEMBERS=('dino2_tta','dino3_tta','linear','centroid')


def centered(x,groups,y):
    result=np.empty_like(x)
    for g in np.unique(groups):
        mask=groups==g
        normals=mask & (y==0)
        if not normals.any():
            raise ValueError('No normal training samples')
        result[mask]=x[mask]-x[normals].mean(0)
    return result


def weights(probs,y):
    # Fixed regularization towards uniform weights, fitted on validation only.
    p=probs[:,np.arange(len(y)),y]
    u=np.ones(len(p))/len(p)
    def objective(w):
        return -np.mean(np.log((w@p).clip(1e-9)))+.05*np.square(w-u).sum()
    fit=minimize(objective,u,bounds=[(0.,1.)]*len(u),method='SLSQP',
                 constraints={'type':'eq','fun':lambda w:w.sum()-1})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def normal_screen(probabilities, support, query, alpha=.10):
    """Gate direct defect calls using only held-out verified normal scores."""
    if len(np.intersect1d(support,query)) or not 0<alpha<1:
        raise ValueError("Invalid calibration split or target")
    k=int(np.ceil((len(support)+1)*(1-alpha)))
    threshold=np.sort(1-probabilities[support,0])[k-1] if k<=len(support) else 1.
    scores=probabilities[query].copy()
    clear=(1-scores[:,0])<=threshold
    # Produce decision vectors only. These must never be used as probabilities.
    scores[clear]=0
    scores[clear,0]=1
    return scores


def hierarchical(normal_source, type_source):
    """Use one model for normal vs defect, another for type conditional on defect."""
    normal=normal_source[:,:1]
    defect=type_source[:,1:]
    conditional=defect/np.maximum(defect.sum(1,keepdims=True),1e-12)
    return np.hstack([normal,(1-normal)*conditional])


def metrics(cm):
    pos=cm[1:].sum()
    neg=cm[0].sum()
    misses=cm[1:,0].sum()
    false=cm[0,1:].sum()
    denom=cm.sum(0)+cm.sum(1)
    return dict(accuracy=cm.trace()/cm.sum(),macro_f1=np.mean(2*cm.diagonal()/denom.clip(1)),
                recall=1-misses/pos,fpr=false/neg,misses=misses,false_alarms=false,normal=neg,positive=pos)


def validate_pool(pool,ids,y):
    q=pool['query']
    support=pool['support']
    assert np.array_equal(pool['ids'],ids)
    assert len(q)==len(np.unique(q)) and not np.intersect1d(q,support).size
    assert len(support)==30 and (y[support]==0).all()
    assert all(len(np.unique(a[:25]))==25 for a in support)
    return q


def fold_arrays(seed,part):
    sources=[]
    for k in SOURCES:
        directory=BASE/f'{k}_{seed}'
        assert (directory/'finished.json').exists()
        with np.load(directory/f'{part}.npz') as a:
            sources.append(dict(a))
    a,b=sources
    for key in ('ids','y'):
        assert np.array_equal(a[key],b[key])
    assert len(set(a['ids']))==len(a['ids'])
    return a['ids'],a['y'],np.hstack([s['emb'] for s in sources]),{
        k+suffix:s[feature] for k,s in zip(SOURCES,sources)
        for suffix,feature in [('', 'p'),('_tta','tta')]}


def fit_aux(seed):
    ids,y,x,_=fold_arrays(seed,'train')
    x=centered(x,np.array([s[0] for s in ids]),y)
    scale=x.std(0).clip(1e-5)
    x=x/scale
    model=LogisticRegression(C=.01,max_iter=500,solver='lbfgs').fit(x,y)
    prototypes=np.stack([x[y==c].mean(0) for c in LABELS])
    joblib.dump((model,scale,prototypes),BASE/f'aux_{seed}.pkl')
    def auxiliary(x,support,q):
        t=(x[q]-x[support].mean(0))/scale
        distances=((t@prototypes.T)*2-(prototypes**2).sum(1))/t.shape[1]
        return dict(linear=model.predict_proba(t),centroid=softmax(distances*4,axis=1))
    ids,y,x,direct=fold_arrays(seed,'validation')
    rng=np.random.default_rng(seed)
    support=rng.choice(np.flatnonzero(y==0),25,replace=False)
    q=np.setdiff1d(np.arange(len(y)),support)
    probs={k:v[q] for k,v in direct.items()}
    probs.update(auxiliary(x,support,q))
    w=weights(np.stack([probs[m] for m in MEMBERS]),y[q])
    write_json(BASE/f'weights{seed}.json',dict(zip(MEMBERS,w.tolist())))
    return auxiliary,w


def reference(seed,ids):
    folders=[RUNS/f'VIS_FROZEN_DINOV2_seed{seed}',RUNS/f'VIS_DINOV3_CLASSIFIER_seed{seed}']
    for f in folders:
        assert np.array_equal(json.loads((f/'split.json').read_text())['evaluation'],ids)
    vectors=np.hstack([features(f,'evaluation',len(ids),v) for v,f in enumerate(folders,2)])
    path=OLD/f'{seed}_concat'
    scale=np.load(path/'scale.npy')
    net=nn.Sequential(nn.Linear(len(scale),128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,8))
    net.load_state_dict(torch.load(path/'last.pt',weights_only=True,map_location='cpu')['model'])
    net.eval()
    def run(support,q):
        x=(vectors[q]-vectors[support].mean(0))/scale
        return net(torch.from_numpy(x)).softmax(1).numpy()
    return run


def plots(df):
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for k in SOURCES:
        for seed in SEEDS:
            frame=pd.read_csv(BASE/f'{k}_{seed}/epochs.csv')
            for a,col in zip(ax,['loss','val_accuracy']):
                a.plot(frame.epoch,frame[col],label=f'{k} / {seed}',marker='.')
                a.set(xlabel='Epoch',ylabel=col.replace('_',' '))
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(BASE/'epochs.png',dpi=170)
    fig,ax=plt.subplots(figsize=(10,6))
    df[['accuracy','recall','fpr']].plot.barh(ax=ax,color=['#163d65','#14867c','#d58142'])
    ax.set(xlim=(0,1),xlabel='Mean across six fabrics and 30 reference draws')
    fig.tight_layout()
    fig.savefig(BASE/'results.png',dpi=170)


@torch.no_grad()
def main():
    rows=[]
    matrices={}
    all_ids=[]
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        for seed in SEEDS:
            progress('Logistic head + nearest centroids',0,1,f'Fold {seed} | fitting on training features')
            aux,w=fit_aux(seed)
            ids,y,x,direct=fold_arrays(seed,'evaluation')
            old=reference(seed,ids)
            mean_all=(direct['dino2_tta']+direct['dino3_tta'])/2
            for g in sorted(set(n[0] for n in ids)):
                pool=np.load(REF/f'{seed}_{g}.npz')
                q=validate_pool(pool,ids,y)
                assert all(n[0]==g for n in ids[q])
                all_ids.extend(ids[q])
                saved={}
                for rep,draw in enumerate(pool['support']):
                    support=draw[:25]
                    probs={k:v[q] for k,v in direct.items()}
                    probs.update(aux(x,support,q))
                    probs['baseline']=old(support,q)
                    probs['mean_tta']=(probs['dino2_tta']+probs['dino3_tta'])/2
                    probs['validation_blend']=np.einsum('i,ijk->jk',w,np.stack([probs[k] for k in MEMBERS]))
                    probs['hybrid']=(probs['linear']+probs['baseline']+probs['mean_tta'])/3
                    probs['new_mean']=(probs['linear']+probs['mean_tta'])/2
                    probs['two_stage']=hierarchical(probs['linear'],probs['mean_tta'])
                    probs['mixed_gate']=hierarchical((probs['baseline']+probs['linear'])/2,probs['new_mean'])
                    probs['mean_screen']=normal_screen(mean_all,support,q)
                    probs['dino2_screen']=normal_screen(direct['dino2_tta'],support,q)
                    for k,p in probs.items():
                        assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
                        cm=confusion_matrix(y[q],p.argmax(1),labels=LABELS)
                        matrices[k]=matrices.get(k,0)+cm
                        rows.append(dict(seed=seed,fabric=g,draw=rep,method=k,**metrics(cm)))
                        if not rep:
                            if k.endswith('_screen'):
                                saved[k+'_decisions']=p.argmax(1)
                            else:
                                saved[k]=p
                    if rep%10==9:
                        progress('Ensemble scoring',rep+1,30,f'Fold {seed} | fabric {g}',queries=len(q),models=len(probs))
                np.savez_compressed(BASE/f'first_{seed}_{g}.npz',ids=ids[q],y=y[q],**saved)
                pd.DataFrame(rows).to_csv(BASE/'draws.csv',index=False)
    assert len(all_ids)==len(set(all_ids))==4089
    data=pd.DataFrame(rows)
    baseline=pd.read_csv(ROOT/'docs/vision_v2/repeat_folds.csv')
    common=['seed','fabric','draw']
    matched=baseline.query("method=='concat'").merge(data.query("method=='baseline'"),on=common,validate='1:1')
    assert len(matched)==180
    for m in ['accuracy','macro_f1','recall','fpr','misses','false_alarms']:
        assert np.allclose(matched[m+'_x'],matched[m+'_y'],atol=1e-8),m
    cols=['accuracy','macro_f1','recall','fpr']
    summary=data.groupby('method')[cols].mean().sort_values('accuracy',ascending=False)
    summary.to_csv(BASE/'summary.csv')
    data.groupby(['method','fabric'])[cols].mean().to_csv(BASE/'by_fabric.csv')
    counts=data.groupby('method')[['misses','false_alarms','positive','normal']].sum()/30
    counts.to_csv(BASE/'counts.csv')
    classes=json.loads((OLD/'labels11.json').read_text())
    per_class=[]
    for name,cm in matrices.items():
        for i,c in enumerate(classes):
            per_class.append(dict(method=name,label=c,count=cm[i].sum()/30,
                correct=cm[i,i]/30,recall=cm[i,i]/cm[i].sum(),normal_calls=cm[i,0]/30))
    pd.DataFrame(per_class).to_csv(BASE/'classes.csv',index=False)
    plots(summary)
    progress('Comparison complete',3,3,'Verified all 180 baseline rows',best=summary.index[0],
             accuracy=summary.accuracy.max(),baseline=summary.at['baseline','accuracy'])
