"""Separate hole and stain screening heads for paired front/back images."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
if __package__:
    from .p0_common import ROOT, progress
else:
    from p0_common import ROOT, progress

HOME = ROOT/'artifacts/garments'
REPORT = ROOT/'docs/garments'
METHODS = ('front', 'paired', 'texture', 'ensemble')


def design(x, method):
    if method == 'front':
        return x[:,0,:768]
    if method == 'paired':
        return x[:,:,:768].mean(1)
    if method == 'texture':
        return x[:,:,768:].max(1)
    raise ValueError(method)


def scores(x, params):
    out = {}
    for name in METHODS[:-1]:
        w,b = params[name][:-1], params[name][-1]
        out[name] = 1/(1+np.exp(-np.clip(design(x,name)@w+b,-60,60)))
    out['ensemble'] = (out['paired']+out['texture'])/2
    return out


def threshold(y, p):
    fpr, tpr, cut = roc_curve(y,p,drop_intermediate=False)
    return float(cut[1+np.argmax((tpr-fpr)[1:])])


def load():
    import pyarrow.parquet as pq
    parts = []
    for i in range(6):
        meta = pq.read_table(ROOT/f'artifacts/shf{i}.parquet',columns=['garment_id','holes','stains']).to_pandas()
        start = 0
        for path in sorted(HOME.glob(f'shard{i}_*.npz')):
            with np.load(path) as z:
                x = z['x']
                batch = meta.iloc[start:start+len(x)]
                for k in meta:
                    np.testing.assert_array_equal(batch[k].astype(str).values,z[k])
                parts.append((x,batch.assign(shard=i)))
                start += len(x)
        assert start == len(meta)
    data = pd.concat([d for _,d in parts],ignore_index=True)
    assert data.garment_id.is_unique
    x = np.concatenate([v for v,_ in parts])
    assert np.isfinite(x).all()
    seen, keep = set(), []
    for pair in x:
        keys = {view.tobytes() for view in pair}
        keep.append(len(keys)==2 and seen.isdisjoint(keys))
        seen.update(keys)
    return x[keep], data[keep].reset_index(drop=True)


def fit():
    import matplotlib.pyplot as plt
    REPORT.mkdir(exist_ok=True)
    x, data = load()
    train, val, hold = [(data.shard.to_numpy()==i) if i>=4 else (data.shard.to_numpy()<4)
                        for i in (0,4,5)]
    rows, split, review = [], [], []
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,target in zip(axes,['holes','stains']):
        labels = data[target].str.lower()
        assert labels.isin(['none','minor','major']).all()
        y = (labels!='none').to_numpy()
        for label,mask in zip(['train','validation','holdout'],[train,val,hold]):
            split.append(dict(target=target,split=label,total=int(mask.sum()),positive=int(y[mask].sum())))
        params = {}
        for j,name in enumerate(METHODS[:-1],1):
            a = design(x[train],name)
            scaler = StandardScaler().fit(a)
            head = LogisticRegression(C=.001,class_weight='balanced',max_iter=1000)
            head.fit(scaler.transform(a),y[train])
            assert head.n_iter_[0]<1000
            w = head.coef_[0]/scaler.scale_
            params[name] = np.r_[w,head.intercept_[0]-scaler.mean_@w]
            np.savez(HOME/f'{target}_{name}.npz',weights=params[name])
            progress('Balanced logistic regression',j,3,f'{target} | {name} checkpoint',
                     garments=len(a),iterations=int(head.n_iter_[0]),positive=int(y[train].sum()))
        pred = scores(x,params)
        cuts = {m:threshold(y[val],p[val]) for m,p in pred.items()}
        best = max(METHODS,key=lambda m:average_precision_score(y[val],pred[m][val]))
        references = np.sort(pred[best][val])
        np.savez(HOME/f'{target}.npz',**params,method=best,cut=cuts[best],references=references)
        truth = y[hold]
        for percentile in (80,90,95):
            flagged = pred[best][hold] >= np.percentile(references,percentile)
            tn,fp,fn,tp = confusion_matrix(truth,flagged).ravel()
            review.append(dict(target=target,method=best,percentile=percentile,
                               reviewed=tp+fp,tp=tp,fp=fp,fn=fn,tn=tn,
                               recall=tp/(tp+fn),precision=tp/max(tp+fp,1)))
        for m,p in pred.items():
            tn,fp,fn,tp = confusion_matrix(truth,p[hold]>=cuts[m]).ravel()
            rows.append(dict(target=target,method=m,selected=m==best,threshold=cuts[m],
                             val_ap=average_precision_score(y[val],p[val]),
                             ap=average_precision_score(truth,p[hold]),auc=roc_auc_score(truth,p[hold]),
                             accuracy=(tp+tn)/len(truth),recall=tp/(tp+fn),fpr=fp/(fp+tn),
                             precision=tp/max(tp+fp,1),tp=tp,fp=fp,fn=fn,tn=tn))
            precision,recall,_ = precision_recall_curve(truth,p[hold])
            ax.plot(recall,precision,label=m,alpha=.85)
        ax.axhline(truth.mean(),color='gray',ls='--',label='prevalence')
        ax.set(title=target.title(),xlabel='Recall',ylabel='Precision',ylim=(0,1.02))
        ax.legend()
        progress('Validation selection',1,1,f'{target} | {best}',**{k:float(v) for k,v in cuts.items()})
    fig.savefig(REPORT/'precision_recall.png',dpi=160)
    pd.DataFrame(split).to_csv(REPORT/'splits.csv',index=False)
    pd.DataFrame(rows).to_csv(REPORT/'results.csv',index=False)
    pd.DataFrame(review).to_csv(REPORT/'review.csv',index=False)
    print(pd.DataFrame(rows).round(4).to_string())
