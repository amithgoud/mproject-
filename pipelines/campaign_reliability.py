"""Synthetic development-only explanations and delayed-label coverage checks."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from campaign_tabular_telemetry import OUT, Trial, YCOLS, checkpoint, js, tab_data
from src.tabular.features import flat_matrix


def ale(t,df,ids,seed):
    """Compare ALE with centered partial dependence for the saved engineered LR."""
    base=OUT/f'TAB_LR_ENG_seed{seed}'
    dev=df.iloc[ids[3]].copy()
    with np.load(base/'predictions.npz') as z:
        np.testing.assert_array_equal(dev.index,z['eval_ids'])
        expected=z['eval_p']
    with (base/'models.pkl').open('rb') as f:
        data=pickle.load(f)
    def predict(d):
        x=data['imputer'].transform(flat_matrix(d,True)[data['columns']])
        return np.column_stack([m.predict_proba(x)[:,1] for m in data['models']])
    np.testing.assert_allclose(predict(dev),expected,atol=1e-6)
    features=['machine_speed_spm','upper_tension_cn','bobbin_tension_cn','needle_hours_used',
              'stitch_density_spi','presser_foot_pressure_n']
    records=[]
    fig=Figure(figsize=(14,15),layout='constrained')
    axes=fig.subplots(len(features),len(YCOLS))
    for j,feature in enumerate(features):
        t.progress(message='Computing local effects and sweeps for '+feature)
        observed=dev.loc[np.isfinite(dev[feature])].copy()
        vals=observed[feature].to_numpy(dtype=float)
        if len(np.unique(vals))<2:
            for ax in axes[j]:
                ax.set_title(feature+' | insufficient variation')
            continue
        edges=np.unique(np.quantile(vals,np.linspace(0,1,11)))
        codes=np.searchsorted(edges[1:-1],vals,side='left')
        counts=np.bincount(codes,minlength=len(edges)-1)
        if not counts.all():raise ValueError('Empty ALE bin for '+feature)
        lo,hi=edges[codes],edges[codes+1]
        diffs=predict(observed.assign(**{feature:hi}))-predict(observed.assign(**{feature:lo}))
        delta=np.vstack([diffs[codes==i].mean(axis=0) for i in range(len(counts))])
        local=np.cumsum(delta,axis=0)-.5*delta
        mid=(edges[1:]+edges[:-1])/2
        sweep=np.vstack([predict(observed.assign(**{feature:v})).mean(axis=0) for v in mid])
        for x in (local,sweep):
            x-=np.average(x,axis=0,weights=counts)
        for k,col in enumerate(YCOLS):
            ax=axes[j,k]
            ax.plot(mid,local[:,k],'.-',label='ALE')
            ax.plot(mid,sweep[:,k],'.--',label='Sweep')
            ax.set_xlabel(feature)
            if not j:ax.set_title(col)
            if not k:ax.set_ylabel('Centered probability')
            for i,count in enumerate(counts):
                records.append(dict(feature=feature,head=col,lower=edges[i],upper=edges[i+1],
                                    count=count,missing=len(dev)-len(vals),ale=local[i,k],sweep=sweep[i,k],delta=delta[i,k]))
        pd.DataFrame(records).to_csv(t.path/'effects.csv',index=False)
    axes[0,0].legend()
    fig.savefig(t.path/'effects.png')
    frame=pd.DataFrame(records)
    diff=abs(frame.ale-frame.sweep)
    return dict(weighted_mean_absolute_difference=float(np.average(diff,weights=frame['count'])),
                max_absolute_difference=float(diff.max()),minimum_support=int(frame['count'].min()))


def adaptive(t,df,ids,seed):
    # Fit anew because existing random lot splits include future lots.
    d=df.iloc[np.concatenate(ids)].sort_values('timestamp')
    lots=d.lot_id.unique()
    stop=len(lots)-{11:2,22:1,33:0}[seed]*(len(lots)//10)
    end=stop-len(lots)//10
    start=end-len(lots)//5
    train,cal,stream=[d[d.lot_id.isin(part)] for part in (lots[:start],lots[start:end],lots[end:stop])]
    assert train.timestamp.max()<cal.timestamp.min() and cal.timestamp.max()<stream.timestamp.min()
    js(t.path/'split.json',dict(train=train.index.tolist(),cal=cal.index.tolist(),stream=stream.index.tolist()))
    records=[]
    trace=[]
    fig=Figure(figsize=(12,9),layout='constrained')
    axes=fig.subplots(4,2)
    for j,col in enumerate(YCOLS):
        t.progress(message='Chronological LR and delayed coverage for '+col)
        model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                            LogisticRegression(C=.3,max_iter=2000,random_state=seed+j))
        model.fit(flat_matrix(train,True),train[col])
        checkpoint(t.path/f'{col}.pkl',model)
        cp=model.predict_proba(flat_matrix(cal,True))[:,1]
        ep=model.predict_proba(flat_matrix(stream,True))[:,1]
        # Binary LAC nonconformity 1 - probability of the actual class.
        scores=np.sort(np.where(cal[col].to_numpy(),1-cp,cp))
        labels=stream[col].to_numpy().astype(bool)
        for method in ('fixed','adaptive'):
            alpha=.10
            pending=[]
            rows=[]
            for i,p in enumerate(ep):
                if method=='adaptive' and i>=20:
                    alpha+=.005*(.10-pending[i-20])
                rank=int(np.ceil((len(scores)+1)*(1-alpha)))
                q=1. if rank>len(scores) else -1. if rank<=0 else scores[rank-1]
                zero,one=bool(p<=q),bool(1-p<=q)
                covered=one if labels[i] else zero
                pending.append(int(not covered))
                rows.append(dict(head=col,method=method,id=stream.index[i],style=stream.style_id.iloc[i],
                                 timestamp=stream.timestamp.iloc[i],p=p,alpha=alpha,threshold=q,
                                 label=int(labels[i]),coverage=covered,size=int(zero)+int(one),
                                 review=zero==one,positive_in_set=one))
            trace.extend(rows)
            frame=pd.DataFrame(rows)
            for key,g in [('all',frame),*frame.groupby('style')]:
                records.append(dict(head=col,method=method,style=key,n=len(g),
                    coverage=g.coverage.mean(),review_rate=g.review.mean(),mean_size=g['size'].mean(),
                    positive_coverage=g[g.label==1].coverage.mean(),
                    normal_positive_inclusion=g[g.label==0].positive_in_set.mean()))
            for ax,key in zip(axes[j],['coverage','review']):
                ax.plot(frame[key].rolling(100).mean(),label=method)
                ax.set(title=f'{col} | rolling {key}',xlabel='Stream row',ylim=(0,1.01))
        axes[j,0].axhline(.9,color='grey',ls=':')
        pd.DataFrame(trace).to_csv(t.path/'stream.csv',index=False)
        pd.DataFrame(records).to_csv(t.path/'coverage.csv',index=False)
    axes[0,0].legend()
    fig.savefig(t.path/'coverage.png')
    return {method+'_'+k:float(np.mean([r[k] for r in records if r['method']==method and r['style']=='all']))
            for method in ['fixed','adaptive'] for k in ['coverage','review_rate','mean_size']}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,choices=[11,22,33],default=[11,22,33])
    args=parser.parse_args()
    for seed in args.seeds:
        df,ids=tab_data(seed)
        for name,fn,config,note in [
            ('CAL_ADAPTIVE_CONFORMAL',adaptive,dict(delay_rows=20,target=.9,gamma=.005,model='LR_eng'),
             'Seeds index three successive rolling-origin windows. Simulated delay. No per-style guarantee.'),
            ('XAI_ALE',ale,dict(bins=10,model='LR_eng'),
             'Associational explanation only. Probability differences between curves do not establish correctness.')]:
            split=f'tab_dev_lots_{seed}' if fn==ale else f'chronological_dev_window_{seed}'
            t=Trial(name,name,seed,split,True,config)
            if t.done():continue
            t.meta['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            try:
                t.finish(fn(t,df,ids,seed),comparison_complete=False,
                         limitations=['Synthetic development data only.',note])
            except Exception as e:
                t.fail(e)


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
