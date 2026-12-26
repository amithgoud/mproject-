"""Lot-separated cost, calibration and referral experiments."""
import sys,json
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
from p0_common import ROOT, BASE, progress, write_json
sys.path.insert(0,str(ROOT))
from src.tabular.features import flat_matrix

OUT=BASE/'reliability'
HEADS=['y_skipped_stitch','y_open_seam','y_fabric_damage','y_uneven_stitching']
COST=np.array([10,15,25,5])
EPOCHS=30


def upper(a,alpha):
    k=int(np.ceil((len(a)+1)*(1-alpha)))
    return np.sort(a)[k-1] if k<=len(a) else 1.


def bounds(p,y,alpha):
    return np.array([[1-upper(1-s[t==1],.10),upper(s[t==0],alpha)]
                     for s,t in zip(p.T,y.T)]).T


def policies(c,y,p,g,h):
    # 0 pass, 1 alarm, 2 manual review
    yield 'point', (p>=.5).astype(int)
    yield 'cost',np.stack([p*COST,2*(1-p),np.ones_like(p)]).argmin(0)
    lo,hi=bounds(c,y,.10)
    yes,no=p>=lo,p<=hi
    yield 'conditional',np.where(yes==no,2,yes.astype(int))
    lo,hi=bounds(c,y,.05)
    def screen(l,u):
        return np.where(p>u,1,np.where(p<l,0,2))
    yield 'selective',screen(lo,hi)
    l,u=[np.tile(v,(len(p),1)) for v in (lo,hi)]
    for group in np.unique(h):
        mask=g==group
        a,b=bounds(c[mask],y[mask],.05)
        enough=y[mask].sum(0)>=20
        l[h==group]=np.where(enough,a,lo)
        u[h==group]=np.where(enough,b,hi)
    yield 'weave',screen(l,u)
    # Rank non-alarmed cases by estimated miss cost, with one shared budget.
    cut=np.quantile(np.where(c<=hi,c*COST,-1),.75)
    yield 'budget',np.where(p>hi,1,np.where(p*COST>cut,2,0))


def neural(x,y,valid,target,query,kind,path,seed):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,4))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    x,y,valid,target,query=[torch.tensor(a,dtype=torch.float32) for a in (x,y,valid,target,query)]
    weights=torch.tensor(COST/2,dtype=torch.float32)
    if kind=='balanced':
        weights=(1-.9999**(len(y)-y.sum(0)))/(1-.9999**y.sum(0))
    if kind=='bce':
        weights=torch.ones(4)
    history=[]
    for e in range(1,EPOCHS+1):
        total=0
        for i in torch.randperm(len(x)).split(256):
            z=net(x[i])
            if kind=='asymmetric':
                p=z.sigmoid()
                n=(p-.05).relu()
                loss=-(y[i]*(1-p)*nn.functional.logsigmoid(z)+(1-y[i])*n**4*torch.log1p(-n)).mean()
            else:
                loss=nn.functional.binary_cross_entropy_with_logits(z,y[i],pos_weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total+=loss.item()*len(i)
        with torch.no_grad():
            val=nn.functional.binary_cross_entropy_with_logits(net(valid),target).item()
        history.append(dict(epoch=e,objective=total/len(x),validation_bce=val))
        state=dict(epoch=e,net=net.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),history=history)
        torch.save(state,path/'temp.pt')
        (path/'temp.pt').replace(path/'last.pt')
        if e%10==0:
            torch.save(state,path/f'epoch{e}.pt')
        pd.DataFrame(history).to_csv(path/'epochs.csv',index=False)
        progress('MLP 64 / 32 / 4  '+kind,e,EPOCHS,f'Epoch {e} of {EPOCHS} | window {seed} | AdamW | CPU',
                 loss=round(total/len(x),6),validation_BCE=round(val,6),lr=.002,batch=256,rows=len(x),checkpoint='last.pt')
    return net(query).detach().numpy()


def main():
    OUT.mkdir(exist_ok=True)
    df=pd.read_parquet(ROOT/'data/synthetic/stage1_process.parquet')
    rows=[]
    torch.set_num_threads(3)
    for seed in (11,22,33):
        split=json.loads((ROOT/f'artifacts/hypothesis_campaign/runs/CAL_ADAPTIVE_CONFORMAL_seed{seed}/split.json').read_text())
        train=df.iloc[split['train']].sort_values('timestamp')
        lots=train.lot_id.unique()
        tail=train.lot_id.isin(lots[int(.8*len(lots)):])
        parts=[train[~tail],train[tail],df.iloc[split['cal']],df.iloc[split['stream']]]
        assert sum(a.lot_id.nunique() for a in parts)==pd.concat(parts).lot_id.nunique()
        prep=make_pipeline(SimpleImputer(strategy='median'),StandardScaler())
        features=[flat_matrix(a,True) for a in parts]
        prep.fit(features[0])
        x,v,c,t=[prep.transform(a).astype('float32') for a in features]
        y,w,b,d=[a[HEADS].to_numpy(dtype=int) for a in parts]
        query=np.vstack([v,c,t])
        joblib.dump(prep,OUT/f'prep{seed}.pkl')
        write_json(OUT/f'splits{seed}.json',[a.index.tolist() for a in parts])
        for name in ['LR','LR_cost','LGBM','LGBM_cost','bce','weighted','balanced','asymmetric']:
            path=OUT/f'{seed}_{name}'
            path.mkdir(exist_ok=True)
            if name.startswith(('LR','LGBM')):
                scores=[]
                for j,head in enumerate(HEADS):
                    weight=COST[j]/2 if name.endswith('cost') else 1
                    model=(LogisticRegression(C=.3,max_iter=2000) if name.startswith('LR') else
                           LGBMClassifier(n_estimators=150,num_leaves=15,learning_rate=.04,n_jobs=3,random_state=seed,verbosity=-1))
                    model.fit(x,y[:,j],sample_weight=np.where(y[:,j],weight,1.))
                    joblib.dump(model,path/f'{head}.pkl')
                    scores.append(model.predict_proba(query)[:,1])
                    progress(name,j+1,4,f'Window {seed} | {head}',weight=weight,rows=len(x),iterations=int(np.asarray(model.n_iter_).item()))
                raw=np.clip(np.column_stack(scores),1e-7,1-1e-7)
                z=np.log(raw/(1-raw))
            else:
                z=neural(x,y,v,w,query,name,path,seed)
            calibrators=[LogisticRegression(C=1).fit(z[:len(v),[j]],w[:,j]) for j in range(4)]
            joblib.dump(calibrators,path/'platt.pkl')
            prob=np.column_stack([m.predict_proba(z[len(v):,[j]])[:,1] for j,m in enumerate(calibrators)])
            cal,p=prob[:len(c)],prob[len(c):]
            raw=1/(1+np.exp(-z[-len(t):]))
            saved=dict(p=p,y=d,raw=raw,cal=cal,cal_y=b,ids=parts[-1].index.to_numpy())
            for policy,a in policies(cal,b,p,parts[2].fabric_weave.to_numpy(),parts[3].fabric_weave.to_numpy()):
                saved[policy]=a
                for j,head in enumerate(HEADS):
                    fn=int(((a[:,j]==0)&(d[:,j]==1)).sum())
                    fp=int(((a[:,j]==1)&(d[:,j]==0)).sum())
                    review=int((a[:,j]==2).sum())
                    rows.append(dict(seed=seed,model=name,policy=policy,head=head,n=len(a),pos=d[:,j].sum(),
                        misses=fn,fp=fp,review=review,review_rows=(a==2).any(1).sum() if j==0 else 0,
                        tp=((a[:,j]==1)&(d[:,j]==1)).sum(),cost=fn*COST[j]+2*fp+review,
                        AP=average_precision_score(d[:,j],p[:,j]),Brier=((p[:,j]-d[:,j])**2).mean(),
                        raw_Brier=((raw[:,j]-d[:,j])**2).mean()))
            np.savez_compressed(path/'decisions.npz',**saved)
            pd.DataFrame(rows).to_csv(OUT/'details.csv',index=False)
    r=pd.DataFrame(rows)
    g=r.groupby(['model','policy'])
    s=g[['n','pos','misses','fp','review','review_rows','tp','cost']].sum().join(g[['AP','Brier','raw_Brier']].mean())
    s['damage_misses']=r[r['head']==HEADS[2]].groupby(['model','policy']).misses.sum()
    s['review_pct']=100*s.review/s.n
    s['caught_or_reviewed_pct']=100*(1-s.misses/s.pos)
    s.to_csv(OUT/'summary.csv')
    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for k,a in s.reset_index().groupby('policy'):
        ax[0].scatter(a.review_pct,a.caught_or_reviewed_pct,label=k)
    ax[0].axhline(90,ls=':')
    ax[0].axvline(25,ls=':')
    ax[0].set(xlabel='Decisions referred (%)',ylabel='Positives alerted or referred (%)')
    ax[0].legend()
    for k in ['bce','weighted','balanced','asymmetric']:
        curves=[pd.read_csv(OUT/f'{seed}_{k}/epochs.csv') for seed in (11,22,33)]
        ax[1].plot(curves[0].epoch,np.mean([a.validation_bce for a in curves],axis=0),label=k)
    ax[1].set(xlabel='Epoch',ylabel='Mean validation BCE')
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT/'evaluation.png')
    progress('Reliability',24,24,'All checkpoints and reports saved')


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
