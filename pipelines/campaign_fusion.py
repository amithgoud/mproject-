"""Exploratory fusion of previously cross-fitted synthetic branches only."""
import hashlib, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from campaign_tabular_telemetry import Trial, YCOLS, js, ROOT


def load():
    def cache(name):
        with (ROOT/'artifacts/cache'/name).open('rb') as f:
            return pickle.load(f)
    data=ROOT/'data/synthetic'
    df=pd.read_parquet(data/'stage1_process.parquet')
    splits=json.loads((ROOT/'data/processed/stage1_splits.json').read_text())
    dev,test=map(np.asarray,(splits['dev_idx'],splits['final_test_idx']))
    assert not set(df.lot_id.iloc[dev]) & set(df.lot_id.iloc[test])
    p=np.zeros((len(df),4))
    p[dev]=cache('oof_cv.pkl')[('Ensemble',0)][dev]
    p[test]=cache('final_preds.pkl')['Ensemble']
    p=p.clip(1e-6,1-1e-6)
    z=np.log(p/(1-p))
    tel=pd.read_parquet(data/'stage2_telemetry.parquet',columns=['seam_id','record_id'])
    byseam=tel.groupby('seam_id',sort=True)
    assert byseam.size().min()>=86 and byseam.record_id.nunique().max()==1
    vis=pd.read_parquet(data/'stage3_vision_manifest.parquet',columns=['record_id'])
    ids=pd.Index(df.record_id)
    x=np.zeros((len(df),2,5))
    mask=np.zeros((len(df),2))
    for j,(keys,features) in enumerate([(byseam.record_id.first(),cache('fusion_tel.pkl')[0]),
                                        (vis.record_id,cache('fusion_vis.pkl'))]):
        idx=ids.get_indexer(keys)
        assert min(idx)>=0 and len(set(idx))==len(idx) and features.shape==(len(idx),5)
        x[idx,j]=features
        mask[idx,j]=1
    tensors=[torch.as_tensor(a,dtype=torch.float32) for a in (z,x,mask,df[YCOLS].to_numpy())]
    assert all(torch.isfinite(v).all() for v in tensors)
    return (*tensors,dev,test,df.lot_id.to_numpy())


class Fusion(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.enc=nn.ModuleList([nn.Linear(5,32) for _ in range(2)])
        self.out=nn.Linear(32,4,bias=False)
        self.linear=nn.Linear(12,4,bias=False)
        self.gate=nn.Linear(16,2)

    def forward(self,z,x,mask):
        if self.training and self.mode=='DROPOUT':
            mask=mask*(torch.rand_like(mask)>.25)
        masked=x*mask[:,:,None]
        feats=torch.cat([masked.flatten(1),mask],1)
        if self.mode=='STACKING':
            return z+self.linear(feats)
        hidden=torch.stack([torch.tanh(m(masked[:,i])) for i,m in enumerate(self.enc)],1)
        if self.mode=='DROPOUT':
            weights=self.gate(torch.cat([feats,z],1)).sigmoid()*mask
            fused=(hidden*weights[:,:,None]).sum(1)
        else:
            probs=mask/mask.sum(1,keepdim=True).clamp(min=1)
            if self.training:
                select=(torch.rand_like(hidden[:,0])<probs[:,:1]).float()
                fused=(hidden[:,0]*select+hidden[:,1]*(1-select))*mask.amax(1,keepdim=True)
            else:
                fused=(hidden*probs[:,:,None]).sum(1)
        return z+self.out(fused)


def run(data,seed,mode):
    z,x,mask,y,dev,test,lots=data
    t=Trial('FUSION_'+mode,mode,seed,'historical_synthetic_temporal',True,
            dict(epochs=80,patience=15,lr=.003,weight_decay=.01,branches='historical_oof'))
    if t.done():
        return
    t.meta['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    try:
        torch.manual_seed(seed)
        dev=dev[mask[dev].sum(1).numpy()>0]
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(dev,groups=lots[dev]))
        tr,va=dev[a],dev[b]
        js(t.path/'split.json',dict(fit=tr.tolist(),early=va.tolist(),evaluation=test.tolist()))
        model=Fusion(mode)
        opt=torch.optim.AdamW(model.parameters(),lr=.003)
        loss=nn.BCEWithLogitsLoss()
        best,at,start=float('inf'),0,0
        last=t.path/'last.pt'
        def save(name,obj):
            tmp=t.path/(name+'.tmp')
            torch.save(obj,tmp)
            tmp.replace(t.path/name)
        if last.exists():
            state=torch.load(last,weights_only=True)
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['rng'])
            best,at,start,t.history=[state[k] for k in ('best','at','epoch','history')]
        for ep in range(start+1,81):
            if ep>21 and ep-1-at>=15:
                break
            model.train()
            total=0
            for idx in torch.as_tensor(tr)[torch.randperm(len(tr))].split(256):
                opt.zero_grad()
                v=loss(model(z[idx],x[idx],mask[idx]),y[idx])
                v.backward()
                opt.step()
                total+=v.item()*len(idx)
            model.eval()
            with torch.no_grad():
                val=loss(model(z[va],x[va],mask[va]),y[va]).item()
            if val<best:
                best,at=val,ep
                save('best.pt',model.state_dict())
            t.progress(epoch=ep,max_epochs=80,train_loss=total/len(tr),val_loss=val)
            state=dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                       best=best,at=at,epoch=ep,history=t.history)
            save('last.pt',state)
            if ep%10==0:
                save(f'epoch_{ep}.pt',state)
        model.load_state_dict(torch.load(t.path/'best.pt',weights_only=True))
        model.eval()
        with torch.no_grad():
            assert torch.equal(model(z[test],x[test],torch.zeros_like(mask[test])),z[test])
            pred=model(z[test],x[test],mask[test]).sigmoid().numpy()
        truth=y[test].numpy()
        raw=z[test].sigmoid().numpy()
        np.savez_compressed(t.path/'evaluation_predictions.npz',y=truth,p=pred,baseline=raw,eval_ids=test)
        rows=[]
        for m in range(4):
            sel=(mask[test,0]+2*mask[test,1]).numpy()==m
            if sel.any():
                rows.append(dict(mask=m,n=int(sel.sum()),baseline=average_precision_score(truth[sel],raw[sel]),
                                 fusion=average_precision_score(truth[sel],pred[sel])))
        pd.DataFrame(rows).to_csv(t.path/'availability.csv',index=False)
        t.finish(dict(pr_auc=average_precision_score(truth,pred),baseline=average_precision_score(truth,raw),
                      best_epoch=at),comparison_complete=False,
                 limitations=['Existing synthetic branches only. Reused historical evaluation. No new paired real inputs.'])
    except Exception as e:
        t.fail(e)
        raise


if __name__=='__main__':
    torch.set_num_threads(2)
    data=load()
    for seed in (11,22,33):
        for mode in ('STACKING','DROPOUT','EMBRACENET'):
            run(data,seed,mode)
