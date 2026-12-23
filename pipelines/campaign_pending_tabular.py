"""Serial campaign comparisons. --preflight only checks data, dependencies and model construction."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from campaign_tabular_telemetry import Trial, OUT, YCOLS, tab_data, tel_data, checkpoint, metrics, js
LIB=OUT.parent/'pending_libs'
WEIGHTS=OUT.parent/'pending_weights'
sys.path.insert(0,str(LIB))
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from src.tabular.features import flat_matrix
from threadpoolctl import threadpool_limits

ICL=WEIGHTS/'tabicl-regressor-v2-20260212.ckpt'
PFN=WEIGHTS/'tabpfn-v3.5-20260909.safetensors'
MOMENT=WEIGHTS/'MOMENT-1-small'
REG=['y_seam_strength_n','y_aql_defect_rate']
JOBS=['DRIFT_ADWIN','REG_TABICLV2','TAB_REFERENCE_FTTRANSFORMER','TAB_REFERENCE_TABM',
      'DG_SWAD','TEL_TS2VEC','TEL_MOMENT','TAB_TABPFN35']
SOURCE=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def model_for(job,n,seed,device):
    if job=='DRIFT_ADWIN':
        from river.drift import ADWIN
        return ADWIN(delta=.002)
    if job=='REG_TABICLV2':
        from tabicl import TabICLRegressor
        if not ICL.is_file():raise FileNotFoundError(f'Place jingang/TabICL regression weights at {ICL}')
        return TabICLRegressor(model_path=str(ICL),device=device,random_state=seed)
    if job=='TAB_TABPFN35':
        if not PFN.is_file():raise FileNotFoundError(f'Obtain licensed Prior-Labs/tabpfn_3_5 checkpoint at {PFN}')
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(model_path=str(PFN),device=device,random_state=seed)
    if job=='TAB_REFERENCE_FTTRANSFORMER':
        from rtdl_revisiting_models import FTTransformer
        return FTTransformer(n_cont_features=n,cat_cardinalities=[],d_out=4,**FTTransformer.get_default_kwargs(2))
    if job=='TAB_REFERENCE_TABM':
        from tabm import TabM
        return TabM.make(n_num_features=n,d_out=4,k=32)
    if job=='DG_SWAD':
        return nn.Sequential(nn.Linear(n,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,4))
    if job=='TEL_MOMENT':
        from momentfm import MOMENTPipeline
        if not (MOMENT/'model.safetensors').is_file():raise FileNotFoundError(f'Place AutonLab/MOMENT-1-small at {MOMENT}')
        model=MOMENTPipeline.from_pretrained(str(MOMENT),local_files_only=True,model_kwargs={'task_name':'embedding'})
        model.init()
        return model.eval()
    return Encoder()


class Encoder(nn.Module):
    """Small TS2Vec variant with temporal masking and residual dilated convolutions."""
    def __init__(self):
        super().__init__()
        self.proj=nn.Conv1d(1,64,1)
        self.blocks=nn.ModuleList(nn.Sequential(nn.GELU(),nn.Conv1d(64,64,3,padding=d,dilation=d),
                    nn.GELU(),nn.Conv1d(64,64,3,padding=d,dilation=d)) for d in [1,2,4,8,16,32])

    def forward(self,x):
        h=self.proj(x.transpose(1,2))
        if self.training:h=h*(torch.rand_like(h[:,:1])>.5)
        for block in self.blocks:h=h+block(h)
        return h.transpose(1,2)


def contrast(x,y):
    z=torch.cat([x,y],dim=1)
    k=z.shape[1]
    i=torch.arange(k,device=z.device)
    logits=z@z.transpose(1,2)
    logits=logits.masked_fill(torch.eye(k,dtype=torch.bool,device=z.device),-torch.inf)
    return F.cross_entropy(logits.flatten(0,1),((i+k//2)%k).repeat(len(x)))


def ts_loss(model,x):
    # Two views share an aligned overlap, with different left and right context.
    a=int(torch.randint(0,32,()).item())
    b=int(torch.randint(54,87,()).item())
    u,v=model(x[:,:b])[:,a:],model(x[:,a:])[:,:b-a]
    terms=[]
    while True:
        terms.append(contrast(u.transpose(0,1),v.transpose(0,1)))
        if u.size(1)==1:break
        terms.append(contrast(u,v))
        u,v=[F.max_pool1d(z.transpose(1,2),2).transpose(1,2) for z in [u,v]]
    return torch.stack(terms).mean()


def prepare(t,seed):
    job=t.meta['hypothesis_id']
    if job.startswith('TEL'):
        x,y,norm,pairs=tel_data()
        ids=[np.r_[i,3436+j] for i,j in pairs]
        checkpoint(t.path/'normalizer.pkl',norm)
    else:
        df,ids=tab_data(seed)
        dev=df.iloc[np.concatenate(ids)].sort_values('timestamp')
        if job=='DG_SWAD':
            weave=sorted(dev.fabric_weave.unique())[[11,22,33].index(seed)]
            hold=dev[dev.fabric_weave==weave]
            rest=dev[~dev.lot_id.isin(hold.lot_id)]
            lots=rest.lot_id.unique()
            if len(lots)<10:raise ValueError('Insufficient independent lots after weave exclusion')
            ids=[rest.index[rest.lot_id.isin(part)].to_numpy() for part in
                 np.split(lots,[int(.7*len(lots)),int(.85*len(lots))])]+[hold.index.to_numpy()]
            t.meta['held_weave']=str(weave)
        if job=='DRIFT_ADWIN':
            lots=dev.lot_id.unique()
            ids=[dev.index[dev.lot_id.isin(part)].to_numpy() for part in
                 np.split(lots,[int(len(lots)*f) for f in [.4,.5,.6]])]
        frames=[df.iloc[i] for i in ids]
        prep=make_pipeline(SimpleImputer(strategy='median'),StandardScaler()).fit(flat_matrix(frames[0],True))
        checkpoint(t.path/'preprocessor.pkl',prep)
        x=[prep.transform(flat_matrix(d,True)).astype('float32') for d in frames]
        y=[d[REG if job.startswith('REG') else YCOLS].to_numpy(dtype='float32') for d in frames]
    js(t.path/'split.json',{k:i.tolist() for k,i in zip(['fit','validation','calibration','evaluation'],ids)})
    t.meta['data_sha256']=hashlib.sha256(b''.join(a.tobytes() for a in x+y+ids)).hexdigest()
    return x,y,ids


def drift(t,seed,x,y,ids):
    from matplotlib.figure import Figure
    fig=Figure(figsize=(10,8),layout='constrained')
    traces=[]
    for k,ax in enumerate(fig.subplots(4,1)):
        t.progress(message=YCOLS[k])
        # One ordered development stream, sensitivity settings rather than independent repeats.
        rate={11:.001,22:.002,33:.01}[seed]
        from river.drift import ADWIN
        detector=ADWIN(delta=rate)
        model=LogisticRegression(C=.3,max_iter=2000,random_state=seed).fit(x[0],y[0][:,k])
        err=(model.predict_proba(x[3])[:,1]-y[3][:,k])**2
        static=((model.predict_proba(x[2])[:,1]-y[2][:,k])**2).mean()
        for i,loss in enumerate(err[:-20]):
            detector.update(float(loss))
            traces.append(dict(head=YCOLS[k],row=ids[3][i],feedback_row=ids[3][i+20],
                    delta=rate,brier=loss,baseline=static,mean=detector.estimation,width=detector.width,
                    alarm=detector.drift_detected))
            if detector.drift_detected:ax.axvline(i,color='firebrick')
        checkpoint(t.path/f'head_{k}.pkl',model)
        ax.plot([r['mean'] for r in traces if r['head']==YCOLS[k]])
        ax.axhline(static,color='gray',ls='--')
        ax.set(title=YCOLS[k],ylabel='Brier',xlabel='Feedback step')
        pd.DataFrame(traces).to_csv(t.path/'drift.csv',index=False)
    fig.savefig(t.path/'drift.png')
    return dict(alarms=sum(int(r['alarm']) for r in traces),delta=rate,feedback_delay=20),[
        'Synthetic chronological stream. No labeled change points. Sensitivity settings share one stream.']


def fit_net(t,model,job,x,y,device):
    ts=job=='TEL_TS2VEC'
    dg=job=='DG_SWAD'
    model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001 if ts else .0003,weight_decay=.001)
    xt,yt=torch.tensor(x[0],device=device),torch.tensor(y[0],device=device)
    def logits(batch):
        if dg:return model(batch)
        return model(batch,None)
    @torch.no_grad()
    def score(arr):
        model.eval()
        chunks=[]
        for batch in torch.tensor(arr,device=device).split(128):
            if ts:out=model(batch).amax(1)
            else:
                out=logits(batch).sigmoid()
                if out.ndim==3:out=out.mean(1)
            chunks.append(out.cpu())
        return torch.cat(chunks).numpy()
    if job!='TEL_MOMENT':
        best=-np.inf
        bad=0
        start=1
        last=t.path/'last.pt'
        state=t.restore(last,lambda f:torch.load(f,map_location='cpu',weights_only=True))
        if state:
            model.load_state_dict(state['weights'])
            optimizer.load_state_dict(state['opt'])
            torch.set_rng_state(state['rng'])
            if device=='cuda':torch.cuda.set_rng_state(state['gpu'])
            start=state['epoch']+1
            best,bad,t.history=state['best'],state['bad'],state['history']
        for epoch in range(start,101):
            if epoch>20 and bad>=15:break
            model.train()
            losses=[]
            for idx in torch.randperm(len(xt),device=device).split(32 if ts else 128):
                optimizer.zero_grad(set_to_none=True)
                if ts:loss=ts_loss(model,xt[idx])
                else:
                    out=logits(xt[idx])
                    target=yt[idx] if out.ndim==2 else yt[idx,None].expand_as(out)
                    loss=F.binary_cross_entropy_with_logits(out,target)
                if not torch.isfinite(loss):raise ValueError('Non-finite loss')
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),3)
                optimizer.step()
                losses.append(loss.item())
            if ts:
                head=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(score(x[0]),y[0])
                val=head.predict_proba(score(x[1]))[:,1]
            else:val=score(x[1])
            ap=float(average_precision_score(y[1],val))
            val_loss=float(F.binary_cross_entropy(torch.tensor(val,dtype=torch.float32),torch.tensor(y[1])))
            t.progress(epoch=epoch,max_epochs=100,train_loss=float(np.mean(losses)),val_loss=val_loss,val_pr_auc=ap)
            if ap>best:
                best,bad=ap,0
                checkpoint(t.path/'best.pt',model.state_dict(),torch.save)
            else:bad+=1
            if dg:checkpoint(t.path/f'swad_{epoch}.pt',model.state_dict(),torch.save)
            state=dict(meta=t.meta,epoch=epoch,weights=model.state_dict(),opt=optimizer.state_dict(),
                       rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if device=='cuda' else None,
                       best=best,bad=bad,history=t.history)
            checkpoint(last,state,torch.save)
            if epoch%10==0:checkpoint(t.path/f'epoch_{epoch}.pt',state,torch.save)
        model.load_state_dict(torch.load(t.path/'best.pt',map_location=device,weights_only=True))
    if dg:
        baseline=score(x[3])
        # Epoch-level SWAD approximation. Detect a loss valley and stop after six bad epochs.
        curve=[row['val_loss'] for row in t.history if 'val_loss' in row]
        a=next((i for i in range(len(curve)-2) if curve[i]==min(curve[i:i+3])),int(np.argmin(curve)))
        threshold=1.2*np.mean(curve[a:a+3])
        b=next((i for i in range(a+1,len(curve)-5) if min(curve[i:i+6])>threshold),len(curve))
        avg=torch.optim.swa_utils.AveragedModel(model)
        for i in range(a,b):
            model.load_state_dict(torch.load(t.path/f'swad_{i+1}.pt',map_location=device,weights_only=True))
            avg.update_parameters(model)
        model.load_state_dict(avg.module.state_dict())
        checkpoint(t.path/'valley.pt',model.state_dict(),torch.save)
        np.savez_compressed(t.path/'erm.npz',p=baseline,y=y[3])
        t.meta.update(erm_ap=float(average_precision_score(y[3],baseline)),valley_epochs=[a+1,b])
    if ts or job=='TEL_MOMENT':
        @torch.no_grad()
        def embed(arr):
            if ts:return score(arr)
            chunks=[]
            for batch in torch.tensor(arr,device=device).split(64):
                seq=F.pad(batch.transpose(1,2),(512-86,0))
                mask=F.pad(torch.ones_like(batch[:,:,0],dtype=torch.long),(512-86,0))
                chunks.append(model(x_enc=seq,input_mask=mask).embeddings.cpu())
            return torch.cat(chunks).numpy()
        head=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(embed(x[0]),y[0])
        checkpoint(t.path/'head.pkl',head)
        return [head.predict_proba(embed(arr))[:,1] for arr in x[2:]]
    return [score(arr) for arr in x[2:]]


def execute(t,job,seed,device):
    x,y,ids=prepare(t,seed)
    model=model_for(job,x[0].shape[1],seed,device)
    if job=='DRIFT_ADWIN':return drift(t,seed,x,y,ids)
    notes=['Synthetic development only.' if not job.startswith('TEL') else
           'Whole-seam ASM evaluation. Same contiguous block across seeds, recording IDs unavailable.']
    if job in ('REG_TABICLV2','TAB_TABPFN35'):
        cols=REG if job=='REG_TABICLV2' else YCOLS
        scores={}
        preds={'eval_ids':ids[3]}
        for k,col in enumerate(cols):
            t.progress(message=col)
            path=t.path/f'{col}.pkl'
            head=t.restore(path)
            if head is None:
                model.fit(x[0],y[0][:,k])
                def predict(d):
                    return model.predict(d) if job=='REG_TABICLV2' else model.predict_proba(d)[:,1]
                head=dict(meta=t.meta,cal=predict(x[2]),ev=predict(x[3]))
                checkpoint(path,head)
            preds[col]=head['ev']
            preds[col+'_true']=y[3][:,k]
            diff=head['ev']-y[3][:,k]
            scores[col]=dict(mae=float(abs(diff).mean()),rmse=float(np.sqrt((diff**2).mean())))
        if job=='REG_TABICLV2':
            np.savez_compressed(t.path/'predictions.npz',**preds)
            return scores,notes
        cp=np.column_stack([t.restore(t.path/f'{col}.pkl')['cal'] for col in cols])
        ep=np.column_stack([preds[col] for col in cols])
    else:
        cp,ep=fit_net(t,model,job,x,y,device)
    if job=='TEL_TS2VEC':notes.append('Compact local TS2Vec variant with masked overlapping views, no encoder averaging.')
    if job=='DG_SWAD':notes.append('Epoch-level SWAD variant vs matched ERM. Three held weaves, one per seed.')
    if job.startswith('TAB_REFERENCE'):notes.append('Official model with engineered standardized flat inputs, classification only.')
    np.savez_compressed(t.path/'predictions.npz',cal_y=y[2],cal_p=cp,cal_ids=ids[2],eval_y=y[3],eval_p=ep,eval_ids=ids[3])
    return metrics(y[3],ep),notes


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--jobs',choices=JOBS,nargs='+',default=JOBS)
    parser.add_argument('--seeds',type=int,nargs='+',choices=[11,22,33],default=[11,22,33])
    parser.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    args=parser.parse_args()
    torch.set_num_threads(3)
    for job in args.jobs:
        failure=None
        try:
            if job.startswith('TEL'):
                inputs=tel_data()[0][0][:4]
            else:
                df,ids=tab_data(11)
                inputs=flat_matrix(df.iloc[ids[0][:4]],True).to_numpy(dtype='float32')
            if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable, retry --device cpu')
            model=model_for(job,inputs.shape[1],11,args.device)
            if isinstance(model,nn.Module):
                model.eval()
                with torch.no_grad():
                    sample=torch.tensor(inputs)
                    if job.startswith('TAB_REFERENCE'):out=model(sample,None)
                    elif job=='TEL_MOMENT':
                        out=model(x_enc=F.pad(sample.transpose(1,2),(426,0)),
                                  input_mask=F.pad(torch.ones((4,86),dtype=torch.long),(426,0))).embeddings
                    else:out=model(sample)
                    assert torch.isfinite(out).all()
            del model
        except Exception as exc:
            failure=repr(exc)
        print(job,failure or 'ready',flush=True)
        if args.preflight:continue
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            split={'DG_SWAD':'held_weave','DRIFT_ADWIN':'ordered_dev'}.get(job,
               'asm_contiguous_fit_early_cal_eval_v1' if job.startswith('TEL') else f'tab_dev_lots_{seed}')
            t=Trial(job,job,seed,split,not job.startswith('TEL'),dict(device=args.device,worker=SOURCE))
            if t.done():continue
            t.meta['source_sha256']=SOURCE
            if failure:
                for file in ['progress.json','result.json']:
                    js(t.path/file,dict(t.meta,status='blocked',blocker=failure,error=failure,finished=time.time()))
                continue
            try:
                t.progress(message='Preparing '+job)
                result,notes=execute(t,job,seed,args.device)
                t.finish(result,limitations=notes,comparison_complete=False)
            except Exception as exc:t.fail(exc)


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
