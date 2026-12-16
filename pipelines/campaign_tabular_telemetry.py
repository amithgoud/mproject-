"""Resumable matched comparisons; historical final tabular test is never touched.

Run CPU first, then neural telemetry in the shared GPU queue. Results are exploratory
development comparisons, not evidence for factory deployment.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import pickle
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

OUT = ROOT / "artifacts/hypothesis_campaign/runs"
YCOLS = ['y_skipped_stitch','y_open_seam','y_fabric_damage','y_uneven_stitching']


def js(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    tmp.replace(path)


class Trial:
    def __init__(self, hypothesis_id, model, seed, split_id, synthetic, config):
        self.path = OUT / f'{hypothesis_id}_seed{seed}'
        self.path.mkdir(parents=True, exist_ok=True)
        self.started = time.time()
        self.meta = dict(hypothesis_id=hypothesis_id, model=model, seed=seed, split_id=split_id,
                         is_synthetic=synthetic, config=config, started=self.started,
                         source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        self.history = []

    def done(self):
        p = self.path/'result.json'
        return p.exists() and json.loads(p.read_text()).get('status') == 'completed'

    def progress(self, **kw):
        state = dict(self.meta, status='running', elapsed_seconds=time.time()-self.started, **kw)
        js(self.path/'progress.json', state)
        self.history.append(kw)
        js(self.path/'history.json', self.history)
        print(json.dumps({k:v for k,v in state.items() if k not in ['config','source_sha256']}), flush=True)

    def finish(self, metrics, **extra):
        r = dict(self.meta, status='completed', finished=time.time(), elapsed_seconds=time.time()-self.started,
                 metrics=metrics, artifacts=str(self.path), **extra)
        js(self.path/'result.json', r)
        js(self.path/'progress.json', r)

    def fail(self, exc):
        (self.path/'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        r = dict(self.meta, status='failed', error=repr(exc), finished=time.time())
        js(self.path/'result.json', r)
        js(self.path/'progress.json', r)
        traceback.print_exc()


def metrics(y, p):
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1-1e-6)
    if y.ndim == 1:
        y,p=y[:,None],p[:,None]
    aps = [float(average_precision_score(y[:,k],p[:,k])) for k in range(y.shape[1])]
    aucs = [float(roc_auc_score(y[:,k],p[:,k])) for k in range(y.shape[1])]
    return dict(macro_pr_auc=float(np.mean(aps)), per_head_pr_auc=aps, macro_roc_auc=float(np.mean(aucs)),
                log_loss=float(np.mean([log_loss(y[:,k],p[:,k],labels=[0,1]) for k in range(y.shape[1])])),
                brier=float(np.mean((y-p)**2)), prevalence=float(y.mean()))


def tab_data(seed):
    df = pd.read_parquet(ROOT/'data/synthetic/stage1_process.parquet')
    sp = json.loads((ROOT/'data/processed/stage1_splits.json').read_text())
    dev=np.asarray(sp['dev_idx']); rng=np.random.default_rng(seed)
    lots=df.iloc[dev].lot_id.unique().copy(); rng.shuffle(lots)
    # Each split is whole-lot. Evaluation is development-only, never historical final test.
    a,b,c=int(.60*len(lots)),int(.75*len(lots)),int(.85*len(lots))
    ids=[dev[df.iloc[dev].lot_id.isin(ll).to_numpy()] for ll in [lots[:a],lots[a:b],lots[b:c],lots[c:]]]
    assert len(set(np.concatenate(ids)))==len(dev)
    assert not set(np.concatenate(ids)) & set(sp['final_test_idx'])
    return df,ids


def tabular(name, seed, device):
    from src.tabular.features import flat_matrix, gbdt_frame, GBDT_CAT_COLS
    df,ids=tab_data(seed); tr,va,ca,ev=[df.iloc[ii].reset_index(drop=True) for ii in ids]
    key={'LR_raw':'TAB_LR_RAW','LR_eng':'TAB_LR_ENG','CatBoost':'TAB_CATBOOST','LightGBM':'TAB_LIGHTGBM',
         'ExtraTrees':'TAB_EXTRA_TREES','EBM':'TAB_EBM','RealMLP':'TAB_REALMLP','TabICLv2':'TAB_TABICLV2'}[name]
    cfg=dict(split='seeded whole-lot development 60/15/10/15; historical final untouched', device=device,
             max_boost_rounds=1500,early_stopping_rounds=100,neural_epochs=100,cpu_threads=3)
    t=Trial(key,name,seed,f'tab_dev_lots_{seed}',True,cfg)
    if t.done(): return
    try:
        t.progress(phase='preparing')
        js(t.path/'split.json',dict(zip(['fit','early_stop','calibration','development_eval'],[x.tolist() for x in ids])))
        frames=[flat_matrix(x,name!='LR_raw') for x in [tr,va,ca,ev]]
        imp=SimpleImputer(strategy='median'); arrays=[imp.fit_transform(frames[0])]+[imp.transform(x) for x in frames[1:]]
        models=[]; cp=[]; ep=[]
        for k,col in enumerate(YCOLS):
            t.progress(phase=f'fitting {col}',epoch=k,max_epochs=4)
            if name.startswith('LR'):
                m=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=2000,random_state=seed+k))
                m.fit(arrays[0],tr[col]); pc=m.predict_proba(arrays[2])[:,1]; pe=m.predict_proba(arrays[3])[:,1]
            elif name=='CatBoost':
                from catboost import CatBoostClassifier
                m=CatBoostClassifier(iterations=1500,depth=4,learning_rate=.04,l2_leaf_reg=10,rsm=.8,thread_count=3,
                                     random_seed=seed+k,verbose=False,allow_writing_files=False)
                m.fit(gbdt_frame(tr,False),tr[col],cat_features=list(GBDT_CAT_COLS),eval_set=(gbdt_frame(va,False),va[col]),early_stopping_rounds=100)
                pc=m.predict_proba(gbdt_frame(ca,False))[:,1];pe=m.predict_proba(gbdt_frame(ev,False))[:,1]
            elif name=='LightGBM':
                from lightgbm import LGBMClassifier,early_stopping
                m=LGBMClassifier(n_estimators=1500,num_leaves=8,learning_rate=.03,min_child_samples=40,reg_lambda=10,n_jobs=3,verbosity=-1,random_state=seed+k)
                m.fit(gbdt_frame(tr,True),tr[col],eval_set=[(gbdt_frame(va,True),va[col])],callbacks=[early_stopping(100,verbose=False)])
                pc=m.predict_proba(gbdt_frame(ca,True))[:,1];pe=m.predict_proba(gbdt_frame(ev,True))[:,1]
            elif name=='ExtraTrees':
                from sklearn.ensemble import ExtraTreesClassifier
                m=ExtraTreesClassifier(n_estimators=600,min_samples_leaf=5,max_features=.7,n_jobs=3,random_state=seed+k)
                m.fit(arrays[0],tr[col]);pc=m.predict_proba(arrays[2])[:,1];pe=m.predict_proba(arrays[3])[:,1]
            elif name=='EBM':
                from interpret.glassbox import ExplainableBoostingClassifier
                m=ExplainableBoostingClassifier(max_rounds=5000,early_stopping_rounds=100,outer_bags=8,interactions=10,n_jobs=3,random_state=seed+k)
                m.fit(arrays[0],tr[col]);pc=m.predict_proba(arrays[2])[:,1];pe=m.predict_proba(arrays[3])[:,1]
            elif name=='RealMLP':
                from pytabkit import RealMLP_TD_Classifier
                m=RealMLP_TD_Classifier(n_epochs=100,device=device,n_threads=3,random_state=seed+k,verbosity=0)
                # Explicit external early-stop fold, not evaluation labels.
                xx=np.concatenate(arrays[:2]); yy=np.r_[tr[col],va[col]]
                m.fit(xx,yy,val_idxs=np.arange(len(tr),len(xx)))
                pc=m.predict_proba(arrays[2])[:,1];pe=m.predict_proba(arrays[3])[:,1]
            else:
                from tabicl import TabICLClassifier
                m=TabICLClassifier(device=device,random_state=seed+k)
                m.fit(arrays[0],tr[col]);pc=m.predict_proba(arrays[2])[:,1];pe=m.predict_proba(arrays[3])[:,1]
            models.append(m);cp.append(pc);ep.append(pe)
        cp=np.column_stack(cp);ep=np.column_stack(ep)
        np.savez_compressed(t.path/'predictions.npz',cal_y=ca[YCOLS].to_numpy(),cal_p=cp,eval_y=ev[YCOLS].to_numpy(),eval_p=ep,
                            cal_ids=ids[2],eval_ids=ids[3],eval_lots=ev.lot_id.astype(str).to_numpy())
        with (t.path/'models.pkl').open('wb') as f:pickle.dump(dict(models=models,imputer=imp,columns=frames[0].columns.tolist()),f)
        t.finish(metrics(ev[YCOLS].to_numpy(),ep),limitations=['Synthetic-only development comparison; not factory validation.','No architecture tuning used evaluation labels.'])
    except Exception as e:t.fail(e)


def regression(seed):
    from ngboost import NGBRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor
    from src.tabular.features import flat_matrix
    df,ids=tab_data(seed);tr,va,ca,ev=[df.iloc[ii] for ii in ids]
    imp=SimpleImputer(strategy='median'); xtr=imp.fit_transform(flat_matrix(tr,True));xv=imp.transform(flat_matrix(va,True));xe=imp.transform(flat_matrix(ev,True))
    for nm in ['HGB','NGBoost']:
        t=Trial('REG_'+nm.upper(),nm,seed,f'tab_dev_lots_{seed}',True,dict(max_estimators=1000))
        if t.done():continue
        try:
            res={};preds={};models={}
            for col in ['y_seam_strength_n','y_aql_defect_rate']:
                t.progress(phase=f'fitting {col}')
                if nm=='NGBoost':
                    m=NGBRegressor(n_estimators=1000,learning_rate=.03,verbose=False,random_state=seed)
                    m.fit(xtr,tr[col].to_numpy(),X_val=xv,Y_val=va[col].to_numpy(),early_stopping_rounds=100)
                else:
                    m=HistGradientBoostingRegressor(max_iter=1000,learning_rate=.03,max_leaf_nodes=15,l2_regularization=10,early_stopping=True,n_iter_no_change=100,random_state=seed)
                    m.fit(xtr,tr[col].to_numpy())
                p=m.predict(xe);err=p-ev[col].to_numpy(); res[col]=dict(mae=float(np.abs(err).mean()),rmse=float(np.sqrt((err**2).mean())))
                preds[col]=p;models[col]=m
                if nm=='NGBoost':res[col]['negative_log_likelihood']=float(-m.pred_dist(xe).logpdf(ev[col].to_numpy()).mean())
            np.savez_compressed(t.path/'predictions.npz',**preds,eval_ids=ids[3])
            with (t.path/'models.pkl').open('wb') as f:pickle.dump(dict(models=models,imputer=imp),f)
            t.finish(res)
        except Exception as e:t.fail(e)


def tel_data():
    from src.telemetry.preprocessing import CausalTelemetryNormalizer
    folder=ROOT/'data/raw/telemetry/asm_paper8/data'
    n=np.load(folder/'normal-3436x86.npy').astype('float32');a=np.load(folder/'anomalous-206x86.npy').astype('float32')
    pairs=[(np.arange(2198),np.arange(48)),(np.arange(2198,2748),np.arange(48,60)),(np.arange(2748,3092),np.arange(60,106)),(np.arange(3092,len(n)),np.arange(106,len(a)))]
    xx=[np.concatenate([n[i],a[j]])[:,:,None] for i,j in pairs];yy=[np.r_[np.zeros(len(i)),np.ones(len(j))].astype('float32') for i,j in pairs]
    norm=CausalTelemetryNormalizer().fit(xx[0]);xx=[norm.transform(x) for x in xx]
    return xx,yy,norm,pairs


def telemetry(name,seed,device,max_epochs=100):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from src.telemetry.models_ts import CausalMultiScaleDilatedTCN,LightPatchTST
    t=Trial('TEL_'+name.upper(),name,seed,'asm_contiguous_fit_early_cal_eval_v1',False,dict(max_epochs=max_epochs,min_epochs=20,patience=15,batch_size=64,lr=.001,device=device))
    if t.done():return
    try:
        t.progress(phase='preparing')
        xs,ys,norm,pairs=tel_data();js(t.path/'split.json',{k:dict(normal=i.tolist(),anomalous=j.tolist()) for k,(i,j) in zip(['fit','early_stop','calibration','evaluation'],pairs)})
        with (t.path/'normalizer.pkl').open('wb') as f:pickle.dump(norm,f)
        if name in ['MultiRocket','StatsLR']:
            if name=='MultiRocket':
                from aeon.classification.convolution_based import MultiRocketClassifier
                m=MultiRocketClassifier(n_kernels=10000,n_jobs=3,random_state=seed)
                xx=[x.transpose(0,2,1) for x in xs]
            else:
                xx=[np.c_[x.mean((1,2)),x.std((1,2)),np.quantile(x[:,:,0],[.1,.5,.9],axis=1).T,np.abs(np.diff(x[:,:,0],axis=1)).mean(1)] for x in xs]
                m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=1,random_state=seed))
            t.progress(phase='fitting full training sequences')
            m.fit(xx[0],ys[0].astype(int));cp=m.predict_proba(xx[2])[:,1];ep=m.predict_proba(xx[3])[:,1]
            with (t.path/'model.pkl').open('wb') as f:pickle.dump(m,f)
        else:
            torch.set_num_threads(3);torch.manual_seed(seed);np.random.seed(seed)
            if name=='TCN':m=CausalMultiScaleDilatedTCN(in_channels=1)
            elif name=='PatchTST':m=LightPatchTST(in_channels=1)
            else:
                class Recurrent(nn.Module):
                    def __init__(self):
                        super().__init__(); cls={'RNN':nn.RNN,'GRU':nn.GRU,'LSTM':nn.LSTM}[name]
                        self.encoder=cls(1,128,num_layers=2,batch_first=True,dropout=.2);self.head=nn.Linear(128,1)
                    def forward(self,x):return self.head(self.encoder(x)[0][:,-1]).squeeze(1)
                m=Recurrent()
            m=m.to(device);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001)
            xt=torch.tensor(xs[0]);yt=torch.tensor(ys[0]);pw=torch.tensor([(ys[0]==0).sum()/(ys[0]==1).sum()],device=device)
            def logits(x):
                return m(x)[1] if name in ['TCN','PatchTST'] else m(x)
            def predict(x):
                m.eval()
                with torch.no_grad():return torch.cat([logits(b.to(device)).sigmoid().cpu() for b in torch.tensor(x).split(128)]).numpy()
            best=-1.;bad=0;best_ep=0
            for epoch in range(1,max_epochs+1):
                m.train();losses=[]
                for ids in torch.randperm(len(xt)).split(64):
                    opt.zero_grad(set_to_none=True);bx=xt[ids].to(device);by=yt[ids].to(device)
                    if name=='TCN':
                        rec,lg,_=m(bx);loss=F.binary_cross_entropy_with_logits(lg,by,pos_weight=pw)+.1*F.huber_loss(rec,bx[:,1:])
                    elif name=='PatchTST':
                        rec,lg,_,patch=m(bx);loss=F.binary_cross_entropy_with_logits(lg,by,pos_weight=pw)+.1*F.mse_loss(rec,patch)
                    else:loss=F.binary_cross_entropy_with_logits(m(bx),by,pos_weight=pw)
                    if not torch.isfinite(loss):raise ValueError('non-finite loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),3);opt.step();losses.append(loss.item())
                p=predict(xs[1]);ap=float(average_precision_score(ys[1],p))
                t.progress(epoch=epoch,max_epochs=max_epochs,train_loss=float(np.mean(losses)),val_metric_name='early_stop_PR_AUC',val_metric_value=ap)
                if ap>best+1e-5:
                    best=ap;best_ep=epoch;bad=0;torch.save(m.state_dict(),t.path/'best.pt')
                else:bad+=1
                if epoch>=20 and bad>=15:break
            m.load_state_dict(torch.load(t.path/'best.pt',map_location=device,weights_only=True));cp=predict(xs[2]);ep=predict(xs[3])
            js(t.path/'checkpoint_config.json',dict(model=name,in_channels=1,recurrent_hidden=128,recurrent_layers=2,best_epoch=best_ep))
        np.savez_compressed(t.path/'predictions.npz',cal_y=ys[2],cal_p=cp,eval_y=ys[3],eval_p=ep)
        t.finish(metrics(ys[3],ep),limitations=['Whole-seam classification, not a live prefix detector.','Same contiguous split across seeds; seeds measure training variability, not independent test sets.','Recording identifiers absent: recording-level leakage cannot be excluded.'])
    except Exception as e:t.fail(e)


def postprocess(seed):
    from sklearn.isotonic import IsotonicRegression
    for prefix in ['TAB','TEL']:
        items=[]
        for d in sorted(OUT.glob(f'{prefix}_*_seed{seed}')):
            p=d/'predictions.npz';r=d/'result.json'
            if not p.exists() or not r.exists():continue
            meta=json.loads(r.read_text())
            if meta['status']!='completed' or 'ENSEMBLE' in d.name or 'CAL' in d.name:continue
            z=np.load(p,allow_pickle=True)
            if not {'cal_y','cal_p','eval_y','eval_p'}<=set(z.files):continue
            items.append((d.name,{k:z[k] for k in z.files}))
        if not items:continue
        # Each base model used the same fit/early/cal/eval split; stack only on calibration.
        y=items[0][1]['cal_y'];ye=items[0][1]['eval_y'];y=y[:,None] if y.ndim==1 else y;ye=ye[:,None] if ye.ndim==1 else ye
        for method in ['mean','stack']:
            t=Trial(prefix+'_ENSEMBLE_'+method.upper(),method,seed,prefix+'_matched_split',prefix=='TAB',dict(members=[n for n,_ in items]))
            if t.done():continue
            try:
                t.progress(phase='fitting calibration-only ensemble')
                pc=np.stack([z['cal_p'].reshape(len(y),-1) for _,z in items],axis=2);pe=np.stack([z['eval_p'].reshape(len(ye),-1) for _,z in items],axis=2)
                models=[];pred=[]
                for k in range(y.shape[1]):
                    if method=='mean':pr=pe[:,k].mean(1)
                    else:
                        m=LogisticRegression(C=.1,max_iter=2000).fit(pc[:,k],y[:,k]);pr=m.predict_proba(pe[:,k])[:,1];models.append(m)
                    pred.append(pr)
                pred=np.column_stack(pred);np.savez_compressed(t.path/'evaluation_predictions.npz',y=ye,p=pred)
                with (t.path/'models.pkl').open('wb') as f:pickle.dump(models,f)
                t.finish(metrics(ye,pred),limitations=['Holdout stacking, not out-of-fold stacking; small calibration set may limit reliability.'])
            except Exception as e:t.fail(e)
        for member,z in items:
            for method in ['platt','isotonic','beta']:
                t=Trial(prefix+'_CAL_'+method.upper()+'_'+member.split('_seed')[0],method,seed,prefix+'_matched_split',prefix=='TAB',dict(member=member))
                if t.done():continue
                try:
                    cp=z['cal_p'].reshape(len(y),-1);ep=z['eval_p'].reshape(len(ye),-1);pred=[];mods=[]
                    for k in range(y.shape[1]):
                        if method=='isotonic':m=IsotonicRegression(out_of_bounds='clip').fit(cp[:,k],y[:,k]);pr=m.predict(ep[:,k])
                        elif method=='beta':
                            from betacal import BetaCalibration
                            m=BetaCalibration(parameters='abm').fit(np.clip(cp[:,k],1e-6,1-1e-6),y[:,k]);pr=m.predict(np.clip(ep[:,k],1e-6,1-1e-6))
                        else:
                            m=LogisticRegression(C=1,max_iter=2000).fit(cp[:,k,None],y[:,k]);pr=m.predict_proba(ep[:,k,None])[:,1]
                        pred.append(pr);mods.append(m)
                    np.savez_compressed(t.path/'evaluation_predictions.npz',y=ye,p=np.column_stack(pred))
                    with (t.path/'calibrators.pkl').open('wb') as f:pickle.dump(mods,f)
                    t.finish(metrics(ye,np.column_stack(pred)))
                except Exception as e:t.fail(e)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['cpu','gpu','postprocess'],default='cpu');p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33]);p.add_argument('--device',default='cuda');p.add_argument('--models',nargs='+');p.add_argument('--max-epochs',type=int,default=100);args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    js(OUT.parent/('environment_'+args.stage+'.json'),dict(python=sys.version,executable=sys.executable,packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}))
    with threadpool_limits(limits=3):
        for seed in args.seeds:
            if args.stage=='cpu':
                for name in args.models or ['LR_raw','LR_eng','CatBoost','LightGBM','ExtraTrees','EBM','RealMLP']:tabular(name,seed,'cpu')
                regression(seed)
                for name in ['StatsLR','MultiRocket']:telemetry(name,seed,'cpu',args.max_epochs)
            elif args.stage=='gpu':
                for name in args.models or ['TCN','PatchTST','RNN','GRU','LSTM']:telemetry(name,seed,args.device,args.max_epochs)
            postprocess(seed)


if __name__=='__main__':main()
