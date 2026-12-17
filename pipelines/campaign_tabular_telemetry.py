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


def replace_when_closed(tmp, path):
    # Short Windows reader locks from the monitor and plotting worker are transient.
    for attempt in range(14):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt==13:raise
            time.sleep(min(.02*2**attempt,.5))


def js(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    replace_when_closed(tmp,path)


def checkpoint(path, state, save=pickle.dump):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as stream:
        save(state, stream)
    replace_when_closed(tmp,path)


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
        if not p.exists():
            return False
        saved=json.loads(p.read_text())
        if saved.get('status')=='completed' and saved['config']!=self.meta['config'] and 'members' in self.meta['config']:
            # Retain prior ensemble evidence when another matched member becomes available.
            import shutil
            prior=self.path/'previous'/str(saved['started'])
            prior.mkdir(parents=True,exist_ok=True)
            for artifact in self.path.iterdir():
                if artifact.is_file() and not (prior/(artifact.name+'.previous')).exists():
                    shutil.copy2(artifact,prior/(artifact.name+'.previous'))
        return saved.get('status')=='completed' and saved['config']==self.meta['config']

    def restore(self, path, load=pickle.load):
        if not path.exists():
            return None
        with path.open('rb') as stream:
            data=load(stream)
        for field in ('model','config','seed','split_id','source_sha256','data_sha256'):
            # Compatible LSTM checkpoint before the file-lock retry and report-only fixes.
            if (field=='source_sha256' and self.meta['model']=='LSTM' and
                    data['meta'][field]=='3ad564c6048a8e5c02069893635534c7fd21f358141c4be5488572717c11c804'):
                self.meta['resumed_from_source']=data['meta'][field]
                continue
            if data['meta'][field] != self.meta[field]:
                raise ValueError(f'Cannot resume {path}: different {field}')
        return data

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
        t.meta['data_sha256']=hashlib.sha256(pd.util.hash_pandas_object(df.iloc[np.concatenate(ids)]).values.tobytes()).hexdigest()
        js(t.path/'split.json',dict(zip(['fit','early_stop','calibration','development_eval'],[x.tolist() for x in ids])))
        frames=[flat_matrix(x,name!='LR_raw') for x in [tr,va,ca,ev]]
        imp=SimpleImputer(strategy='median'); arrays=[imp.fit_transform(frames[0])]+[imp.transform(x) for x in frames[1:]]
        models=[]; cp=[]; ep=[]
        for k,col in enumerate(YCOLS):
            head=t.path/f'head_{k}.pkl'
            cached=t.restore(head)
            if cached is not None:
                models.append(cached['model']);cp.append(cached['pc']);ep.append(cached['pe'])
                continue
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
            checkpoint(head,dict(meta=t.meta,model=m,pc=pc,pe=pe))
            models.append(m);cp.append(pc);ep.append(pe)
        cp=np.column_stack(cp);ep=np.column_stack(ep)
        np.savez_compressed(t.path/'predictions.npz',cal_y=ca[YCOLS].to_numpy(),cal_p=cp,eval_y=ev[YCOLS].to_numpy(),eval_p=ep,
                            cal_ids=ids[2],eval_ids=ids[3],eval_lots=ev.lot_id.astype(str).to_numpy())
        with (t.path/'models.pkl').open('wb') as f:pickle.dump(dict(models=models,imputer=imp,columns=frames[0].columns.tolist()),f)
        t.finish(metrics(ev[YCOLS].to_numpy(),ep),limitations=['Synthetic-only development comparison; not factory validation.','No architecture tuning used evaluation labels.'])
    except Exception as e:t.fail(e)


def regression(seed,names):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from src.tabular.features import flat_matrix
    df,ids=tab_data(seed);tr,va,ca,ev=[df.iloc[ii] for ii in ids]
    imp=SimpleImputer(strategy='median'); xtr=imp.fit_transform(flat_matrix(tr,True));xv=imp.transform(flat_matrix(va,True));xe=imp.transform(flat_matrix(ev,True))
    for nm in names:
        t=Trial('REG_'+nm.upper(),nm,seed,f'tab_dev_lots_{seed}',True,dict(max_estimators=1000))
        if t.done():continue
        try:
            t.meta['data_sha256']=hashlib.sha256(pd.util.hash_pandas_object(df.iloc[np.concatenate(ids)]).values.tobytes()).hexdigest()
            js(t.path/'split.json',dict(zip(['fit','early_stop','calibration','development_eval'],[x.tolist() for x in ids])))
            res={};preds={};models={}
            for col in ['y_seam_strength_n','y_aql_defect_rate']:
                preds[col+'_true']=ev[col].to_numpy()
                head=t.path/f'{col}.pkl'
                cached=t.restore(head)
                if cached is not None:
                    models[col]=cached['model'];preds[col]=cached['prediction'];res[col]=cached['metrics']
                    continue
                t.progress(phase=f'fitting {col}')
                if nm=='NGBoost':
                    from ngboost import NGBRegressor
                    m=NGBRegressor(n_estimators=1000,learning_rate=.03,verbose=False,random_state=seed)
                    m.fit(xtr,tr[col].to_numpy(),X_val=xv,Y_val=va[col].to_numpy(),early_stopping_rounds=100)
                else:
                    m=HistGradientBoostingRegressor(max_iter=1000,learning_rate=.03,max_leaf_nodes=15,l2_regularization=10,early_stopping=True,n_iter_no_change=100,random_state=seed)
                    m.fit(xtr,tr[col].to_numpy())
                p=m.predict(xe);err=p-ev[col].to_numpy(); res[col]=dict(mae=float(np.abs(err).mean()),rmse=float(np.sqrt((err**2).mean())))
                preds[col]=p;models[col]=m
                if nm=='NGBoost':res[col]['negative_log_likelihood']=float(-m.pred_dist(xe).logpdf(ev[col].to_numpy()).mean())
                checkpoint(head,dict(meta=t.meta,model=m,prediction=p,metrics=res[col]))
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
        t.meta['data_sha256']=hashlib.sha256(b''.join(a.tobytes() for a in xs+ys)).hexdigest()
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
            m.fit(xx[0],ys[0].astype(int))
            if name=='MultiRocket':
                # aeon's default ridge classifier returns hard labels via predict_proba.
                # Use continuous margins and a disjoint fold for sigmoid calibration.
                def margins(x):
                    return m.pipeline_.decision_function(x).reshape(-1,1)
                platt=LogisticRegression().fit(margins(xx[1]),ys[1])
                cp,ep=[platt.predict_proba(margins(x))[:,1] for x in xx[2:]]
                checkpoint(t.path/'margin_calibrator.pkl',platt)
            else:
                cp=m.predict_proba(xx[2])[:,1];ep=m.predict_proba(xx[3])[:,1]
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
            xt=torch.tensor(xs[0]);yt=torch.tensor(ys[0]);pw=torch.tensor([(ys[0]==0).sum()/(ys[0]==1).sum()],device=device,dtype=torch.float32)
            def logits(x):
                return m(x)[1] if name in ['TCN','PatchTST'] else m(x)
            def predict(x):
                m.eval()
                with torch.no_grad():return torch.cat([logits(b.to(device)).sigmoid().cpu() for b in torch.tensor(x).split(128)]).numpy()
            best=-1.;bad=0;best_ep=0;start=1
            resume=t.path/'last.pt'
            state=t.restore(resume,lambda f:torch.load(f,map_location='cpu',weights_only=True))
            if state is not None:
                m.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
                start=state['epoch']+1
                best,bad,best_ep=state['best'],state['bad'],state['best_epoch']
                t.history=state['history']
                js(t.path/'history.json',t.history)
                torch.set_rng_state(state['rng'])
                if state['cuda_rng'] is not None:
                    torch.cuda.set_rng_state(state['cuda_rng'],device)
            for epoch in range(start,max_epochs+1):
                if epoch>20 and bad>=15:break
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
                t.progress(epoch=epoch,max_epochs=max_epochs,train_loss=float(np.mean(losses)),val_loss=float(log_loss(ys[1],p)),val_metric_name='early_stop_PR_AUC',val_metric_value=ap)
                if ap>best+1e-5:
                    best=ap;best_ep=epoch;bad=0;checkpoint(t.path/'best.pt',m.state_dict(),torch.save)
                else:bad+=1
                state=dict(meta=t.meta,epoch=epoch,model=m.state_dict(),optimizer=opt.state_dict(),
                           best=best,bad=bad,best_epoch=best_ep,history=t.history,rng=torch.get_rng_state(),
                           cuda_rng=torch.cuda.get_rng_state(device) if str(device).startswith('cuda') else None)
                checkpoint(resume,state,torch.save)
                if epoch%10==0:checkpoint(t.path/f'epoch_{epoch:03}.pt',state,torch.save)
                if epoch>=20 and bad>=15:break
            m.load_state_dict(torch.load(t.path/'best.pt',map_location=device,weights_only=True));cp=predict(xs[2]);ep=predict(xs[3])
            js(t.path/'checkpoint_config.json',dict(model=name,in_channels=1,recurrent_hidden=128,recurrent_layers=2,best_epoch=best_ep))
        np.savez_compressed(t.path/'predictions.npz',cal_y=ys[2],cal_p=cp,eval_y=ys[3],eval_p=ep,
                            cal_ids=np.r_[pairs[2][0],3436+pairs[2][1]],eval_ids=np.r_[pairs[3][0],3436+pairs[3][1]])
        t.finish(metrics(ys[3],ep),limitations=['Whole-seam classification, not a live prefix detector.','Same contiguous split across seeds; seeds measure training variability, not independent test sets.','Recording identifiers absent: recording-level leakage cannot be excluded.'])
    except Exception as e:t.fail(e)


def prefix_alarm(seed, tcn_path, saved):
    """Apply a whole-seam TCN to actual truncated inputs, with no lookahead."""
    t=Trial('TEL_PREFIX_ALARMS','TCN prefixes',seed,'asm_contiguous_fit_early_cal_eval_v1',False,
            dict(source=tcn_path.name,normal_calibration_fpr=.05,first_stitch=10))
    if t.done():return
    try:
        import torch
        from src.telemetry.models_ts import CausalMultiScaleDilatedTCN
        from matplotlib.figure import Figure
        t.progress(message='Loading saved TCN for truncated-input evaluation')
        torch.set_num_threads(3)
        model=CausalMultiScaleDilatedTCN(in_channels=1)
        model.load_state_dict(torch.load(tcn_path/'best.pt',map_location='cpu',weights_only=True))
        model.eval()
        xs,ys,norm,pairs=tel_data()
        with (tcn_path/'normalizer.pkl').open('rb') as stream:
            trained=pickle.load(stream)
        assert trained.baseline_k==norm.baseline_k==10
        np.testing.assert_array_equal(trained.train_iqr,norm.train_iqr)
        lengths=np.arange(10,xs[3].shape[1]+1)
        scores=[]
        with torch.inference_mode():
            for split,key in [(2,'cal'),(3,'eval')]:
                i,j=pairs[split]
                np.testing.assert_array_equal(saved[key+'_ids'],np.r_[i,3436+j])
                np.testing.assert_array_equal(saved[key+'_y'],ys[split])
                x=torch.from_numpy(xs[split])
                curve=[]
                for k in lengths:
                    if k%20==0:t.progress(message=f'{key} prefix up to stitch {k}')
                    curve.append(model(x[:,:k])[1].sigmoid().numpy())
                scores.append(np.column_stack(curve))
                np.testing.assert_allclose(curve[-1],saved[key+'_p'],atol=.001)
        cal,ev=scores
        # Calibrate against maximum over all prefixes per normal seam to control repeated looks.
        threshold=float(np.quantile(cal[ys[2]==0].max(axis=1),.95,method='higher'))
        y=ys[3].astype(bool)
        crossed=ev>threshold
        first=np.where(crossed.any(axis=1),lengths[crossed.argmax(axis=1)],-1)
        detected=y & (first>=0)
        alarmed=np.maximum.accumulate(crossed,axis=1)
        frame=pd.DataFrame(dict(stitch=lengths,recall=alarmed[y].mean(axis=0),
                                false_alarm_rate=alarmed[~y].mean(axis=0),
                                workload=alarmed.mean(axis=0),
                                prefix_ap=[average_precision_score(y,p) for p in ev.T]))
        frame.to_csv(t.path/'workload.csv',index=False)
        pd.DataFrame(dict(seam_id=saved['eval_ids'],label=y.astype(int),first_alarm=first,
                          remaining_stitches=np.where(first>=0,lengths[-1]-first,-1))).to_csv(t.path/'first_alarm.csv',index=False)
        np.savez_compressed(t.path/'prefix_scores.npz',lengths=lengths,cal_p=cal,eval_p=ev,
                            cal_ids=saved['cal_ids'],eval_ids=saved['eval_ids'],cal_y=ys[2],eval_y=ys[3])
        np.savez_compressed(t.path/'evaluation_predictions.npz',y=ys[3],p=ev.max(axis=1))
        fig=Figure(figsize=(10,4),layout='constrained')
        left,right=fig.subplots(1,2)
        for key in ['recall','false_alarm_rate','workload']:
            left.plot(lengths,frame[key],label=key.replace('_',' '))
        left.set(title='Cumulative alarms',xlabel='Stitches observed',ylabel='Fraction',ylim=(0,1))
        left.legend()
        right.hist(first[detected],bins=np.arange(10,92,4))
        right.set(title='Detected positive seams only',xlabel='First alarm stitch',ylabel='Count')
        fig.savefig(t.path/'alarms.png')
        t.finish(dict(**metrics(ys[3],ev.max(axis=1)),threshold=threshold,
                      recall=float(detected.sum()/y.sum()),false_alarm_rate=float((first[~y]>=0).mean()),
                      workload=float((first>=0).mean()),whole_seam_ap=float(frame.prefix_ap.iloc[-1]),
                      median_first_stitch=float(np.median(first[detected])) if detected.any() else None),
                 limitations=['Whole-seam training with truncated inference. No prefix-specific retraining.',
                              'Seam labels only. First alarm is measured from start, not defect onset. -1 means no alarm.',
                              'Peak prefix scores are uncalibrated. Threshold fixed on calibration normals only.',
                              'Same contiguous ASM split across seeds. Recording IDs unavailable.'],
                 comparison_complete=False)
    except Exception as e:t.fail(e)


def telemetry_pairs(seed, items):
    members=dict(items)
    base=f'TEL_TCN_seed{seed}'
    if base not in members:return
    prefix_alarm(seed,OUT/base,members[base])
    for tag,member in [('MULTIROCKET','MULTIROCKET'),('STATS','STATSLR')]:
        other=f'TEL_{member}_seed{seed}'
        if other not in members:continue
        t=Trial('TEL_ENSEMBLE_'+tag,'TCN + '+member,seed,'asm_contiguous_fit_early_cal_eval_v1',
                False,dict(members=[base,other],method='calibration fold logistic stack',C=.1))
        if t.done():continue
        try:
            t.progress(message='Fitting matched calibration stack')
            a,b=members[base],members[other]
            cal=np.column_stack([a['cal_p'],b['cal_p']])
            ev=np.column_stack([a['eval_p'],b['eval_p']])
            model=LogisticRegression(C=.1,max_iter=2000).fit(cal,a['cal_y'])
            checkpoint(t.path/'stack.pkl',model)
            p=model.predict_proba(ev)[:,1]
            y=a['eval_y']
            np.savez_compressed(t.path/'evaluation_predictions.npz',y=y,p=p,member_p=ev,eval_ids=a['eval_ids'])
            single=[float(average_precision_score(y,x)) for x in ev.T]
            result=metrics(y,p)
            result.update(tcn_ap=single[0],partner_ap=single[1],delta_vs_stronger=result['macro_pr_auc']-max(single))
            t.finish(result,limitations=['Disjoint calibration fold instead of full OOF stacking.',
                                         'Shared ASM split across seeds. Recording identifiers absent.'],
                     comparison_complete=False)
        except Exception as e:t.fail(e)


def postprocess(seed):
    from sklearn.isotonic import IsotonicRegression
    for prefix in ['TAB','TEL']:
        items=[]
        for d in sorted(OUT.glob(f'{prefix}_*_seed{seed}')):
            p=d/'predictions.npz';r=d/'result.json'
            if not p.exists() or not r.exists():continue
            meta=json.loads(r.read_text())
            if meta['seed']!=seed:continue
            if meta['status']!='completed' or 'ENSEMBLE' in d.name or 'CAL' in d.name:continue
            z=np.load(p,allow_pickle=True)
            if not {'cal_y','cal_p','eval_y','eval_p'}<=set(z.files):continue
            items.append((d.name,{k:z[k] for k in z.files}))
        if not items:continue
        for member,z in items:
            for key in ('cal_ids','eval_ids','cal_y','eval_y'):
                if not np.array_equal(z[key],items[0][1][key]):
                    raise ValueError(f'{member} mismatch on {key}')
        if prefix=='TEL':telemetry_pairs(seed,items)
        # Each base model used the same fit/early/cal/eval split; stack only on calibration.
        y=items[0][1]['cal_y'];ye=items[0][1]['eval_y'];y=y[:,None] if y.ndim==1 else y;ye=ye[:,None] if ye.ndim==1 else ye
        for method in ['mean','stack']:
            if len(items)<2:continue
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
                for name in args.models or ['LR_raw','LR_eng','CatBoost','LightGBM','ExtraTrees','EBM','RealMLP','HGB','NGBoost','StatsLR','MultiRocket']:
                    if name in ['StatsLR','MultiRocket']:telemetry(name,seed,'cpu',args.max_epochs)
                    elif name in ['HGB','NGBoost']:regression(seed,[name])
                    else:tabular(name,seed,'cpu')
            elif args.stage=='gpu':
                for name in args.models or ['TCN','PatchTST','RNN','GRU','LSTM']:telemetry(name,seed,args.device,args.max_epochs)
            else:postprocess(seed)


if __name__=='__main__':main()
