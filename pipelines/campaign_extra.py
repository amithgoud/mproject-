"""Serial development-only follow-ups. Run after campaign_tabular_telemetry.py CPU."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

from campaign_tabular_telemetry import OUT, Trial, YCOLS, js, metrics, tab_data
from src.tabular.features import flat_matrix

REG = ['y_seam_strength_n', 'y_aql_defect_rate']
SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def checkpoint(path, obj):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def assess(t, ev, y, p, **extras):
    np.savez_compressed(t.path/'evaluation_predictions.npz', y=y, p=p, eval_ids=ev.index,
                        lots=ev.lot_id.astype(str).to_numpy(dtype=str), **extras)
    return metrics(y, p)


def workload(t, ca, ev, cp, ep):
    # Largest threshold with (misses + 1)/(calibration positives + 1) <= target.
    rows = []
    for j, col in enumerate(YCOLS):
        positive = np.sort(cp[ca[col].to_numpy()==1, j])
        for fnr in (.05, .10, .15, .20, .25, .30, .40, .50):
            k = int(np.floor(fnr*(len(positive)+1))) - 1
            threshold = float(positive[k]) if k >= 0 else 0.
            review = ep[:, j] >= threshold
            actual = ev[col].to_numpy()==1
            rows.append(dict(head=col, target_fnr=fnr, calibration_positives=len(positive),
                             threshold=threshold, review_rate=review.mean(),
                             fnr=(~review[actual]).mean(), missed=(actual & ~review).sum()))
    pd.DataFrame(rows).to_csv(t.path/'risk_workload.csv', index=False)


def loss_trial(t, sets, seed, kind):
    tr, va, ca, ev = sets
    torch.manual_seed(seed)
    prep = make_pipeline(SimpleImputer(strategy='median'), StandardScaler()).fit(flat_matrix(tr, True))
    target = StandardScaler().fit(tr[REG])
    x = [torch.tensor(prep.transform(flat_matrix(d, True)), dtype=torch.float32) for d in sets]
    y = [torch.tensor(d[YCOLS].to_numpy(), dtype=torch.float32) for d in sets]
    r = [torch.tensor(target.transform(d[REG]), dtype=torch.float32) for d in sets]
    def trunk(width):
        return nn.Sequential(nn.Linear(x[0].shape[1], width), nn.SiLU(), nn.Dropout(.1),
                             nn.Linear(width, width), nn.SiLU())
    # Match parameter counts approximately by reducing each independent trunk.
    separate = kind == 'SEPARATE_TASKS'
    width = 128
    if separate:
        n = x[0].shape[1]
        width = min(range(1, 128), key=lambda w: abs(2*w*(n+w+2)+6*w-128*(n+136)))
    net = nn.ModuleDict(dict(shared=trunk(width), cls=nn.Linear(width, 4), reg=nn.Linear(width, 2)))
    if separate:
        net['second'] = trunk(width)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    t.meta['config'].update(width=width, parameters=sum(p.numel() for p in net.parameters()),
                            batch_size=256, lr=.001, patience=15, min_epochs=20,
                            max_epochs=100, regression_weight=.1)
    def predict(batch):
        h = net.shared(batch)
        return net.cls(h), net.reg(net.second(batch) if separate else h)
    best, best_epoch, first = -1., 0, 1
    last = t.path/'last.pt'
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['source']!=SHA or state['data']!=t.meta['data_sha256']:
            raise ValueError('Different source or data for resume')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        best, best_epoch, first = state['best'], state['best_epoch'], state['epoch']+1
        t.history = [h for h in json.loads((t.path/'history.json').read_text()) if h.get('epoch',0)<first]
    with (t.path/'preprocessing.pkl').open('wb') as f:
        pickle.dump((prep,target), f)
    for epoch in range(first, 101):
        if epoch>20 and epoch-1-best_epoch>=15:
            break
        net.train()
        losses, conflicts = [], []
        for idx in torch.randperm(len(tr)).split(256):
            logits, values = predict(x[0][idx])
            truth = y[0][idx]
            cls = nn.functional.binary_cross_entropy_with_logits(logits, truth)
            if kind == 'ASYMMETRIC':
                p = logits.sigmoid()
                q = (1-p+.05).clamp(max=1.)
                cls = -(truth*nn.functional.logsigmoid(logits)+(1-truth)*(1-q).pow(4)*q.log()).mean()
            reg = .1*nn.functional.mse_loss(values, r[0][idx])
            opt.zero_grad()
            if not separate:
                params = list(net.shared.parameters())
                a,b = [torch.cat([g.flatten() for g in torch.autograd.grad(l,params,retain_graph=True)])
                       for l in (cls,reg)]
                dot = a.dot(b)
                conflicts.append(float(dot<0))
            (cls+reg).backward()
            if kind=='PCGRAD' and dot<0:
                corrected = a+b-dot*(b/b.dot(b).clamp_min(1e-12)+a/a.dot(a).clamp_min(1e-12))
                for param,g in zip(params,corrected.split([v.numel() for v in params])):
                    param.grad.copy_(g.view_as(param))
            opt.step()
            losses.append(float((cls+reg).detach()))
        net.eval()
        with torch.no_grad():
            logits, values = predict(x[1])
            score = float(average_precision_score(y[1].numpy(), logits.sigmoid().numpy()))
            val = float(nn.functional.binary_cross_entropy_with_logits(logits,y[1]))
            rmse = float(nn.functional.mse_loss(values,r[1]).sqrt())
        if score > best:
            best, best_epoch = score, epoch
            checkpoint(t.path/'best.pt',net.state_dict())
        t.progress(epoch=epoch,max_epochs=100,train_loss=float(np.mean(losses)),val_loss=val,
                   val_pr_auc=score,val_std_rmse=rmse,
                   conflict_fraction=float(np.mean(conflicts)) if conflicts else None)
        checkpoint(last,dict(source=SHA,data=t.meta['data_sha256'],epoch=epoch,model=net.state_dict(),
                             optimizer=opt.state_dict(),rng=torch.get_rng_state(),best=best,best_epoch=best_epoch))
    net.load_state_dict(torch.load(t.path/'best.pt',weights_only=True))
    net.eval()
    with torch.no_grad():
        cp = predict(x[2])[0].sigmoid().numpy()
        logits,values = predict(x[3])
        ep = logits.sigmoid().numpy()
    rp = target.inverse_transform(values.numpy())
    workload(t,ca,ev,cp,ep)
    res = assess(t,ev,y[3].numpy(),ep,reg_y=ev[REG].to_numpy(),reg_p=rp)
    for j,col in enumerate(REG):
        res[col+'_rmse'] = float(np.mean((rp[:,j]-ev[col].to_numpy())**2)**.5)
    res['best_epoch'] = best_epoch
    return res


def quantile(t,sets,seed):
    tr,_,ca,ev = sets
    x,xc,xe = [flat_matrix(d,True) for d in (tr,ca,ev)]
    results, rows, predictions = {}, [], dict(eval_ids=ev.index)
    for j,col in enumerate(REG):
        pred = []
        for i,q in enumerate((.05,.5,.95)):
            t.progress(epoch=3*j+i,max_epochs=6,message=f'{col}, quantile {q}')
            model = HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=400,
                        max_leaf_nodes=15,learning_rate=.04,early_stopping=False,random_state=seed)
            model.fit(x,tr[col])
            with (t.path/f'{col}_{q}.pkl').open('wb') as f:
                pickle.dump(model,f)
            pred.append((model.predict(xc),model.predict(xe)))
        low,mid,high = np.sort([p[1] for p in pred],axis=0)
        a,_,b = np.sort([p[0] for p in pred],axis=0)
        score = np.maximum(a-ca[col].to_numpy(),ca[col].to_numpy()-b)
        delta = max(0.,float(np.sort(score)[int(np.ceil(.9*(len(score)+1)))-1]))
        low -= delta
        high += delta
        actual = ev[col].to_numpy()
        predictions[col] = mid
        predictions[col+'_interval'] = np.column_stack([low,high,actual])
        covered = (actual>=low)&(actual<=high)
        results[col] = dict(coverage=float(covered.mean()),width=float((high-low).mean()),
                            mae=float(abs(actual-mid).mean()), adjustment=delta)
        for weave,ids in ev.groupby('fabric_weave',observed=True).indices.items():
            rows.append(dict(target=col,weave=weave,n=len(ids),coverage=covered[ids].mean(),
                             width=(high-low)[ids].mean()))
    pd.DataFrame(rows).to_csv(t.path/'weave_coverage.csv',index=False)
    np.savez_compressed(t.path/'predictions.npz',**predictions)
    return results


def ood(t,sets,seed,kind):
    tr,_,ca,ev = sets
    prep = make_pipeline(SimpleImputer(strategy='median'),StandardScaler()).fit(flat_matrix(tr,True))
    x,xc,xe = [prep.transform(flat_matrix(d,True)) for d in (tr,ca,ev)]
    if kind=='IF':
        model = IsolationForest(n_estimators=500,n_jobs=3,random_state=seed).fit(x)
        score = lambda z: -model.score_samples(z)
    else:
        model = NearestNeighbors(n_neighbors=10).fit(x)
        score = lambda z: model.kneighbors(z)[0].mean(1)
    calibrated = np.sort(score(xc))
    raw = score(xe)
    rank = np.searchsorted(calibrated,raw)/(len(calibrated)+1)
    with (t.path/'model.pkl').open('wb') as f:
        pickle.dump((prep,model,calibrated),f)
    fault = ev.is_injected_fault.astype(int).to_numpy()
    fpr,tpr,_ = roc_curve(fault,raw)
    assess(t,ev,fault,rank,raw_score=raw)
    table = pd.DataFrame(dict(style=ev.style_id,fault=fault,alarm=rank>=.95))
    table.loc[table.fault==0].groupby('style').alarm.agg(['size','mean']).to_csv(t.path/'style_fpr.csv')
    return dict(pr_auc=float(average_precision_score(fault,raw)),fpr95=float(fpr[tpr>=.95][0]),
                roc_auc=float(metrics(fault,rank)['macro_roc_auc']),score_type='anomaly percentile, not probability')


def blend(t,sets,seed,kind):
    _,_,ca,ev = sets
    members = ['LR_ENG','CATBOOST','LIGHTGBM'] + ([] if kind=='CORE' else [kind])
    t.meta['config']['members'] = members
    cps,eps = [],[]
    for member in members:
        path = OUT/f'TAB_{member}_seed{seed}'
        if not (path/'result.json').exists() or json.loads((path/'result.json').read_text())['status']!='completed':
            raise RuntimeError(f'No completed {path.name} for holdout blend')
        with np.load(path/'predictions.npz') as z:
            for split,d in [('cal',ca),('eval',ev)]:
                np.testing.assert_array_equal(z[split+'_ids'],d.index)
                np.testing.assert_array_equal(z[split+'_y'],d[YCOLS].to_numpy())
            cps.append(z['cal_p'])
            eps.append(z['eval_p'])
    weights = []
    for j,col in enumerate(YCOLS):
        pred = np.column_stack([p[:,j] for p in cps])
        truth = ca[col].to_numpy()
        uniform = np.ones(len(members))/len(members)
        opt = minimize(lambda w: np.mean((pred@w-truth)**2)+.0001*np.sum((w-uniform)**2),
                       uniform,method='SLSQP',bounds=[(0,1)]*len(members),
                       constraints=dict(type='eq',fun=lambda w:w.sum()-1),tol=1e-10)
        if not opt.success:
            raise RuntimeError(opt.message)
        weights.append(opt.x)
    pd.DataFrame(weights,index=YCOLS,columns=members).to_csv(t.path/'weights.csv')
    pred = (np.stack(eps,axis=-1)*np.array(weights)).sum(-1)
    return assess(t,ev,ev[YCOLS].to_numpy(),pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    args = parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        for seed in args.seeds:
            df,ids = tab_data(seed)
            sets = [df.iloc[i] for i in ids]
            digest = hashlib.sha256()
            for frame in sets:
                digest.update(pd.util.hash_pandas_object(frame).to_numpy().tobytes())
            jobs = [('LOSS_'+k,loss_trial,(k,)) for k in ('BCE','SEPARATE_TASKS','PCGRAD','ASYMMETRIC')]
            jobs += [('REG_QUANTILE_TREES',quantile,())]
            jobs += [('OOD_TABULAR_'+k,ood,(k,)) for k in ('IF','KNN')]
            jobs += [('TAB_HOLDOUT_'+k,blend,(k,)) for k in ('CORE','REALMLP','TABICLV2')
                     if k=='CORE' or (OUT/f'TAB_{k}_seed{seed}'/'predictions.npz').exists()]
            for name,fn,extra in jobs:
                t = Trial(name,name,seed,f'tab_dev_lots_{seed}',True,dict(source='campaign_extra.py'))
                result = t.path/'result.json'
                if result.exists() and json.loads(result.read_text()).get('status')=='completed':
                    continue
                t.meta['source_sha256'] = SHA
                t.meta['data_sha256'] = digest.hexdigest()
                try:
                    js(t.path/'split.json',dict(zip(['fit','early_stop','calibration','development_eval'],
                                                    [x.tolist() for x in ids])))
                    if not (t.path/'last.pt').exists():
                        t.progress(message='Fitting '+name)
                    res = fn(t,sets,seed,*extra)
                    notes = ['Synthetic lot-disjoint development only.']
                    if fn==blend:
                        notes.append('Calibration holdout blend, no TabM or OOF, exploratory only.')
                    if fn==ood:
                        notes.append('Process anomalies only. No dedicated style holdout. Rank scores are not probabilities.')
                    t.finish(res,limitations=notes,comparison_complete=False)
                except Exception as e:
                    t.fail(e)


if __name__=='__main__':
    main()
