"""Matched finite-pool synthetic optimization. No machine access."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/hypothesis_campaign'
if '--smac' in sys.argv:
    sys.path[:0]=[str(BASE/'smac_deps'),str(BASE/'opt_deps')]
import numpy as np


def smac_job(source):
    from ConfigSpace import ConfigurationSpace, Configuration
    from smac import Scenario, HyperparameterOptimizationFacade as HPO
    from smac.runhistory.dataclasses import TrialInfo,TrialValue
    with np.load(source) as d:
        X,values,seed=d['x'],d['values'],int(d['seed'])
    keys=[f'x{i}' for i in range(X.shape[1])]
    space=ConfigurationSpace(seed=seed,space={k:(0.,1.) for k in keys})
    scenario=Scenario(space,n_trials=24,seed=seed,deterministic=True,
                      output_directory=Path(source).parent/'smac')
    def objective(config,seed=0):
        raise RuntimeError('Only ask/tell is supported')
    initial=HPO.get_initial_design(scenario,n_configs=0,additional_configs=[Configuration(space,values=dict(zip(keys,x))) for x in X[:12]])
    optimizer=HPO(scenario,objective,initial_design=initial,overwrite=False,logging_level=False)
    selected=[]
    for i in range(24):
        trial=optimizer.ask()
        point=np.array([trial.config[k] for k in keys])
        distances=np.linalg.norm(X-point,axis=1)
        distances[selected]=np.inf
        index=int(distances.argmin())
        if i<12 and index>=12:
            raise ValueError('Unmatched SMAC initialization')
        selected.append(index)
        optimizer.tell(trial,TrialValue(cost=float(values[index])))
    Path(source).with_suffix('.json').write_text(json.dumps(selected))


if __name__=='__main__' and '--smac' in sys.argv:
    smac_job(sys.argv[-1])
    sys.exit(0)

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from campaign_tabular_telemetry import Trial, js
from campaign_causal_rl import NUMERIC, generate_stage1_v2, oracle_risk, temporal, OEMLimitValidator
from src.optimization.botorch_opt import BOProblem, _sobol
from src.tabular.scoring import TabularScorer


def smac(x,values,seed):
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        path=Path(tmp)/'input.npz'
        np.savez(path,x=x,values=values,seed=seed)
        subprocess.run([sys.executable,__file__,'--smac',str(path)],check=True,timeout=240)
        return json.loads(path.with_suffix('.json').read_text())


def gp_sample(x,y,query,rng):
    gp=GaussianProcessRegressor(Matern(length_scale=.35,nu=2.5),alpha=1e-5,
                                 normalize_y=True,optimizer=None).fit(x,y)
    mean,cov=gp.predict(query,return_cov=True)
    return mean+np.linalg.cholesky(cov+np.eye(len(query))*1e-8)@rng.normal(size=len(query))


def search(method,X,value,g,seed):
    # The first 12 points are identical. Methods can only query 12 more points.
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    selected=list(range(12))
    if method=='SMAC3':
        return smac(X,value+10*np.maximum(g,0),seed)
    if method=='SOBOL':
        return list(range(24))
    radius=.8
    for _ in range(6):
        pool=np.setdiff1d(np.arange(len(X)),selected)
        loss=value+10*np.maximum(g,0)
        best=selected[int(np.argmin(loss[selected]))]
        if method=='SCBO':
            local=pool[np.abs(X[pool]-X[best]).max(1)<=radius/2]
            if len(local)>=2:
                pool=local
            scores=gp_sample(X[selected],value[selected],X[pool],rng)
            con=gp_sample(X[selected],g[selected],X[pool],rng)
            ranking=np.lexsort((scores,np.maximum(con,0)))
        elif method=='SAASBO':
            from botorch.models.map_saas import get_map_saas_model
            from botorch.fit import fit_gpytorch_mll
            from gpytorch.mlls import ExactMarginalLogLikelihood
            y=loss[selected]
            train_y=torch.tensor((y-y.mean())/(y.std()+1e-9),dtype=torch.double)[:,None]
            model=get_map_saas_model(torch.tensor(X[selected],dtype=torch.double),train_y,tau=.1)
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood,model),
                             optimizer_kwargs={'options':{'maxiter':50}})
            with torch.no_grad():
                post=model.posterior(torch.tensor(X[pool],dtype=torch.double))
                ranking=np.argsort(post.rsample().flatten().numpy())
        else:
            ranking=np.argsort(gp_sample(X[selected],loss[selected],X[pool],rng))
        new=pool[ranking[:2]]
        radius=np.clip(radius*(1.5 if loss[new].min()<loss[best] else .75),.1,1.)
        selected.extend(new.tolist())
    return selected


def benchmark(seed,scorer):
    df,latent,meta=generate_stage1_v2(seed=seed,write=False)
    oem=OEMLimitValidator()
    dev=df.loc[~temporal(df)].dropna(subset=NUMERIC)
    dev=dev.loc[[oem.validate(r).is_valid for r in dev.to_dict('records')]].sample(10,random_state=seed)
    pending={}
    for kind in ('SOBOL','RAW','CALIBRATED_SURROGATE','SCBO','SAASBO','SMAC3'):
        t=Trial('BO_'+kind,kind,seed,'matched_simulated_pool',True,dict(budget=24,initial=12,n_contexts=10))
        t.meta['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if not t.done():
            pending[kind]=t
    if not pending:
        return
    for i,(_,row) in enumerate(dev.iterrows()):
        problem=BOProblem(row,scorer,oem)
        pool=_sobol(seed+i,256,problem.nm_opts)
        records=problem.rows(pool)
        valid=np.array([oem.validate(r).is_valid for r in records.to_dict('records')])
        records=records.loc[valid].reset_index(drop=True)
        X=pool[valid].copy()
        if len(X)<24:
            raise ValueError('Insufficient valid candidate pool')
        X[:,5]=(X[:,5]-X[:,5].min())/max(1,np.ptp(X[:,5]))
        scores=scorer.predict(records)
        cost=.1*np.mean(abs(X[:,:5]-problem.base_u),axis=1)
        actual=oracle_risk(records,latent,meta)+cost
        for kind,t in list(pending.items()):
            file=t.path/f'context_{i}.json'
            if file.exists():
                continue
            try:
                t.progress(message=f'Context {i+1}/10')
                raw=kind=='RAW'
                p=scores['prob_uncalibrated' if raw else 'prob']
                value=1-np.prod(1-p,axis=1)+cost
                slack=(p if raw else scores['prob_hi']).max(axis=1)-.15
                selected=search(kind,X,value,slack,seed+i)
                assert len(set(selected))==len(selected)==24 and set(selected[:12])==set(range(12))
                trace=[]
                for k in range(12,25):
                    indices=np.array(selected[:k])
                    feasible=indices[slack[indices]<=0]
                    j=int(feasible[value[feasible].argmin()]) if len(feasible) else None
                    trace.append(dict(budget=k,chosen=j,regret=None if j is None else float(actual[j]-actual.min())))
                js(file,dict(record=str(row.record_id),selected=selected,trace=trace))
            except Exception as exc:
                t.fail(exc)
                pending.pop(kind)
    for kind,t in pending.items():
        trace=pd.DataFrame([dict(context=i,**step) for i in range(10)
                            for step in json.loads((t.path/f'context_{i}.json').read_text())['trace']])
        trace.to_csv(t.path/'regret.csv',index=False)
        fig,ax=plt.subplots()
        ax.plot(trace.groupby('budget').regret.mean())
        ax.set(xlabel='Evaluations',ylabel='Mean simulator regret among feasible picks',title=kind)
        fig.savefig(t.path/'regret.png')
        plt.close(fig)
        end=trace[trace.budget==24]
        t.finish(dict(feasible_fraction=float(end.regret.notna().mean()),
                      mean_regret=float(end.regret.mean()) if end.regret.notna().any() else None),
                 comparison_complete=False,limitations=[
                    'Synthetic pool, fixed needle replacement, scalar risk plus adjustment cost. No deployment.',
                    'Finite-pool trust-region Thompson sampling and MAP SAAS variants. Six dimensions only.',
                    'SMAC suggestions mapped to nearest unused point. Controls use a penalized GP.',
                    'Cached scores hidden until query. Regret relative to best valid simulator row, including abstained options.'])


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--preflight' in sys.argv:
        x=np.random.default_rng(42).random((64,6))
        for kind in ('SCBO','SAASBO','SMAC3'):
            chosen=search(kind,x,x[:,0],x[:,1]-.5,11)
            assert len(set(chosen))==24 and set(chosen[:12])==set(range(12))
            print(kind,'ready')
    else:
        scorer=TabularScorer.from_disk('cpu')
        for seed in (101,202,303):
            benchmark(seed,scorer)
