"""Synthetic intervention comparisons with sealed person-specific simulator outcomes."""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from campaign_causal_rl import (ACTIONS, NUMERIC, OEMLimitValidator, generate_stage1_v2,
                                oracle_risk, temporal, cluster_ci)
from campaign_tabular_telemetry import Trial, js
from src.tabular.scoring import TabularScorer


def risk(p):
    return 1-np.prod(1-p,axis=-1)


def proposals(df, oem):
    variants=[]
    valid=[]
    original=df.to_dict('records')
    for _,col,delta in ACTIONS:
        v=df.copy()
        if col:
            v[col]=0.0 if delta is None else v[col]+delta
        variants.append(v)
        valid.append([oem.validate(a,b).is_valid for a,b in zip(v.to_dict('records'),original)])
    return pd.concat(variants,ignore_index=True),np.asarray(valid).T


def choose(values,valid):
    if not valid[:,0].all():
        raise ValueError('Invalid baseline')
    return np.where(valid,values,np.inf).argmin(1)


def experiment(seed,scorer):
    oem=OEMLimitValidator()
    df,latent,meta=generate_stage1_v2(seed=seed,write=False)
    train=temporal(df)
    complete=df.loc[~train].dropna(subset=NUMERIC)
    keep=[oem.validate(r).is_valid for r in complete.to_dict('records')]
    cases=complete.loc[keep].sample(n=128,random_state=seed).reset_index(drop=True)
    edits,ok=proposals(cases,oem)
    cost=np.full(len(ACTIONS),.01)
    cost[0]=0
    pred=scorer.predict(edits)
    scores=risk(pred['prob']).reshape(len(ACTIONS),-1).T
    base=choose(scores+cost,ok)
    components=np.stack([risk(x).reshape(len(ACTIONS),-1).T for x in pred['component_probs'].values()])
    robust=choose((components-components[:,:,[0]]).max(0)+cost,ok)
    # Each simulated draw holds exogenous factors fixed across all actions.
    # Use independent training-world latent samples, never the target case sidecar.
    pool=latent[latent.record_id.isin(df.loc[train,'record_id'])]
    draws=[]
    for draw in range(64):
        boot=pool.sample(len(cases),replace=True,random_state=1000*seed+draw).reset_index(drop=True)
        boot['record_id']=cases.record_id
        draws.append(oracle_risk(edits,boot,meta).reshape(len(ACTIONS),-1).T)
    draws=np.stack(draws)
    scm=choose(draws.mean(0)+cost,ok)
    good=(draws+cost<draws[:,:,[0]]).mean(0)
    eligible=ok & (good>=.9)
    eligible[:,0]=True
    conservative=choose(draws.mean(0)+cost,eligible)
    truth=oracle_risk(edits,latent,meta).reshape(len(ACTIONS),-1).T
    ix=np.arange(len(cases))
    for kind,action in [('SCM',scm),('PROBABILISTIC',conservative),('MODEL_ROBUST',robust)]:
        trial=Trial('RECOURSE_'+kind,kind,seed,'fresh_simulated_lot_holdout',True,
                    dict(draws=64,threshold=.9,penalty=.01,n_actions=len(ACTIONS)))
        if trial.done():
            continue
        trial.meta['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        trial.progress(message='Scoring matched interventions')
        assert ok[ix,action].all()
        net=truth[ix,base]+cost[base]-truth[ix,action]-cost[action]
        low,high=cluster_ci(net,cases.lot_id.to_numpy(),seed)
        results=pd.DataFrame(dict(record=cases.record_id,lot=cases.lot_id,action=action,
                                  predictive_action=base,net_benefit_vs_predictive=net,
                                  no_change_risk=truth[:,0],selected_risk=truth[ix,action],
                                  improvement_frequency=good[ix,action]))
        results.to_csv(trial.path/'outcomes.csv',index=False)
        np.savez_compressed(trial.path/'policy.npz',action=action,baseline=base,valid=ok,
                            names=[a[0] for a in ACTIONS],scenario_cost=cost)
        fig,ax=plt.subplots()
        ax.hist(net,bins=20)
        ax.set(xlabel='Net benefit vs predictive choice',ylabel='Synthetic contexts',title=kind)
        fig.savefig(trial.path/'benefit.png')
        plt.close(fig)
        trial.finish(dict(net_benefit=float(net.mean()),lot_ci=[low,high],n=len(net),
                          fraction_edited=float((action!=0).mean()),invalid_actions=0),
                     comparison_complete=False,limitations=[
                         'Simulator only. Single changes with illustrative cost. Same predictive scorer across worlds.',
                         'SCM uses known synthetic equations and marginal latent resampling, not identified real effects.'])


if __name__=='__main__':
    torch.set_num_threads(3)
    scorer=TabularScorer.from_disk('cpu')
    for seed in (101,202,303):
        experiment(seed,scorer)
