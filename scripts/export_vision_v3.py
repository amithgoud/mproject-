"""Validate the finished training queue and export aggregate results only."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'artifacts/vision_v3'
target=ROOT/'docs/vision_v3'


def main():
    epochs=[]
    fits=[]
    for model in ('dino2','dino3'):
        for seed in (11,22,33):
            folder=source/f'{model}_{seed}'
            history=pd.read_csv(folder/'epochs.csv')
            checkpoint=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
            best=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
            assert best.keys()==checkpoint['model'].keys() and checkpoint['optimizer']['state']
            assert all(torch.isfinite(v).all() for v in best.values())
            settings=checkpoint['cfg']
            assert settings['kind']==model and settings['seed']==seed
            assert settings['epochs']==len(checkpoint['history'])==len(history)
            chosen=json.loads((folder/'finished.json').read_text())
            assert np.isclose(chosen['best_val'],history.val_accuracy.max())
            assert chosen['best_epoch']==history.val_accuracy.idxmax()+1
            fits.append(dict(model=model,seed=seed,**chosen))
            epochs.append(history.assign(model=model,seed=seed))
            del best,checkpoint
    summary=pd.read_csv(source/'summary.csv').set_index('method')
    draws=pd.read_csv(source/'draws.csv')
    assert len(draws)==180*len(summary)
    assert not draws.duplicated(['method','fabric','draw']).any()
    assert np.allclose(draws.groupby('method')[summary.columns].mean().loc[summary.index],summary)
    assert np.allclose(draws.groupby(['draw','method'])[['normal','positive']].sum(),[446,3643])
    counts=pd.read_csv(source/'counts.csv').set_index('method')
    assert (counts.positive==3643).all() and (counts.normal==446).all()
    assert np.isclose(summary.at['baseline','accuracy'],.5916790716068212)
    target.mkdir(exist_ok=True)
    pd.concat(epochs).to_csv(target/'epochs.csv',index=False)
    pd.DataFrame(fits).to_csv(target/'checkpoints.csv',index=False)
    pd.DataFrame([dict(seed=s,**json.loads((source/f'weights{s}.json').read_text())) for s in (11,22,33)]).to_csv(target/'weights.csv',index=False)
    for filename in ['summary.csv','counts.csv','classes.csv','by_fabric.csv','draws.csv','results.png','epochs.png']:
        shutil.copyfile(source/filename,target/filename)
    print(summary.round(5).to_string())


if __name__=='__main__':
    main()
