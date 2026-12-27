"""Development experiments only. Launch via p0_terminal.py vision_v2."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
from p0_common import ROOT, BASE, progress, write_json
sys.path.insert(0,str(ROOT))
RUNS=ROOT/'artifacts/hypothesis_campaign/runs'
DATA=ROOT/'data/raw/vision/stitchingnet_seg/dataset'
SEEDS=(11,22,33)


def split_at(folder):
    return json.loads((folder/'split.json').read_text())


def sample(ids,n=24):
    rng=np.random.default_rng(42)
    return [s for _,g in pd.Series(ids).groupby(lambda i:ids[i].split('/')[0]+'/'+ids[i].split('/')[1])
            for s in rng.choice(g.values,min(n,len(g)),replace=False)]


def binary(y,flag):
    y=np.asarray(y,dtype=bool)
    flag=np.asarray(flag,dtype=bool)
    return dict(recall=flag[y].mean(),fpr=flag[~y].mean(),misses=int((~flag & y).sum()),
                false_alarms=int((flag & ~y).sum()),positive=int(y.sum()),normal=int((~y).sum()))


def report(name,rows,columns):
    frame=pd.DataFrame(rows)
    frame.to_csv(BASE/f'{name}_folds.csv',index=False)
    summary=frame.groupby('method')[columns].mean()
    summary.to_csv(BASE/f'{name}_summary.csv')
    ax=summary.plot.barh(figsize=(10,6),xlim=(0,1),color=['#198577','#d97e36','#385ea6','#b95271'])
    ax.set_xlabel('Mean across development folds')
    plt.tight_layout()
    plt.savefig(BASE/f'{name}.png')
    plt.close()


def detector():
    from ultralytics import YOLO
    rows=[]
    for seed in SEEDS:
        folder=RUNS/f'DATA_REAL_VISION_yolo11s_seed{seed}'
        ids=sample(split_at(folder)['evaluation'])
        imgs=[Image.open(DATA/s).convert('RGB') for s in ids]
        y=np.array(['/0. Normal/' not in s for s in ids])
        for tag,path in [('demo',ROOT/'artifacts/checkpoints/yolo11s_seam/weights/best.pt'),('real',folder/'best.pt')]:
            model=YOLO(str(path))
            for mode,size in [('old',256),('rgb',256),('rgb',384),('rgb',640),('rgb',1024),('center75',256)]:
                name=f'{tag}_{mode}_{size}'
                out=BASE/f'{name}_{seed}.npz'
                if not out.exists():
                    scores=[]
                    for i in range(0,len(imgs),16):
                        batch=imgs[i:i+16]
                        if mode=='old':
                            batch=[np.asarray(img) for img in batch]
                        elif mode=='center75':
                            batch=[im.crop((im.width//8,im.height//8,7*im.width//8,7*im.height//8)) for im in batch]
                        preds=model.predict(batch,imgsz=size,conf=.15,verbose=False,device=0 if torch.cuda.is_available() else 'cpu')
                        for pred in preds:
                            scores.append(max([float(b.conf.item()) for b in pred.boxes
                                               if 'normal' not in str(pred.names[int(b.cls.item())]).lower()]+[0.]))
                        if i%96==0 or len(scores)==len(ids):
                            progress('YOLO11s / '+name,len(scores),len(ids),f'Fabric fold {seed} | inference',resolution=size,batch=16,confidence=.15)
                    np.savez_compressed(out,ids=ids,y=y,scores=scores)
                saved=np.load(out)
                assert np.array_equal(saved['ids'],ids)
                rows.append(dict(seed=seed,method=name,**binary(y,saved['scores']>0)))
                pd.DataFrame(rows).to_csv(BASE/'detector_folds.csv',index=False)
    report('detector',rows,['recall','fpr'])
    progress('YOLO11s',36,36,'Paired image-level results saved')


def anomaly():
    from src.vision.surface_uad import DinomalyDetector
    from src.vision.preprocessing import build_vision_eval_transform
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=DinomalyDetector(pretrained=False)
    model.load_state_dict(torch.load(ROOT/'artifacts/checkpoints/dinomaly_uad.pt',map_location='cpu',weights_only=True))
    model.to(device).eval()
    transform=build_vision_eval_transform(392)
    rows=[]
    for seed in SEEDS:
        parts=split_at(RUNS/f'VIS_DINOV3_CLASSIFIER_seed{seed}')
        cal=[s for s in parts['validation'] if '/0. Normal/' in s]
        ev=parts['evaluation']
        assert not set(cal).intersection(ev) and len(cal)>=20
        ids=cal+ev
        scores=[]
        with torch.no_grad():
            for i in range(0,len(ids),24):
                x=torch.stack([transform(Image.open(DATA/s).convert('RGB')) for s in ids[i:i+24]])
                scores.extend(model.compute_loss_and_maps(x.to(device))[1].cpu().tolist())
                if i%120==0:
                    progress('Dinomaly / DINOv2-S',len(scores),len(ids),f'Fold {seed} | calibration and evaluation',calibration_normals=len(cal),device=device)
        np.savez(BASE/f'dinomaly_{seed}.npz',ids=ids,scores=scores,ncal=len(cal))
        y=np.array(['/0. Normal/' not in s for s in ev])
        for rate in [.01,.05,.1]:
            rank=int(np.ceil((1-rate)*(len(cal)+1)))
            threshold=np.sort(scores[:len(cal)])[rank-1] if rank<=len(cal) else np.inf
            rows.append(dict(seed=seed,method=f'alpha {rate}',threshold=threshold,
                             **binary(y,np.array(scores[len(cal):])>threshold)))
    report('anomaly',rows,['recall','fpr'])
    progress('Dinomaly',3,3,'Threshold diagnostics saved')


def features(folder,part,n,version):
    blocks=[]
    for i in range(0,n,128):
        if version==2:
            blocks.append(np.load(folder/f'{part}_{i}.npy'))
        else:
            blocks.append(torch.load(folder/f'{part}_{i}.pt',weights_only=True,map_location='cpu').numpy())
    result=np.concatenate(blocks).astype('float32')
    assert len(result)==n and np.isfinite(result).all()
    return result


def heads():
    rows=[]
    curves=[]
    torch.set_num_threads(3)
    for seed in SEEDS:
        folders=[RUNS/f'VIS_FROZEN_DINOV2_seed{seed}',RUNS/f'VIS_DINOV3_CLASSIFIER_seed{seed}']
        parts=split_at(folders[0])
        assert parts==split_at(folders[1])
        train,ev=parts['train'],parts['evaluation']
        classes=sorted(set(s.split('/')[1] for s in train))
        assert classes[0]=='0. Normal' and len(classes)==8
        def labels(ids):
            return np.array([classes.index(s.split('/')[1]) for s in ids])
        y,z=labels(train),labels(ev)
        tg,eg=[np.array([s[0] for s in ids]) for ids in (train,ev)]
        assert not set(tg)&set(eg)
        pools={g:np.load(BASE.parent/f'p0/vision/{seed}_{g}.npz') for g in np.unique(eg)}
        q=np.concatenate([p['query'] for p in pools.values()])
        for p in pools.values():
            assert np.array_equal(p['ids'],ev) and not np.intersect1d(p['support'],q).size
        write_json(BASE/f'labels{seed}.json',classes)
        vectors=[]
        for version,folder in enumerate(folders,2):
            a=features(folder,'train',len(train),version)
            b=features(folder,'evaluation',len(ev),version)
            for g in np.unique(tg):
                a[tg==g]-=a[(tg==g)&(y==0)].mean(0)
            for g,p in pools.items():
                idx=p['support'][0,:25]
                assert (z[idx]==0).all()
                b[eg==g]-=b[idx].mean(0)
            scale=a.std(0).clip(1e-5)
            vectors.append((a/scale,b[q]/scale,scale))
        predictions={}
        for name,indices in [('DINOv2',[0]),('DINOv3',[1]),('concat',[0,1])]:
            torch.manual_seed(seed)
            x,t=[torch.from_numpy(np.hstack([vectors[i][j] for i in indices])) for j in (0,1)]
            target=torch.tensor(y,dtype=torch.long)
            net=nn.Sequential(nn.Linear(x.size(1),128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,8))
            opt=torch.optim.AdamW(net.parameters(),lr=.001)
            lossfn=nn.CrossEntropyLoss(label_smoothing=.05)
            path=BASE/f'{seed}_{name}'
            path.mkdir(exist_ok=True)
            np.save(path/'scale.npy',np.hstack([vectors[i][2] for i in indices]))
            for epoch in range(1,31):
                net.train()
                total=correct=0
                for idx in torch.randperm(len(y)).split(128):
                    pred=net(x[idx])
                    loss=lossfn(pred,target[idx])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    total+=loss.item()*len(idx)
                    correct+=(pred.argmax(1)==target[idx]).sum().item()
                curves.append(dict(seed=seed,method=name,epoch=epoch,loss=total/len(y),train_accuracy=correct/len(y)))
                state=dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,rng=torch.get_rng_state())
                torch.save(state,path/'temp.pt')
                (path/'temp.pt').replace(path/'last.pt')
                if epoch%10==0:
                    torch.save(state,path/f'epoch{epoch}.pt')
                pd.DataFrame(curves).to_csv(BASE/'epochs.csv',index=False)
                progress(name+' / 128-unit head',epoch,30,f'Epoch {epoch} | fold {seed} | frozen features | AdamW',
                         train_loss=total/len(y),train_accuracy=correct/len(y),lr=.001,batch=128,rows=len(y),checkpoint='last.pt')
            net.eval()
            predictions[name]=net(t).softmax(1).detach().numpy()
        predictions['mean']=(predictions['DINOv2']+predictions['DINOv3'])/2
        np.savez_compressed(BASE/f'predictions{seed}.npz',ids=np.array(ev)[q],y=z[q],**predictions)
        for name,prob in predictions.items():
            pred=prob.argmax(1)
            for g in pools:
                mask=eg[q]==g
                a,b=z[q][mask],pred[mask]
                rows.append(dict(seed=seed,fabric=g,method=name,accuracy=accuracy_score(a,b),
                      macro_f1=f1_score(a,b,average='macro'),**binary(a>0,b>0)))
    report('heads',rows,['accuracy','macro_f1','recall','fpr'])
    pd.DataFrame(curves).groupby(['epoch','method']).loss.mean().unstack().plot()
    plt.ylabel('Training loss')
    plt.tight_layout()
    plt.savefig(BASE/'learning.png')
    progress('DINO heads',9,9,'Predictions and plots saved')


@torch.no_grad()
def repeat():
    rows=[]
    torch.set_num_threads(3)
    for seed in SEEDS:
        folders=[RUNS/f'VIS_FROZEN_DINOV2_seed{seed}',RUNS/f'VIS_DINOV3_CLASSIFIER_seed{seed}']
        ev=split_at(folders[0])['evaluation']
        saved=np.load(BASE/f'predictions{seed}.npz')
        classes=json.loads((BASE/f'labels{seed}.json').read_text())
        z=np.array([classes.index(s.split('/')[1]) for s in ev])
        vectors=[features(f,'evaluation',len(ev),v) for v,f in enumerate(folders,2)]
        models={}
        for name in ['DINOv2','DINOv3','concat']:
            path=BASE/f'{seed}_{name}'
            scale=np.load(path/'scale.npy')
            net=nn.Sequential(nn.Linear(len(scale),128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,8))
            net.load_state_dict(torch.load(path/'last.pt',weights_only=True,map_location='cpu')['model'])
            models[name]=(net.eval(),scale)
        for g in sorted(set(s[0] for s in ev)):
            pool=np.load(BASE.parent/f'p0/vision/{seed}_{g}.npz')
            q=pool['query']
            assert np.array_equal(pool['ids'],ev) and not np.intersect1d(pool['support'],q).size
            actual=z[q]
            for rep,draw in enumerate(pool['support']):
                assert (z[draw]==0).all()
                x=[a[q]-a[draw[:25]].mean(0) for a in vectors]
                pred={}
                for (name,(model,scale)),matrix in zip(models.items(),[*x,np.hstack(x)]):
                    pred[name]=model(torch.from_numpy(matrix/scale)).softmax(1).numpy()
                pred['mean']=(pred['DINOv2']+pred['DINOv3'])/2
                for name,p in pred.items():
                    if rep==0:
                        assert np.allclose(saved[name][np.char.startswith(saved['ids'],g)],p,atol=1e-5)
                    b=p.argmax(1)
                    rows.append(dict(seed=seed,fabric=g,method=name,draw=rep,accuracy=(actual==b).mean(),
                                     macro_f1=f1_score(actual,b,average='macro'),**binary(actual>0,b>0)))
                if (rep+1)%10==0:
                    progress('DINO verification',rep+1,30,f'Fabric {g} | paired support draws',query=len(q))
            pd.DataFrame(rows).to_csv(BASE/'repeat_folds.csv',index=False)
    report('repeat',rows,['accuracy','macro_f1','recall','fpr'])


def rf():
    import os
    os.environ['USE_HUB_KERNELS']='NO'
    from campaign_vision_external import Fold, run
    torch.set_num_threads(4)
    for seed in SEEDS:
        fold=Fold(seed)
        try:
            for key in ('rf','wbf'):
                if not run(key,fold):
                    raise RuntimeError(f'{key} fold {seed} failed. See worker traceback.')
                torch.cuda.empty_cache()
        finally:
            if fold.archive:
                fold.archive.close()
    progress('RF-DETR + YOLO',3,3,'Detector and fusion reports complete')


if __name__=='__main__':
    globals()[sys.argv[1]]()
