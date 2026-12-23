"""Local variants on matched StitchingNet-Seg development folds. No remote code."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from timm.data import resolve_model_data_config
from campaign_pending_vision import Fold, DINO, local_weights, anomaly_report, RUNS, SPLIT, digest
from campaign_tabular_telemetry import Trial, js, checkpoint

JOBS=['AD_ANOMALYDINO','AD_EFFICIENTAD','AD_DINOV3_BANK','AD_DINOV3']
SOURCE=digest(Path(__file__))


def prerequisites():
    """Keep missing official reference integrations separate from runnable variants."""
    assets=RUNS.parent/'pending_weights'
    expected={
        'AD_ANOMALYDINO':['anomalydino/official_protocol.json'],
        'AD_EFFICIENTAD':['efficientad/pdn_small.safetensors','efficientad/penalty_images.json'],
        'AD_DINOV3':['ad_dinov3/backbone.safetensors','ad_dinov3/adapter_aacm.safetensors',
                     'ad_dinov3/config.json']}
    notes={'AD_ANOMALYDINO':'Need audited official preprocessing, PCA masking, layer and rotation protocol. Local kNN variant only.',
           'AD_EFFICIENTAD':'Need PDN teacher and independent natural images for penalty, plus reference architecture. Local DINO teacher variant only.',
           'AD_DINOV3':'Need authorized backbone, matching trained adapter/AACM, configuration and reviewed implementation. Generic DINOv3 is insufficient.'}
    return {job:dict(missing=[str(assets/f) for f in files if not (assets/f).is_file()],
                reason=notes[job],official_available=False) for job,files in expected.items()}


class Teacher(nn.Module):
    def __init__(self,v3=False):
        super().__init__()
        self.v3=v3
        if v3:
            from campaign_vision_external import load
            self.net=load('dino')
        else:
            self.net=timm.create_model(DINO,pretrained=False,dynamic_img_size=True)
            self.net.load_state_dict(load_file(str(local_weights(DINO))))
            self.net.reset_classifier(0)
        self.net.requires_grad_(False)
        cfg=resolve_model_data_config(self.net)
        for k in ['mean','std']:
            self.register_buffer(k,torch.tensor(cfg[k])[None,:,None,None])

    def forward(self,x):
        if self.v3:x=F.interpolate(x,size=(256,256),mode='bilinear',align_corners=False)
        z=self.net.forward_features((x-self.mean)/self.std)[:,self.net.num_prefix_tokens:]
        return z.transpose(1,2).reshape(len(x),384,16,16)


def student_pair():
    student=nn.Sequential(nn.Conv2d(3,64,5,2,2),nn.ReLU(),nn.AvgPool2d(2),
                          nn.Conv2d(64,128,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(16),
                          nn.Conv2d(128,256,3,padding=1),nn.ReLU(),nn.Conv2d(256,768,1))
    ae=nn.Sequential(nn.Conv2d(3,32,5,2,2),nn.ReLU(),nn.Conv2d(32,64,5,2,2),nn.ReLU(),
                     nn.Conv2d(64,128,5,2,2),nn.ReLU(),nn.AdaptiveAvgPool2d(4),
                     nn.Conv2d(128,32,3,padding=1),nn.ReLU(),nn.Upsample(size=16,mode='bilinear'),
                     nn.Conv2d(32,128,3,padding=1),nn.ReLU(),nn.Conv2d(128,384,1))
    return nn.ModuleList([student,ae]).cuda()


def train_student(t,encoder,fold,normal,valid):
    # Cache the fixed teacher response for normal images only.
    def tensors(ids):
        x=fold.images(ids).float()/255
        z=torch.cat([encoder(b) for b in x.split(32)])
        return x,z
    x,z=tensors(normal)
    vx,vz=tensors(valid)
    mu=z.mean((0,2,3),keepdim=True)
    sd=z.std((0,2,3),keepdim=True).clamp_min(1e-5)
    z=(z-mu)/sd
    vz=(vz-mu)/sd
    pair=student_pair()
    student,ae=pair
    opt=torch.optim.AdamW(pair.parameters(),lr=.0001)
    def losses(img,target):
        first,second=student(img).chunk(2,1)
        rec=ae(img)
        err=(first-target).square()
        cutoff=torch.quantile(err.detach(),.999)
        return err[err>=cutoff].mean()+F.mse_loss(rec,target)+F.mse_loss(second,rec.detach())
    start,best,wait=1,float('inf'),0
    last=t.path/'last.pt'
    state=t.restore(last,lambda stream:torch.load(stream,map_location='cpu',weights_only=True))
    if state:
        pair.load_state_dict(state['weights'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        start,best,wait,t.history=state['epoch']+1,state['best'],state['wait'],state['history']
    for epoch in range(start,101):
        if epoch>20 and wait>=15:break
        pair.train()
        values=[]
        for i in torch.randperm(len(x)).split(32):
            opt.zero_grad(set_to_none=True)
            loss=losses(x[i],z[i])
            if not torch.isfinite(loss):raise ValueError('Non-finite feature loss')
            loss.backward()
            opt.step()
            values.append(loss.item())
        pair.eval()
        with torch.no_grad():
            vl=sum(losses(a,b).item()*len(a) for a,b in zip(vx.split(32),vz.split(32)))/len(vx)
        t.progress(epoch=epoch,max_epochs=100,train_loss=float(np.mean(values)),val_loss=vl)
        if vl<best:
            best,wait=vl,0
            checkpoint(t.path/'best.pt',dict(weights=pair.state_dict(),mu=mu,sd=sd),torch.save)
        else:wait+=1
        state=dict(meta=t.meta,weights=pair.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                   best=best,wait=wait,rng=torch.get_rng_state(),history=t.history)
        checkpoint(last,state,torch.save)
        if epoch%10==0:checkpoint(t.path/f'epoch_{epoch}.pt',state,torch.save)
    pair.load_state_dict(torch.load(t.path/'best.pt',map_location='cuda',weights_only=True)['weights'])
    pair.eval()
    def predict(batch):
        a,b=student(batch).chunk(2,1)
        return torch.stack([(a-(encoder(batch)-mu)/sd).square().mean(1),(b-ae(batch)).square().mean(1)],1)
    with torch.no_grad():
        maps=torch.cat([predict(b) for b in vx.split(32)])
        scales=maps.transpose(0,1).flatten(1).quantile(.995,dim=1).clamp_min(1e-6)
        js(t.path/'scales.json',scales.tolist())
    return lambda batch: (predict(batch)/scales[None,:,None,None]).mean(1)


@torch.no_grad()
def bank_scorer(t,encoder,fold,normal):
    ids=np.random.default_rng(fold.seed).choice(normal,size=16,replace=False).tolist()
    js(t.path/'references.json',ids)
    refs=fold.images(ids).float()/255
    # Rotations preserve stitching textures. Background is retained for the whole cloth.
    vectors=torch.cat([encoder(torch.rot90(refs,k,(-2,-1))) for k in range(4)])
    bank=F.normalize(vectors.permute(0,2,3,1).reshape(-1,384),dim=1)
    checkpoint(t.path/'bank.pt',bank.cpu(),torch.save)
    def predict(batch):
        q=F.normalize(encoder(batch).permute(0,2,3,1).reshape(-1,384),dim=1)
        return torch.cat([(1-(b@bank.T).amax(1)).clamp_min(0) for b in q.split(1024)]).reshape(-1,16,16)
    return predict


def run(t,fold,encoder,job):
    train,val,ev=[fold.split[k] for k in ['train','validation','evaluation']]
    normal=[n for n in train if not fold.ann[n]]
    valid=[n for n in val if not fold.ann[n]]
    js(t.path/'split.json',fold.split)
    t.meta['data_sha256']=fold.signature
    t.progress(message='Preparing normal references')
    predict=(bank_scorer(t,encoder,fold,normal) if job in ['AD_ANOMALYDINO','AD_DINOV3_BANK']
             else train_student(t,encoder,fold,normal,valid))
    @torch.no_grad()
    def score(ids):
        chunks=[]
        seconds=0.
        for i in range(0,len(ids),32):
            if i%256==0:t.progress(message=f'Scoring {i}/{len(ids)}')
            x=fold.images(ids[i:i+32]).float()/255
            torch.cuda.synchronize()
            start=time.perf_counter()
            maps=predict(x)
            torch.cuda.synchronize()
            seconds+=time.perf_counter()-start
            chunks.append(maps.cpu().numpy())
        return np.concatenate(chunks),1000*seconds/len(ids)
    validation,_=score(val)
    evaluation,ms=score(ev)
    # Shared report bins [0,2]. Monotone transform limits saturation for squared residuals.
    if job=='AD_EFFICIENTAD':
        validation=2*validation/(1+validation)
        evaluation=2*evaluation/(1+evaluation)
    summary=anomaly_report(fold,t.path,validation,evaluation)
    with np.load(t.path/'anomaly_scores.npz') as archive:
        y=archive['y'].astype(bool)
        threshold=float(np.quantile(archive['val_score'][fold.targets(val)==0],.95,method='higher'))
        positive=archive['score']>threshold
    cut=float(np.quantile(validation[fold.targets(val)==0],.995))
    regions=[cv2.connectedComponents((a>cut).astype('uint8'))[0]-1 for a in evaluation[~y]]
    pd.DataFrame(dict(image=ev,defect=fold.targets(ev),alarm=positive)).groupby('defect').alarm.agg(['size','mean']).to_csv(t.path/'by_defect.csv')
    return dict(**summary,ms_per_image_batched=ms,validation_threshold=threshold,
                recall=float(positive[y].mean()),false_positive_rate=float(positive[~y].mean()),
                mean_regions_per_normal=float(np.mean(regions)),region_threshold=cut)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    p.add_argument('--jobs',choices=JOBS,nargs='+',default=JOBS)
    args=p.parse_args()
    checks=prerequisites()
    print(json.dumps(checks,indent=2),flush=True)
    encoder=Teacher().cuda().eval()
    sha=digest(local_weights(DINO))
    if 'AD_DINOV3_BANK' in args.jobs:
        from campaign_vision_external import WEIGHTS
        v3=Teacher(v3=True).cuda().eval()
        sha3=digest(WEIGHTS/'dino/model.safetensors')
        checks['AD_DINOV3_BANK']=dict(official_available=False,reason='Frozen DINOv3 patch bank only. No domain adapter or AACM.')
    for seed in args.seeds:
        fold=Fold(seed)
        if args.preflight:
            with torch.no_grad():
                x=fold.images(fold.split['validation'][:2]).float()/255
                assert encoder(x).shape==(2,384,16,16)
                if 'AD_DINOV3_BANK' in args.jobs:assert v3(x).shape==(2,384,16,16)
                student,ae=student_pair()
                assert student(x).shape==(2,768,16,16) and ae(x).shape==(2,384,16,16)
            print('Local variants ready',seed,flush=True)
            continue
        for job in args.jobs:
            variant={'AD_EFFICIENTAD':'DINO teacher student AE variant',
                     'AD_DINOV3_BANK':'DINOv3-S rotated 16-shot kNN variant',
                     'AD_ANOMALYDINO':'DINOv2-S rotated 16-shot kNN variant',
                     'AD_DINOV3':'AD-DINOv3'}[job]
            key=job if job in ['AD_DINOV3','AD_DINOV3_BANK'] else job+'_LOCAL'
            t=Trial(key,variant,seed,SPLIT,False,dict(source=SOURCE,teacher_sha=sha3 if job=='AD_DINOV3_BANK' else sha))
            if t.done():continue
            t.meta.update(source_sha256=SOURCE,requested_hypothesis=job,official_reference=checks[job])
            if job=='AD_DINOV3':
                for fn in ['result.json','progress.json']:
                    js(t.path/fn,dict(t.meta,status='blocked',blocker=checks[job]['reason'],finished=time.time()))
                continue
            torch.manual_seed(seed)
            try:
                result=run(t,fold,v3 if job=='AD_DINOV3_BANK' else encoder,job)
                t.finish(result,comparison_complete=False,limitations=[checks[job]['reason'],
                    'Development fabrics only. Pixel AP binned. Region counts on 16x16 grids. Batched latency excludes I/O.'])
            except Exception as exc:t.fail(exc)


if __name__=='__main__':
    main()
