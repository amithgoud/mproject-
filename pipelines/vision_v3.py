"""Real seam development runs. Start with p0_terminal.py vision_v3."""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from p0_common import BASE, ROOT, progress, write_json

RUNS = ROOT / 'artifacts/hypothesis_campaign/runs'
SEEDS = (11, 22, 33)
BATCH = 64
EPOCHS = 8


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
    temp = path.with_suffix('.tmp')
    torch.save(obj, temp)
    temp.replace(path)


def labels(ids, classes):
    return np.array([classes.index(x.split('/')[1]) for x in ids])


class InspectionNet(nn.Module):
    def __init__(self, kind):
        super().__init__()
        import timm
        from safetensors.torch import load_file
        self.kind = kind
        if kind == 'dino2':
            cfg = read(RUNS/'VIS_FROZEN_DINOV2_seed11/encoder.json')
            self.net = timm.create_model(cfg['encoder'], pretrained=False, dynamic_img_size=True)
            self.net.load_state_dict(load_file(cfg['weights']))
            self.net.reset_classifier(0)
        else:
            self.net = timm.create_model('vit_small_patch16_dinov3.lvd1689m', pretrained=False, num_classes=0)
            self.net.load_state_dict(load_file(str(ROOT/'artifacts/external_vision/dino/model.safetensors')))
        dim = self.net.num_features
        self.head = nn.Sequential(nn.LayerNorm(dim*2), nn.Dropout(.15), nn.Linear(dim*2,8))
        self.mask = nn.Linear(dim,1) if kind=='dino3' else None
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,x):
        if self.kind=='dino3':
            x=F.interpolate(x,size=(256,256),mode='bilinear',align_corners=False)
        z=self.net.forward_features((x-self.mean)/self.std)
        patches=z[:,self.net.num_prefix_tokens:]
        features=torch.cat([z[:,0],patches.mean(1)],1)
        mask=None if self.mask is None else self.mask(patches).squeeze(-1)
        return self.head(features),mask,features


def augment(x, mask):
    # Flip the image and its patch labels together.
    flip=torch.rand(len(x),1,1,1,device=x.device)<.5
    x=torch.where(flip,x.flip(-1),x)
    mask=torch.where(flip[:,0],mask.flip(-1),mask)
    channel=torch.rand(len(x),3,1,1,device=x.device)*.30+.85
    contrast=torch.rand(len(x),1,1,1,device=x.device)*.4+.8
    gray=torch.rand(len(x),1,1,1,device=x.device)<.15
    x=torch.where(gray,x.mean(1,keepdim=True),x)
    return (((x-.5)*contrast+.5)*channel).clamp(0,1),mask


@torch.inference_mode()
def predict(net,images,flip=False):
    net.eval()
    probs,features=[],[]
    for batch in images.split(BATCH):
        x=batch.float()/255
        if flip:
            x=x.flip(-1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,_,emb=net(x)
        probs.append(pred.float().softmax(1))
        features.append(emb.float())
    return torch.cat(probs).cpu().numpy(),torch.cat(features).cpu().numpy()


def fit(kind,seed):
    from campaign_pending_vision import Fold
    path=BASE/f'{kind}_{seed}'
    path.mkdir(exist_ok=True)
    if (path/'finished.json').exists():
        progress(kind, EPOCHS, EPOCHS, f'Fold {seed} already complete')
        return
    torch.manual_seed(seed)
    progress(kind,0,EPOCHS,f'Fold {seed} | verifying dataset and local weights')
    net=InspectionNet(kind).cuda()
    fold=Fold(seed)
    assert fold.split==read(RUNS/f'VIS_DINOV3_CLASSIFIER_seed{seed}/split.json')
    classes=read(BASE.parent/f'vision_v2/labels{seed}.json')
    train,val,ev=[fold.split[s] for s in ('train','validation','evaluation')]
    assert len(set(x[0] for x in train+val+ev))==sum(len(set(x[0] for x in g)) for g in (train,val,ev))
    def cache(ids):
        return torch.cat([fold.images(ids[i:i+256]) for i in range(0,len(ids),256)])
    x=cache(train)
    vx=cache(val)
    mask=torch.zeros(len(x),16,16,device='cuda')
    if kind=='dino3':
        mask=F.max_pool2d(torch.tensor(fold.masks(train),device='cuda').float().unsqueeze(1),14)[:,0]
    y=torch.tensor(labels(train,classes),device='cuda',dtype=torch.long)
    vy=labels(val,classes)
    model_lr=2e-5 if kind=='dino2' else 1e-5
    params=[p for n,p in net.named_parameters() if not n.startswith('net.')]
    opt=torch.optim.AdamW([dict(params=net.net.parameters(),lr=model_lr),dict(params=params,lr=.001)],weight_decay=.03)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=1e-6)
    history=[]
    best=-1
    cfg=dict(kind=kind,seed=seed,classes=classes,signature=fold.signature,epochs=EPOCHS,batch=BATCH,lr=model_lr)
    write_json(path/'settings.json',cfg)
    if (path/'last.pt').exists():
        state=torch.load(path/'last.pt',map_location='cpu',weights_only=True)
        assert state['cfg']==cfg
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        history,best=state['history'],state['best']
        torch.set_rng_state(state['rng'])
        torch.cuda.set_rng_state(state['gpu'])
        del state
    for epoch in range(len(history)+1,EPOCHS+1):
        net.train()
        order=torch.randperm(len(y),device='cuda').split(BATCH)
        loss_sum=correct=seen=0
        start=time.time()
        for step,idx in enumerate(order,1):
            batch,target=augment(x[idx].float()/255,mask[idx])
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,pixels,_=net(batch)
                loss=F.cross_entropy(logits,y[idx],label_smoothing=.04)
                if pixels is not None:
                    loss=loss+.25*F.binary_cross_entropy_with_logits(pixels,target.flatten(1),pos_weight=target.new_tensor(4.))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            seen+=len(idx)
            loss_sum+=loss.item()*len(idx)
            correct+=(logits.argmax(1)==y[idx]).sum().item()
            if step==1 or step%20==0:
                progress(kind.upper()+' | full fine-tune',epoch,EPOCHS,
                         f'Fold {seed} | epoch {epoch}/{EPOCHS} | batch {step}/{len(order)} | AdamW + BF16',
                         loss=loss_sum/seen,train_accuracy=correct/seen,backbone_lr=opt.param_groups[0]['lr'],
                         batch_size=BATCH,rows=len(x),GPU=torch.cuda.get_device_name(),best_val=max(0,best))
        p,_=predict(net,vx)
        acc=float((p.argmax(1)==vy).mean())
        record=dict(epoch=epoch,loss=loss_sum/seen,train_accuracy=correct/seen,val_accuracy=acc,
                    val_loss=float(-np.log(p[np.arange(len(vy)),vy].clip(1e-9)).mean()),
                    lr=opt.param_groups[0]['lr'],seconds=time.time()-start)
        history.append(record)
        if acc>best:
            best=acc
            save(path/'best.pt',net.state_dict())
        schedule.step()
        save(path/'last.pt',dict(cfg=cfg,model=net.state_dict(),optimizer=opt.state_dict(),
             schedule=schedule.state_dict(),history=history,best=best,rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
        pd.DataFrame(history).to_csv(path/'epochs.csv',index=False)
        progress(kind.upper(),epoch,EPOCHS,f'Fold {seed} | epoch {epoch} checkpoint saved',**record)
    net.load_state_dict(torch.load(path/'best.pt',map_location='cpu',weights_only=True))
    for part,ids,images in [('train',train,x),('validation',val,vx),('evaluation',ev,cache(ev))]:
        p,z=predict(net,images)
        flipped,zf=predict(net,images,True)
        np.savez(path/f'{part}.npz',ids=ids,y=labels(ids,classes),p=p,tta=(p+flipped)/2,emb=(z+zf)/2)
    if fold.archive:
        fold.archive.close()
    write_json(path/'finished.json',dict(best_val=best,best_epoch=1+int(np.argmax([r['val_accuracy'] for r in history]))))
    progress(kind,EPOCHS,EPOCHS,f'Fold {seed} | predictions saved',best_val=best)


if __name__=='__main__':
    torch.set_num_threads(3)
    if sys.argv[1]=='compare':
        from vision_v3_compare import main
        main()
    else:
        assert sys.argv[1] in ('dino2','dino3')
        for seed in SEEDS:
            fit(sys.argv[1],seed)
            torch.cuda.empty_cache()
