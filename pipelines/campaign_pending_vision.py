"""Serial real vision extensions. Development fabrics only. All models local."""
import argparse
import hashlib
import io
import json
import pickle
from pathlib import Path
import time
import traceback
import zipfile

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from campaign_detector import RUNS, SPLIT, get_split, digest
from campaign_vision import data, audit_dir, write

DINO = 'vit_small_patch14_dinov2.lvd142m'
MOBILE = 'mobilenetv3_large_100.ra_in1k'
MODES = {'anomaly':['AD_DSSIM_LOCAL','DATA_DRAEM_AUG_RECT','AD_DRAEM_LOCAL'],
         'transfer':['VIS_FROZEN_MOBILENET','VIS_FROZEN_DINOV2','AD_DINOV2_BANK'],
         'ensemble':['VIS_WBF_YOLO_PAIR','AD_KNOWN_UNKNOWN_FUSION']}
LIMITS = ['Development fabrics only. Seeds rotate fabrics. Near duplicates may remain.']


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def local_weights(model):
    root = Path.home()/'.cache/huggingface/hub'/('models--timm--'+model)
    paths = sorted(root.glob('snapshots/*/model.safetensors'))
    if len(paths)!=1:
        raise FileNotFoundError(f'Expected one exact cached checkpoint for {model}')
    return paths[0]


def save(path,obj):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def mask_index():
    index = {}
    for source in ('train','val'):
        coco = read(data/f'coco_annotations/coco_{source}.json')
        names = {r['id']:r['file_name'] for r in coco['images']}
        index.update({n:[] for n in names.values()})
        for a in coco['annotations']:
            index[names[a['image_id']]].append(a)
    return index


class Fold:
    def __init__(self,seed):
        self.seed = seed
        self.split = get_split(seed)
        self.ann = mask_index()
        self.records = {r['name']:r for r in read(audit_dir/'images.json')}
        self.archive = None
        self.signature = hashlib.sha256(json.dumps(self.split,sort_keys=True).encode()).hexdigest()

    def images(self,ids):
        if self.archive is None:
            self.archive = zipfile.ZipFile(io.BytesIO((data/'StitchingNet-Seg.zip').read_bytes()))
        batch = []
        for n in ids:
            img = cv2.imdecode(np.frombuffer(self.archive.read('dataset/'+n),np.uint8),1)
            if hashlib.sha256(img.tobytes()).hexdigest()!=self.records[n]['sha']:
                raise ValueError('Corrupted image '+n)
            batch.append(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
        return torch.from_numpy(np.stack(batch)).cuda().permute(0,3,1,2)

    def targets(self,ids):
        return np.array([self.records[n]['y'] for n in ids])

    def masks(self,ids):
        masks = np.zeros((len(ids),224,224),np.uint8)
        for mask,n in zip(masks,ids):
            for obj in self.ann[n]:
                for points in obj['segmentation']:
                    cv2.fillPoly(mask,[np.rint(points).astype(np.int32).reshape(-1,2)],1)
        return masks


def anomaly_report(fold,out,val_maps,maps):
    val,ev = fold.split['validation'],fold.split['evaluation']
    def pool(arr):
        flat = arr.reshape(len(arr),-1)
        k = max(1,flat.shape[1]//100)
        return np.partition(flat,-k,axis=1)[:,-k:].mean(1)
    vs,p = pool(val_maps),pool(maps)
    y = (fold.targets(ev)>0).astype(int)
    np.savez_compressed(out/'anomaly_scores.npz',ids=ev,score=p,y=y,val_ids=val,val_score=vs)
    pd.DataFrame(dict(image=ev,fabric=[n[0] for n in ev],target=y,score=p)).to_csv(out/'scores.csv',index=False)
    # Histograms retain every pixel with bounded memory, including normal images.
    hist = np.zeros((2,4096),dtype=np.int64)
    for i in range(0,len(ev),64):
        truth = fold.masks(ev[i:i+64])
        for mask,m in zip(truth,maps[i:i+64]):
            bins = np.clip(cv2.resize(m,(224,224))*2048,0,4095).astype(int)
            hist += np.bincount((bins+4096*mask.astype(int)).ravel(),minlength=8192).reshape(2,-1)
    fp,tp = np.cumsum(hist[:,::-1],axis=1)
    recall = tp/max(1,tp[-1])
    precision = tp/np.maximum(1,tp+fp)
    pixel_ap = float(np.dot(precision,np.diff(recall,prepend=0)))
    np.savez_compressed(out/'heatmaps.npz',ids=ev,raw=maps.astype(np.float16),pixel_histogram=hist)
    pr,rc,_ = precision_recall_curve(y,p)
    fig,ax = plt.subplots(1,3,figsize=(12,4),layout='constrained')
    ax[0].plot(rc,pr,label='image')
    ax[0].plot(recall,precision,label='pixel (binned)')
    ax[0].legend()
    ax[0].set(xlabel='Recall',ylabel='Precision')
    for label in [0,1]:
        j = np.flatnonzero(y==label)[0]
        ax[label+1].imshow(maps[j],cmap='inferno')
        ax[label+1].set_title(Path(ev[j]).stem)
    fig.savefig(out/'anomaly.png')
    plt.close(fig)
    return dict(image_ap=float(average_precision_score(y,p)),image_auroc=float(roc_auc_score(y,p)),
                pixel_ap_binned=pixel_ap)


def autoencoder(channels,outputs):
    return nn.Sequential(nn.Conv2d(channels,24,3,2,1),nn.SiLU(),
                         nn.Conv2d(24,48,3,2,1),nn.SiLU(),
                         nn.Conv2d(48,64,3,2,1),nn.SiLU(),
                         nn.ConvTranspose2d(64,48,4,2,1),nn.SiLU(),
                         nn.ConvTranspose2d(48,24,4,2,1),nn.SiLU(),
                         nn.ConvTranspose2d(24,outputs,4,2,1))


def dssim(x,b):
    def avg(v):
        return F.avg_pool2d(v,7,1,3)
    a,c = avg(x),avg(b)
    vx,vy = avg(x*x)-a*a,avg(b*b)-c*c
    return ((1-(2*a*c+.0001)*(2*(avg(x*b)-a*c)+.0009)/
             ((a*a+c*c+.0001)*(vx+vy+.0009)))*.5).mean(1,keepdim=True)


def corrupt(x,rect):
    # Mix only training textures into normal training images.
    n = len(x)
    rand = lambda *size:torch.rand(n,1,*size,device=x.device)
    if rect:
        y = torch.arange(x.size(-1),device=x.device)/x.size(-1)
        mask = ((abs(y-rand(1,1))<.16)&(abs(y[:,None]-rand(1,1))<.09)).float()
    else:
        field = sum(F.interpolate(rand(k,k),x.shape[-2:],mode='bicubic',align_corners=False)
                    for k in (4,8,16))/3
        mask = (field>.67).float()
    mask *= (rand(1,1)>.2)
    texture = (x.roll(1,0).flip(-2)*(.5+rand(1,1))+.1).clamp(0,1)
    return torch.lerp(x,texture,mask*(.5+.5*rand(1,1))),mask


def anomaly(fold,out,job,report):
    ids = [n for n in fold.split['train'] if not fold.ann[n]]
    val,ev = fold.split['validation'],fold.split['evaluation']
    torch.manual_seed(fold.seed)
    train = fold.images(ids)
    valid = fold.images(val)
    is_base = job=='AD_DSSIM_LOCAL'
    net = nn.ModuleDict(dict(ae=autoencoder(3,3)))
    if not is_base:
        net['head'] = autoencoder(6,1)
    net.cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    def forward(x):
        restored = net.ae(x).sigmoid()
        return restored,None if is_base else net.head(torch.cat([x,restored],1))
    @torch.no_grad()
    def predict(images):
        net.eval()
        chunks = []
        for x in images.split(32):
            x = x.float()/255
            restored,z = forward(x)
            heat = dssim(x,restored) if is_base else z.sigmoid()
            chunks.append(F.avg_pool2d(heat,2)[:,0].cpu().numpy())
        return np.concatenate(chunks)
    best,best_epoch,history = -1.,0,[]
    path = out/'latest.pt'
    if path.exists():
        state = torch.load(path,map_location='cpu',weights_only=True)
        if state['signature']!=fold.signature:
            raise ValueError('Split changed')
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['gpu'])
        history,best,best_epoch = state['history'],state['best'],state['best_epoch']
    for epoch in range(len(history)+1,61):
        if epoch>20 and epoch-1-best_epoch>=15:
            break
        net.train()
        losses = []
        for idx in torch.randperm(len(train),device='cuda').split(32):
            clean = train[idx].float()/255
            if is_base:
                x = clean
            else:
                x,mask = corrupt(clean,job=='DATA_DRAEM_AUG_RECT')
            restored,z = forward(x)
            loss = F.mse_loss(restored,clean)+dssim(restored,clean).mean()
            if not is_base:
                bce = F.binary_cross_entropy_with_logits(z,mask,reduction='none')
                loss = loss+((1-(-bce).exp())**2*bce).mean()
            if not torch.isfinite(loss):
                raise ValueError('Non-finite anomaly loss')
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        v = predict(valid).reshape(len(val),-1)
        k = v.shape[1]//100
        ap = float(average_precision_score(fold.targets(val)>0,np.partition(v,-k,axis=1)[:,-k:].mean(1)))
        if ap>best:
            best,best_epoch = ap,epoch
            save(out/'best.pt',net.state_dict())
        row = dict(epoch=epoch,max_epochs=60,train_loss=float(np.mean(losses)),val_pr_auc=ap)
        history.append(row)
        state = dict(net=net.state_dict(),opt=opt.state_dict(),history=history,signature=fold.signature,
                     cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),best=best,best_epoch=best_epoch)
        save(path,state)
        if epoch%10==0:
            save(out/f'epoch_{epoch}.pt',state)
        write(out/'history.json',history)
        report(**row)
    net.load_state_dict(torch.load(out/'best.pt',weights_only=True))
    return dict(best_epoch=best_epoch,**anomaly_report(fold,out,predict(valid),predict(fold.images(ev))))



def transfer(fold,out,job,report):
    import timm
    from safetensors.torch import load_file
    from threadpoolctl import threadpool_limits
    from timm.data import resolve_model_data_config
    name = MOBILE if job=='VIS_FROZEN_MOBILENET' else DINO
    path = local_weights(name)
    net = timm.create_model(name,pretrained=False,**({'dynamic_img_size':True} if name==DINO else {}))
    net.load_state_dict(load_file(str(path)))
    net.reset_classifier(0)
    net.cuda().eval()
    cfg = resolve_model_data_config(net)
    mean,std = [torch.tensor(cfg[k],device='cuda')[None,:,None,None] for k in ('mean','std')]
    write(out/'encoder.json',dict(encoder=name,weights=str(path),sha256=digest(path),resolution=224))
    def extract(ids,part,patches=False):
        arrays = []
        for i in range(0,len(ids),128):
            cache = out/f'{part}_{i}.npy'
            if not cache.exists():
                report(message=f'{part} {i}/{len(ids)}')
                x = fold.images(ids[i:i+128])
                vectors = []
                with torch.inference_mode():
                    for chunk in x.split(32):
                        img = (chunk.float()/255-mean)/std
                        if patches:
                            h = net.forward_features(img)[:,net.num_prefix_tokens:]
                            h = F.normalize(h,dim=-1)
                            if part!='bank':
                                h = torch.cat([1-(v@bank.T).amax(-1) for v in h.split(8)]).reshape(len(img),16,16)
                        else:
                            h = net(img)
                        vectors.append(h.cpu().numpy())
                tmp = cache.with_suffix('.tmp.npy')
                np.save(tmp,np.concatenate(vectors))
                tmp.replace(cache)
            arrays.append(np.load(cache))
        return np.concatenate(arrays)
    train,val,ev = [fold.split[k] for k in ('train','validation','evaluation')]
    if job=='AD_DINOV2_BANK':
        normal = [n for n in train if not fold.ann[n]]
        ref = np.random.default_rng(fold.seed).choice(normal,16,replace=False).tolist()
        write(out/'bank_ids.json',ref)
        bank = torch.from_numpy(extract(ref,'bank',True)).cuda().flatten(0,1)
        return anomaly_report(fold,out,extract(val,'validation',True),extract(ev,'evaluation',True))
    x = extract(train,'train')
    y = fold.targets(train)
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=2000))
    with threadpool_limits(limits=4):
        model.fit(x,y)
        p = model.predict_proba(extract(ev,'evaluation'))
    with (out/'classifier.pkl').open('wb') as f:
        pickle.dump(model,f)
    truth = fold.targets(ev)
    target = np.eye(8)[truth]
    np.savez_compressed(out/'evaluation_predictions.npz',y=target,p=p,ids=ev)
    return dict(pr_auc=float(average_precision_score(target,p)),accuracy=float((p.argmax(1)==truth).mean()),
                macro_f1=float(f1_score(truth,p.argmax(1),average='macro')))


def fuse(left,right):
    # Equal detector weights. Match each box at most once across detectors.
    from torchvision.ops import box_iou
    a,b = [torch.tensor(z,dtype=torch.float32).reshape(-1,6) for z in (left,right)]
    iou = box_iou(a[:,:4],b[:,:4])
    pair = ((iou>=.55)&(a[:,5,None]==b[:,5])).nonzero()
    links = sorted([(float(iou[i,j]),i,j) for i,j in pair.tolist()],reverse=True)
    taken_a,taken_b,result = set(),set(),[]
    for _,i,j in links:
        if i in taken_a or j in taken_b:
            continue
        taken_a.add(i)
        taken_b.add(j)
        x,y = left[i],right[j]
        total = x[4]+y[4]
        result.append([(x[k]*x[4]+y[k]*y[4])/total for k in range(4)]+[total/2,x[5]])
    for boxes,matched in ((left,taken_a),(right,taken_b)):
        result.extend(z[:4]+[z[4]/2,z[5]] for i,z in enumerate(boxes) if i not in matched)
    return sorted(result,key=lambda z:-z[4])[:300]


def ensemble(fold,out,job,report):
    from campaign_sahi import evaluate
    names = ['yolo11s','yolo11x']
    ev = fold.split['evaluation']
    sources = {}
    for name in names:
        source = RUNS/f'DATA_REAL_VISION_{name}_seed{fold.seed}'
        if read(source/'result.json')['status']!='completed' or read(source/'split.json')!=fold.split:
            raise ValueError('Missing or unmatched detector '+name)
        sources[name] = source
    if job=='AD_KNOWN_UNKNOWN_FUSION':
        from ultralytics import YOLO
        val = fold.split['validation']
        raw = np.load(RUNS/f'AD_DRAEM_LOCAL_seed{fold.seed}'/'anomaly_scores.npz')
        if raw['ids'].tolist()!=ev or raw['val_ids'].tolist()!=val:
            raise ValueError('Mismatched anomaly split')
        # Keep detector choice fixed before reading evaluation outcomes.
        model = YOLO(str(sources['yolo11s']/'best.pt'))
        def confidence(ids,part):
            scores = []
            for i in range(0,len(ids),32):
                cache = out/f'{part}_{i}.json'
                if not cache.exists():
                    report(message=f'{part} YOLO scores {i}/{len(ids)}')
                    rgb = fold.images(ids[i:i+32]).permute(0,2,3,1).cpu().numpy()
                    values = model.predict([a[:,:,::-1].copy() for a in rgb],imgsz=320,batch=8,
                                           device=0,conf=.001,verbose=False,save=False,rect=False)
                    write(cache,[float(v.boxes.conf.max()) if len(v.boxes) else 0. for v in values])
                scores.extend(read(cache))
            return scores
        cp = np.column_stack([confidence(val,'validation'),raw['val_score']])
        ep = np.column_stack([confidence(ev,'evaluation'),raw['score']])
        y = (fold.targets(ev)>0).astype(int)
        model = make_pipeline(StandardScaler(),LogisticRegression(C=.1))
        model.fit(cp,fold.targets(val)>0)
        pred = model.predict_proba(ep)[:,1]
        with (out/'stack.pkl').open('wb') as f:
            pickle.dump(model,f)
        np.savez_compressed(out/'evaluation_predictions.npz',ids=ev,y=y,p=pred,members=ep)
        return dict(yolo_ap=float(average_precision_score(y,ep[:,0])),
                    anomaly_ap=float(average_precision_score(y,ep[:,1])),
                    fused_ap=float(average_precision_score(y,pred)))
    label_dirs = {k:Path(read(v/'result.json')['artifacts']['predictions']) for k,v in sources.items()}
    if not all(x.is_dir() for x in label_dirs.values()):
        raise FileNotFoundError('Missing saved evaluation labels')
    records = []
    for n in ev:
        truth = []
        for a in fold.ann[n]:
            x,y,w,h = a['bbox']
            truth.append([a['category_id']-1,x,y,x+w,y+h])
        row = dict(name=n,truth=truth)
        for name in names:
            lab = label_dirs[name]/(Path(n).stem+'.txt')
            row[name] = []
            if lab.exists():
                for line in lab.read_text().splitlines():
                    k,x,y,w,h,p = map(float,line.split())
                    row[name].append([224*(x-w/2),224*(y-h/2),224*(x+w/2),224*(y+h/2),p,k])
        row['wbf'] = fuse(*(row[k] for k in names))
        records.append(row)
    summary,classes = {},[]
    for mode in names+['wbf']:
        for row in records:
            row[mode+'_ms'] = float('nan')
        metrics,ap = evaluate(records,mode)
        summary[mode+'_map50_95'] = metrics['map50_95']
        summary[mode+'_map50'] = metrics['map50']
        classes += [dict(mode=mode,category_id=int(k)+1,ap=v) for k,v in ap.items()]
        for row in records:
            del row[mode+'_ms']
    write(out/'boxes.json',records)
    table = pd.DataFrame(classes)
    table.to_csv(out/'class_ap.csv',index=False)
    ax = table.pivot(index='category_id',columns='mode',values='ap').plot.bar()
    ax.figure.savefig(out/'comparison.png',bbox_inches='tight')
    plt.close(ax.figure)
    return summary



def trial(fold,stage,job):
    out = RUNS/f'{job}_seed{fold.seed}'
    result = out/'result.json'
    if result.exists() and read(result)['status']=='completed':
        return True
    info = dict(hypothesis_id=job,model=job,seed=fold.seed,started=time.time(),split_id=SPLIT,
                is_synthetic=False,comparison_complete=False,
                config=dict(stage=stage,signature=fold.signature,script=digest(Path(__file__))))
    def report(**fields):
        print(job,fold.seed,fields,flush=True)
        write(out/'progress.json',dict(info,status='running',**fields))
    try:
        report(message='Checking development fold')
        split = out/'split.json'
        if split.exists() and read(split)!=fold.split:
            raise ValueError('Different split already present')
        write(split,fold.split)
        notes = LIMITS.copy()
        if stage=='anomaly':
            notes += ['Compact RGB reconstruction and optional mask discriminator. Local approximation only.',
                      'Real validation image AP selects epochs. No defect labels in optimizer.',
                      'Pixel AP uses 4096 bins and rasterized polygons.']
            info['config'].update(epochs=60,patience=15,min_epochs=20,batch=32,lr=.001)
        elif stage=='transfer':
            notes += ['Cached frozen ImageNet MobileNetV3 or DINOv2. No official AnomalyDINO or DINOv3 claims.']
        elif job=='VIS_WBF_YOLO_PAIR':
            notes += ['Two YOLO models, no RF-DETR. Custom one-to-one confidence-weighted fusion.']
        else:
            notes += ['Image-level screen only. No unseen defect categories.',
                      'Calibration fabric reused for model selection, no independent calibration claim.']
        fn = dict(anomaly=anomaly,transfer=transfer,ensemble=ensemble)[stage]
        metrics = fn(fold,out,job,report)
        status = dict(info,status='completed',metrics=metrics,artifacts=str(out),
                      limitations=notes,finished=time.time())
    except Exception as exc:
        traceback.print_exc()
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        status = dict(info,status='failed',error=repr(exc),finished=time.time())
    write(result,status)
    write(out/'progress.json',status)
    return status['status']=='completed'


def preflight(fold):
    from safetensors import safe_open
    import timm
    for name in (MOBILE,DINO):
        path = local_weights(name)
        with torch.device('meta'):
            net = timm.create_model(name,pretrained=False,**({'dynamic_img_size':True} if name==DINO else {}))
        with safe_open(str(path),framework='pt') as f:
            state = net.state_dict()
            mismatch = [k for k in set(state)|set(f.keys())
                        if k not in state or k not in f.keys() or list(state[k].shape)!=f.get_slice(k).get_shape()]
            if mismatch:
                raise ValueError((name,mismatch[:10]))
        print(name,path)
    for k,names in fold.split.items():
        print(k,len(names),sum(not fold.ann[n] for n in names))
        if any(bool(fold.ann[n]) != bool(fold.targets([n])[0]) for n in names):
            raise ValueError('Annotation mismatch')
    assert fold.masks(fold.split['evaluation'][:3]).shape==(3,224,224)
    for rect in (True,False):
        img = torch.zeros(3,3,224,224)
        x,mask = corrupt(img,rect)
        assert mask.shape==(3,1,224,224) and torch.isfinite(dssim(img,x)).all()
    box = [[0.,0.,20.,20.,.8,0]]
    assert fuse(box,box)==box and fuse([],[])==[]
    for name in ['yolo11s','yolo11x']:
        result = RUNS/f'DATA_REAL_VISION_{name}_seed{fold.seed}'/'result.json'
        print(name,read(result)['status'] if result.exists() else 'missing')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=[11,22,33])
    parser.add_argument('--stage',choices=['all',*MODES],default='all')
    parser.add_argument('--preflight',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    ok = True
    for seed in ([args.seed] if args.seed else [11,22,33]):
        fold = Fold(seed)
        if args.preflight:
            preflight(fold)
            continue
        for stage,jobs in MODES.items():
            if args.stage in ('all',stage):
                for job in jobs:
                    ok &= trial(fold,stage,job)
                    torch.cuda.empty_cache()
        if fold.archive:
            fold.archive.close()
    raise SystemExit(0 if ok else 1)
