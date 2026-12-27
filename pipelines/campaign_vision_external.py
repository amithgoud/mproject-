"""Local-only pretrained vision comparisons on audited development fabrics."""
import argparse
import json
import os
import pickle
import time
import traceback
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, f1_score
from campaign_pending_vision import Fold, RUNS, SPLIT, read, write, save, digest, fuse
from campaign_vision import root
from campaign_sahi import evaluate
import matplotlib.pyplot as plt

WEIGHTS = root/'artifacts/external_vision'
IDS = {'dino':'VIS_DINOV3_CLASSIFIER','rf':'VIS_RFDETR','df':'VIS_DFINE_NO_DEIM',
       'mask':'VIS_MASK2FORMER','wbf':'VIS_WBF'}
REPOS = {'rf':'Roboflow/rf-detr-nano','df':'ustc-community/dfine-nano-coco',
         'mask':'facebook/mask2former-swin-tiny-coco-instance','dino':'timm/vit_small_patch16_dinov3.lvd1689m'}
SIZES = dict(rf=384,df=384,mask=224,dino=256)


def load(key):
    folder = WEIGHTS/key
    if key=='dino':
        import timm
        from safetensors.torch import load_file
        net = timm.create_model(REPOS[key].split('/')[1],pretrained=False,num_classes=0)
        net.load_state_dict(load_file(str(folder/'model.safetensors')))
        return net
    from transformers import AutoModelForObjectDetection,Mask2FormerForUniversalSegmentation
    cls = Mask2FormerForUniversalSegmentation if key=='mask' else AutoModelForObjectDetection
    # RF-DETR's optional Hub kernel is unavailable offline. Use native PyTorch attention.
    options = {'use_kernels':False} if key=='rf' else {}
    return cls.from_pretrained(str(folder),local_files_only=True,use_safetensors=True,**options,
                               ignore_mismatched_sizes=True,num_labels=8 if key=='mask' else 7)


def pixels(x,key):
    x = F.interpolate(x.float()/255,size=(SIZES[key],)*2,mode='bilinear',align_corners=False)
    if key=='df':
        return x
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]


def target(fold,ids,key,device):
    if key=='mask':
        masks = torch.from_numpy(fold.masks(ids)).to(device).float()
        labs = fold.targets(ids)
        return dict(mask_labels=[torch.stack([1-m,m]) if y else (1-m)[None] for y,m in zip(labs,masks)],
                    class_labels=[torch.tensor([0,int(y)] if y else [0],device=device) for y in labs])
    labels = []
    for n in ids:
        rows,classes = [],[]
        for a in fold.ann[n]:
            x,y,w,h = a['bbox']
            rows.append([x+w/2,y+h/2,w,h])
            classes.append(a['category_id']-1)
        labels.append(dict(boxes=torch.tensor(rows,device=device,dtype=torch.float32).reshape(-1,4)/224,
                           class_labels=torch.tensor(classes,device=device,dtype=torch.long)))
    return dict(labels=labels)


def check(key,fold):
    if key=='wbf':
        print('Requires completed RF and YOLO11s evaluation predictions')
        return
    net = load(key).eval()
    ids = [next(n for n in fold.split['train'] if bool(fold.ann[n])==v) for v in (True,False)]
    x = pixels(torch.zeros(2,3,224,224),key)
    with torch.no_grad():
        if key=='dino':
            print(key,net(x).shape)
        else:
            output = net(pixel_values=x,**target(fold,ids,key,'cpu'))
            assert torch.isfinite(output.loss)
            print(key,'dry evaluation',float(output.loss),flush=True)



def classify(net,fold,out,report):
    from threadpoolctl import threadpool_limits
    net.eval()
    def features(part):
        ids = fold.split[part]
        feats = []
        for i in range(0,len(ids),128):
            path = out/f'{part}_{i}.pt'
            if not path.exists():
                report(message=f'{part} embeddings {i}/{len(ids)}')
                with torch.no_grad():
                    x = fold.images(ids[i:i+128])
                    save(path,torch.cat([net(pixels(b,'dino')).cpu() for b in x.split(32)]))
            feats.append(torch.load(path,weights_only=True))
        return torch.cat(feats).numpy(),fold.targets(ids)
    x,y = features('train')
    xe,ye = features('evaluation')
    m = make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=.1))
    with threadpool_limits(limits=4):
        m.fit(x,y)
        p = m.predict_proba(xe)
    with (out/'classifier.pkl').open('wb') as f:
        pickle.dump(m,f)
    target = np.eye(8)[ye]
    np.savez_compressed(out/'evaluation_predictions.npz',ids=fold.split['evaluation'],y=target,p=p)
    return dict(macro_f1=float(f1_score(ye,p.argmax(1),average='macro')),
                accuracy=float((ye==p.argmax(1)).mean()),pr_auc=float(average_precision_score(target,p)))


def decode(out):
    scores,indices = out.logits.sigmoid().flatten(1).topk(300)
    classes = indices % out.logits.shape[-1]
    which = indices // out.logits.shape[-1]
    boxes = torch.gather(out.pred_boxes,1,which[:,:,None].expand(-1,-1,4))
    center,half = boxes[:,:,:2],boxes[:,:,2:]/2
    corners = torch.cat([center-half,center+half],-1).clamp(0,1)*224
    det = torch.cat([corners,scores[:,:,None],classes[:,:,None]],-1).cpu()
    return [a[a[:,4]>=.001].tolist() for a in det]


def truth(fold,n):
    result = []
    for obj in fold.ann[n]:
        x,y,w,h = obj['bbox']
        result.append([obj['category_id']-1,x,y,x+w,y+h])
    return result


def ap(records,mode):
    for row in records:
        row[mode+'_ms'] = float('nan')
    metrics,classes = evaluate(records,mode)
    for row in records:
        del row[mode+'_ms']
    del metrics['median_ms']
    return metrics,classes


def plot_classes(out,rows):
    table = pd.DataFrame(rows)
    table.to_csv(out/'classes.csv',index=False)
    ax = table.pivot(index='label',columns='method',values='value').plot.bar()
    ax.figure.savefig(out/'class_scores.png',bbox_inches='tight')
    plt.close(ax.figure)


@torch.no_grad()
def score(net,fold,key,part,out=None):
    net.eval()
    ids = fold.split[part]
    records = []
    confusion = np.zeros((8,8),dtype=np.int64)
    for i in range(0,len(ids),16):
        batch = ids[i:i+16]
        pred = net(pixel_values=pixels(fold.images(batch),key))
        if key=='mask':
            masks = pred.masks_queries_logits.sigmoid()
            classes = pred.class_queries_logits.softmax(-1)[:,:,:-1]
            logits = torch.einsum('bqc,bqhw->bchw',classes,masks)
            label = F.interpolate(logits,size=(224,224),mode='bilinear',align_corners=False).argmax(1).cpu().numpy()
            actual = fold.masks(batch)*fold.targets(batch)[:,None,None]
            confusion += np.bincount((actual*8+label).ravel(),minlength=64).reshape(8,8)
            if out:
                np.savez_compressed(out/f'masks_{i}.npz',ids=batch,truth=actual.astype('uint8'),p=label.astype('uint8'))
        else:
            for n,d in zip(batch,decode(pred)):
                records.append(dict(name=n,truth=truth(fold,n),det=d))
    if key=='mask':
        inter = confusion.diagonal()
        union = confusion.sum(0)+confusion.sum(1)-inter
        iou = inter/np.maximum(1,union)
        classes = dict(enumerate(iou))
        metrics = dict(mean_iou=float(iou.mean()),defect_iou=float(iou[1:].mean()))
        if out:
            write(out/'confusion.json',confusion.tolist())
    else:
        metrics,classes = ap(records,'det')
        if out:
            write(out/'boxes.json',records)
    if out:
        plot_classes(out,[dict(method=key,label=k,value=v) for k,v in classes.items()])
    return metrics



def train(net,fold,key,out,report,config):
    ids = fold.split['train']
    criterion = 'defect_iou' if key=='mask' else 'map50_95'
    batch = config['batch']
    opt = torch.optim.AdamW(net.parameters(),lr=config['lr'],weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=1e-6)
    best,best_ep,hist = -1.,0,[]
    latest = out/'latest.pt'
    if latest.exists():
        ck = torch.load(latest,weights_only=True,map_location='cpu')
        if ck['config']!=config:
            raise ValueError('Incompatible resume')
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        torch.set_rng_state(ck['rng'])
        torch.cuda.set_rng_state(ck['gpu'])
        best,best_ep,hist = ck['best'],ck['best_ep'],ck['history']
        del ck
    # Cache immutable source pixels after validating the audited archive hashes.
    report(message='Caching training images')
    inputs = torch.cat([fold.images(ids[i:i+256]) for i in range(0,len(ids),256)])
    for epoch in range(len(hist)+1,61):
        if epoch>20 and epoch-1-best_ep>=15:
            break
        net.train()
        losses = []
        order = torch.randperm(len(ids)).tolist()
        batches = [order[i:i+batch] for i in range(0,len(ids),batch)]
        if len(batches[-1])==1:
            last = batches.pop()
            batches[-1].extend(last)
        # Denoising losses require at least one box somewhere in the batch.
        if key!='mask':
            for group in batches:
                if not any(fold.ann[ids[j]] for j in group):
                    donor = next(g for g in batches if sum(bool(fold.ann[ids[j]]) for j in g)>1)
                    k = next(i for i,j in enumerate(donor) if fold.ann[ids[j]])
                    group[0],donor[k] = donor[k],group[0]
        for i,group in enumerate(batches):
            x = pixels(inputs[group],key)
            labels = target(fold,[ids[j] for j in group],key,'cuda')
            opt.zero_grad(set_to_none=True)
            loss = net(pixel_values=x,**labels).loss
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.1,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
            if i%80==0:
                report(epoch=epoch,max_epochs=60,train_loss=float(np.mean(losses)),message=f'Batch {i+1}/{len(batches)}')
        stats = score(net,fold,key,'validation')
        value = float(stats[criterion])
        if value>best:
            best,best_ep = value,epoch
            save(out/'best.pt',net.state_dict())
        row = dict(epoch=epoch,max_epochs=60,train_loss=float(np.mean(losses)),lr=opt.param_groups[0]['lr'],
                   val_metric_name=criterion,val_metric_value=value,validation=stats)
        sched.step()
        hist.append(row)
        state = dict(config=config,model=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                     rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),history=hist,best=best,best_ep=best_ep)
        save(latest,state)
        if epoch%10==0:
            save(out/f'epoch_{epoch}.pt',state)
        write(out/'history.json',hist)
        report(**row)
    net.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location='cpu'))
    report(message='Evaluating held fabrics')
    return dict(best_epoch=best_ep,**score(net,fold,key,'evaluation',out))


def wbf(fold,out):
    rf = RUNS/f'VIS_RFDETR_seed{fold.seed}'
    yolo = RUNS/f'DATA_REAL_VISION_yolo11s_seed{fold.seed}'
    for path in (rf,yolo):
        if read(path/'result.json')['status']!='completed' or read(path/'split.json')!=fold.split:
            raise ValueError('Incomplete or unmatched detector inputs')
    labels = Path(read(yolo/'result.json')['artifacts']['predictions'])
    if not labels.is_dir():
        raise FileNotFoundError(labels)
    records = read(rf/'boxes.json')
    if [row['name'] for row in records]!=fold.split['evaluation']:
        raise ValueError('Mismatched prediction IDs')
    for row in records:
        label = labels/(Path(row['name']).stem+'.txt')
        boxes = []
        if label.exists():
            for line in label.read_text().splitlines():
                k,x,y,w,h,p = map(float,line.split())
                boxes.append([224*(x-w/2),224*(y-h/2),224*(x+w/2),224*(y+h/2),p,k])
        row['yolo'] = boxes
        row['fused'] = fuse(boxes,row['det'])
    write(out/'boxes.json',records)
    metrics,rows = {},[]
    for key in ['det','yolo','fused']:
        values,classes = ap(records,key)
        metrics.update({key+'_'+k:v for k,v in values.items()})
        rows.extend(dict(method=key,label=k,value=v) for k,v in classes.items())
    plot_classes(out,rows)
    return metrics


def run(key,fold):
    hid = IDS[key]
    out = RUNS/f'{hid}_seed{fold.seed}'
    if (out/'result.json').exists() and read(out/'result.json')['status']=='completed':
        return True
    info = dict(hypothesis_id=hid,model=REPOS.get(key,'YOLO11s + RF-DETR'),seed=fold.seed,
                started=time.time(),split_id=SPLIT,is_synthetic=False,comparison_complete=False)
    def report(**row):
        write(out/'progress.json',dict(info,status='running',elapsed_seconds=time.time()-info['started'],**row))
        if os.getenv('P0_STAGE')=='rf':
            from p0_common import progress
            fields={k:row[k] for k in ('train_loss','lr','val_metric_name','val_metric_value') if k in row}
            progress(f'{hid} / fold {fold.seed}',row.get('epoch',0),row.get('max_epochs',60),
                     row.get('message','Validation complete | checkpoint saved'),batch=4,resolution=384,**fields)
        print(hid,fold.seed,row,flush=True)
    try:
        report(message='Loading local public checkpoint')
        torch.manual_seed(fold.seed)
        notes = ['Rotating fabric development folds only. Near duplicates may remain.']
        write(out/'split.json',fold.split)
        if key=='wbf':
            notes.append('Equal detector weights, one-to-one IoU 0.55 matching. No evaluation tuning.')
            metrics = wbf(fold,out)
        else:
            cfg = dict(split=fold.signature,sha256=digest(WEIGHTS/key/'model.safetensors'),
                       resolution=SIZES[key],source=digest(Path(__file__)))
            info['config'] = cfg
            net = load(key).cuda()
            if key=='dino':
                metrics = classify(net,fold,out,report)
            else:
                if key=='df':
                    notes.append('D-FINE Nano without DEIM. Shorter 384 px input than original 640.')
                if key=='mask':
                    notes.append('COCO instance weights adapted for semantic masks including normal background.')
                notes.append('COCO classification heads reinitialized. Detector resolutions differ from YOLO.')
                cfg.update(lr=.00005,batch=4 if key=='rf' else 8,patience=15,max_epochs=60)
                metrics = train(net,fold,key,out,report,cfg)
        result = dict(info,status='completed',metrics=metrics,artifacts=str(out),finished=time.time(),limitations=notes)
    except Exception as exc:
        traceback.print_exc()
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        result = dict(info,status='failed',error=repr(exc),finished=time.time())
    write(out/'result.json',result)
    write(out/'progress.json',result)
    return result['status']=='completed'


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',choices=list(IDS))
    parser.add_argument('--seed',type=int,choices=[11,22,33])
    parser.add_argument('--preflight',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    ok = True
    for seed in ([args.seed] if args.seed else [11,22,33]):
        fold = Fold(seed)
        for key in ([args.model] if args.model else IDS):
            if args.preflight:
                check(key,fold)
            else:
                ok &= run(key,fold)
                torch.cuda.empty_cache()
        if fold.archive:
            fold.archive.close()
    raise SystemExit(0 if ok else 1)
