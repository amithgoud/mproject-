"""Real StitchingNet-Seg development comparisons. Reserve the official test."""
import json, time, hashlib, sys, traceback
from pathlib import Path
from collections import defaultdict, Counter
import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
base = root/'artifacts/hypothesis_campaign'
data = root/'data/raw/vision/stitchingnet_seg'
audit_dir = base/'runs/DATA_REAL_VISION_audit'
labels = [0,1,2,3,4,5,7,10]

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf8')
    tmp.replace(path)

def audit():
    info = dict(hypothesis_id='DATA_REAL_VISION', model='StitchingNet-Seg split audit',
                started=time.time(), is_synthetic=False, split_id='publisher',seed=0)
    records, counts, issues = [], Counter(), Counter()
    hashes, perceptual = defaultdict(list), defaultdict(list)
    for split in ['train','val','test']:
        coco = json.loads((data/f'coco_annotations/coco_{split}.json').read_text())
        ann = defaultdict(list)
        for a in coco['annotations']:
            ann[a['image_id']].append(a)
        ids = (data/f'splits/{split}.txt').read_text().splitlines()
        assert sorted(ids)==sorted(Path(r['file_name']).stem for r in coco['images'])
        for i,r in enumerate(coco['images']):
            if i%500==0:
                write(audit_dir/'progress.json',dict(info,status='running',message=f'{split} {i}/{len(ids)}'))
            name=r['file_name']
            y=labels.index(int(Path(name).stem.split('_')[1]))
            im=cv2.imread(str(data/'dataset'/name))
            assert im.shape[:2]==(224,224),name
            objs=ann[r['id']]
            if {a['category_id'] for a in objs} != ({y} if y else set()):
                issues['annotation_disagreement']+=1
            for a in objs:
                x,t,w,h=a['bbox']
                if min(x,t)<0 or min(w,h)<=0 or x+w>224 or t+h>224 or not a['segmentation']:
                    issues['invalid_box_or_empty_mask']+=1
            digest=hashlib.sha256(im.tobytes()).hexdigest()
            small=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(9,8),interpolation=cv2.INTER_AREA)
            dh=np.packbits(small[:,1:]>small[:,:-1]).tobytes().hex()
            hashes[digest].append(name)
            perceptual[dh].append(name)
            counts[f'{split}_{name[0]}_{y}']+=1
            records.append(dict(name=name,split=split,y=y,fabric=name[0],sha=digest,dhash=dh))
    write(audit_dir/'images.json',records)
    write(audit_dir/'counts.json',dict(counts))
    write(audit_dir/'duplicate_candidates.json',{k:v for k,v in perceptual.items() if len(v)>1})
    write(audit_dir/'classes.json',['Normal']+[c['name'] for c in sorted(coco['categories'],key=lambda x:x['id'])])
    result=dict(info,status='completed',finished=time.time(),comparison_complete=False,
                metrics=dict(images=len(records),duplicate_images=len(records)-len(hashes),
                             dhash_collisions=len(records)-len(perceptual),**issues),
                limitations=['dHash collisions are review candidates. No source recording IDs.'])
    write(audit_dir/'result.json',result)
    write(audit_dir/'progress.json',result)
    print(result,flush=True)

if __name__=='__main__' and '--audit' in sys.argv:
    audit()

def train(name,seed):
    import torch, timm
    from sklearn.metrics import average_precision_score, f1_score, confusion_matrix
    from torch.nn.functional import cross_entropy
    hid='VIS_CONVNEXT' if name.startswith('conv') else 'DATA_REAL_VISION'
    out=base/f'runs/{hid}_{name}_seed{seed}'
    if (out/'result.json').exists() and json.loads((out/'result.json').read_text())['status']=='completed':
        return
    meta=dict(hypothesis_id=hid,model=name,seed=seed,started=time.time(),is_synthetic=False,
              split_id='publisher_train_val_fabric_development_v1',max_epochs=60,
              config=dict(batch=64,lr=0.001,patience=15,pretrained=False,resolution=224))
    write(out/'progress.json',dict(meta,status='loading'))
    try:
        import zipfile, io
        meta['class_names']=json.loads((audit_dir/'classes.json').read_text())
        rows=json.loads((audit_dir/'images.json').read_text())
        held=['AB','DE','GH'][[11,22,33].index(seed)]
        val=['C','F','I'][[11,22,33].index(seed)]
        test_hashes={r['sha'] for r in rows if r['split']=='test'}
        seen=set()
        groups=[[],[],[]]
        for r in rows:
            if r['split']=='test' or r['sha'] in test_hashes or r['sha'] in seen:
                continue
            seen.add(r['sha'])
            groups[2 if r['fabric'] in held else 1 if r['fabric']==val else 0].append(r)
        ids=[[r['name'] for r in g] for g in groups]
        signature=hashlib.sha256(json.dumps([ids,meta['config'],name,seed]).encode()).hexdigest()
        write(out/'split.json',dict(train=ids[0],validation=ids[1],evaluation=ids[2]))
        torch.manual_seed(seed)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=True
        archive=zipfile.ZipFile(io.BytesIO((data/'StitchingNet-Seg.zip').read_bytes()))
        def decode(r):
            im=cv2.imdecode(np.frombuffer(archive.read('dataset/'+r['name']),dtype=np.uint8),cv2.IMREAD_COLOR)
            assert hashlib.sha256(im.tobytes()).hexdigest()==r['sha']
            return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        def load(g):
            x=np.stack([decode(r) for r in g])
            return torch.from_numpy(x).cuda().permute(0,3,1,2),torch.tensor([r['y'] for r in g],device='cuda')
        (x,y),(vx,vy),(ex,ey)=map(load,groups)
        model=timm.create_model(name,num_classes=8,pretrained=False).to('cuda',memory_format=torch.channels_last)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,60)
        hist=[]
        best=-1
        best_ep=0
        def save(file,obj):
            tmp=out/(file+'.tmp')
            torch.save(obj,tmp)
            tmp.replace(out/file)
        if (out/'latest.pt').exists():
            ck=torch.load(out/'latest.pt',map_location='cpu',weights_only=True)
            assert ck['signature']==signature
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optimizer'])
            sched.load_state_dict(ck['scheduler'])
            torch.set_rng_state(ck['rng'])
            torch.cuda.set_rng_state(ck['cuda_rng'])
            hist,best,best_ep=ck['history'],ck['best'],ck['best_ep']
        @torch.no_grad()
        def evaluate(a,b):
            model.eval()
            z=torch.cat([model((q.float()-127.5)/127.5) for q in a.split(64)])
            p=z.softmax(1).cpu().numpy()
            truth=np.eye(8)[b.cpu().numpy()]
            return truth,p,float(cross_entropy(z,b)),float(average_precision_score(truth,p))
        for epoch in range(len(hist)+1,61):
            if epoch>21 and epoch-1-best_ep>=15:
                break
            model.train()
            loss_sum=0
            for idx in torch.randperm(len(y),device='cuda').split(64):
                a=(x[idx].float()-127.5)/127.5
                if torch.rand(1).item()<.5:
                    a=a.flip(-1)
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=cross_entropy(model(a),y[idx])
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite training loss')
                loss.backward()
                opt.step()
                loss_sum+=loss.item()*len(idx)
            sched.step()
            _,_,vl,ap=evaluate(vx,vy)
            if ap>best:
                best,best_ep=ap,epoch
                save('best.pt',model.state_dict())
            row=dict(epoch=epoch,train_loss=loss_sum/len(y),val_loss=vl,val_pr_auc=ap,
                     lr=opt.param_groups[0]['lr'],elapsed_seconds=time.time()-meta['started'])
            hist.append(row)
            ck=dict(signature=signature,model=model.state_dict(),optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                    history=hist,best=best,best_ep=best_ep)
            save('latest.pt',ck)
            if epoch%10==0:
                save(f'epoch_{epoch}.pt',ck)
            write(out/'history.json',hist)
            write(out/'progress.json',dict(meta,status='training',**row))
            print(name,seed,row,flush=True)
        model.load_state_dict(torch.load(out/'best.pt',weights_only=True))
        yt,p,loss,ap=evaluate(ex,ey)
        np.savez_compressed(out/'evaluation_predictions.npz',y=yt,p=p,ids=ids[2])
        a,b=yt.argmax(1),p.argmax(1)
        write(out/'confusion.json',confusion_matrix(a,b,labels=list(range(8))).tolist())
        result=dict(meta,status='completed',finished=time.time(),comparison_complete=False,
                    metrics=dict(pr_auc=ap,accuracy=float((a==b).mean()),macro_f1=float(f1_score(a,b,average='macro')),
                                 log_loss=loss,best_epoch=best_ep,epochs=len(hist)),
                    limitations=['Development only. Each seed rotates fabric groups. Near duplicates need review.'])
    except Exception as exc:
        (out/'error.txt').write_text(traceback.format_exc())
        result=dict(meta,status='failed',error=repr(exc),finished=time.time())
        raise
    finally:
        if 'result' in locals():
            write(out/'result.json',result)
            write(out/'progress.json',result)

if __name__=='__main__' and '--train' in sys.argv:
    train(sys.argv[2],int(sys.argv[3]))
