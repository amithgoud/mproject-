"""Fabric-shift diagnostics from frozen campaign models. No classifier updates."""
import argparse
import hashlib
import io
import json
import time
import traceback
import zipfile

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
import timm
import torch

from campaign_vision import audit_dir, base, data, write

MODEL = 'mobilenetv3_small_100'
RUNS = base/'runs'
NOTES = [
    'The classifier saw all familiar-fabric examples during training. Separation may be optimistic.',
    'The embedding bank, threshold calibration and familiar queries are mutually disjoint.',
    'Validation fabric informed classifier checkpoint selection. It is excluded from evaluation metrics.',
    'The target is unfamiliar fabric, not unseen defect classes. Each fold rotates fabrics.',
    'Development only. Near duplicates remain possible. No independent familiar-fabric holdout.',
]


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def cache_features(source, cache, report):
    split = read(source/'split.json')
    records = {r['name']:r for r in read(audit_dir/'images.json')}
    official = {r['sha'] for r in records.values() if r['split']=='test'}
    groups, hashes, rows = set(), set(), []
    for part in ('train','validation','evaluation'):
        fabrics = {records[n]['fabric'] for n in split[part]}
        if not fabrics or fabrics & groups:
            raise ValueError('Invalid fabric split')
        groups.update(fabrics)
        for n in split[part]:
            row = records[n]
            if row['sha'] in hashes or row['sha'] in official:
                raise ValueError('Split contains duplicate or official test data')
            rows.append(dict(name=n,split=part,fabric=row['fabric'],y=row['y']))
            hashes.add(row['sha'])
    frame = pd.DataFrame(rows)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = timm.create_model(MODEL,pretrained=False,num_classes=8)
    net.load_state_dict(torch.load(source/'best.pt',map_location='cpu',weights_only=True))
    net.to(device).eval()
    cache.mkdir(parents=True,exist_ok=True)
    features = []
    # Checkpoint extraction by chunk. The directory digest includes the split and model.
    with zipfile.ZipFile(io.BytesIO((data/'StitchingNet-Seg.zip').read_bytes())) as archive:
        for offset in range(0,len(rows),512):
            report(f'Loading frozen embeddings {offset}/{len(rows)}')
            path = cache/f'{offset}.npy'
            if not path.exists():
                chunk = []
                for start in range(offset,min(offset+512,len(rows)),64):
                    images = []
                    for row in rows[start:start+64]:
                        name = row['name']
                        image = cv2.imdecode(np.frombuffer(archive.read('dataset/'+name),np.uint8),cv2.IMREAD_COLOR)
                        if hashlib.sha256(image.tobytes()).hexdigest()!=records[name]['sha']:
                            raise ValueError('Image hash mismatch '+name)
                        images.append(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                    x = torch.from_numpy(np.stack(images)).to(device).permute(0,3,1,2)
                    h = net.forward_head(net.forward_features((x.float()-127.5)/127.5),pre_logits=True)
                    chunk.append(h.cpu().numpy())
                tmp = path.with_suffix('.tmp.npy')
                np.save(tmp,np.concatenate(chunk))
                tmp.replace(path)
            features.append(np.load(path))
    return frame,torch.from_numpy(np.concatenate(features)).to(device),net.classifier


def scores_for(frame,h,head,seed,report):
    train = frame.index[frame.split=='train'].to_numpy()
    strata = (frame.fabric+'_'+frame.y.astype(str)).to_numpy()
    bank,queries = train_test_split(train,test_size=.4,stratify=strata[train],random_state=seed)
    cal,familiar = train_test_split(queries,test_size=.5,stratify=strata[queries],random_state=seed)
    frame['role'] = frame.split
    frame.loc[bank,'role'] = 'bank'
    frame.loc[cal,'role'] = 'calibration'
    frame.loc[familiar,'role'] = 'familiar'
    report('Computing normalized 10th-neighbor distance and clipped energy')
    query = frame.index[frame.role!='bank'].to_numpy()
    z = torch.nn.functional.normalize(h,dim=1)
    index = z[bank]
    dist = torch.cat([torch.cdist(v,index).topk(10,largest=False).values[:,-1] for v in z[query].split(256)])
    clip = float(torch.quantile(h[bank],.90))
    logits = head(h[query])
    clipped = head(h[query].clamp(max=clip))
    out = frame.loc[query].copy()
    out['predicted'] = logits.argmax(1).cpu().numpy()
    out['wrong'] = out.predicted!=out.y
    out['msp_uncertainty'] = 1-logits.softmax(1).amax(1).cpu().numpy()
    out['energy'] = -logits.logsumexp(1).cpu().numpy()
    out['react'] = -clipped.logsumexp(1).cpu().numpy()
    out['knn'] = dist.cpu().numpy()
    return out,clip


def analyze(out,scores,method):
    cols = ['msp_uncertainty','energy',method]
    scores = scores.drop(columns=['knn' if method=='react' else 'react']).copy()
    scores.to_csv(out/'scores.csv',index=False)
    familiar = scores.role=='familiar'
    held = scores.role=='evaluation'
    use = familiar | held
    truth = held[use].astype(int)
    thresholds, group_rows, metrics = {}, [], {}
    fig,axes = plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    for col in cols:
        score = scores.loc[use,col]
        fp,tp,_ = roc_curve(truth,score)
        cutoff = float(scores.loc[scores.role=='calibration',col].quantile(.95,interpolation='higher'))
        thresholds[col] = cutoff
        scores[col+'_flag'] = scores[col]>cutoff
        metrics[col] = dict(auroc=float(roc_auc_score(truth,score)),
                            ap=float(average_precision_score(truth,score)),
                            fpr95=float(fp[tp>=.95][0]),
                            familiar_alarm=float(scores.loc[familiar,col+'_flag'].mean()),
                            held_alarm=float(scores.loc[held,col+'_flag'].mean()))
        if scores.loc[held,'wrong'].nunique()==2:
            metrics[col]['held_classifier_error_ap'] = float(average_precision_score(
                scores.loc[held,'wrong'],scores.loc[held,col]))
        axes[0].plot(fp,tp,label=f"{col} {metrics[col]['auroc']:.3f}")
        for (role,fabric,y),group in scores.groupby(['role','fabric','y']):
            group_rows.append(dict(method=col,role=role,fabric=fabric,class_id=y,n=len(group),
                                   mean_score=group[col].mean(),alarm_rate=group[col+'_flag'].mean()))
    axes[0].plot([0,1],[0,1],'k--',lw=.8)
    axes[0].set(xlabel='Familiar false alarm rate',ylabel='Held fabric detection rate',title='Fabric shift ROC')
    axes[0].legend(fontsize=8)
    for mask,label in ((familiar,'Familiar'),(held,'Held fabrics')):
        axes[1].hist(scores.loc[mask,method],bins=35,density=True,alpha=.55,label=label)
    axes[1].axvline(thresholds[method],color='black',ls='--',label='Calibration p95')
    axes[1].set(title='Raw score distribution',xlabel=method,ylabel='Density')
    axes[1].legend(fontsize=8)
    rates = scores.loc[use].groupby('fabric')[method+'_flag'].mean()
    unseen = set(scores.loc[held,'fabric'])
    axes[2].bar(rates.index,rates,color=['darkorange' if f in unseen else 'steelblue' for f in rates.index])
    axes[2].set(title='Held fabrics in orange',xlabel='Fabric',ylabel='Alarm rate',ylim=(0,1))
    fig.suptitle(f'{method.upper()} | Exploratory shift, familiar examples seen by classifier')
    fig.savefig(out/'fabric_shift.png',dpi=140)
    plt.close(fig)
    pd.DataFrame(group_rows).to_csv(out/'by_fabric_class.csv',index=False)
    write(out/'thresholds.json',thresholds)
    write(out/'comparison.json',metrics)
    return metrics[method]


@torch.inference_mode()
def run(seed):
    source = RUNS/f'DATA_REAL_VISION_{MODEL}_seed{seed}'
    pending = {}
    for method in ('knn','react'):
        hid = 'OOD_IMAGE_'+method.upper()
        out = RUNS/f'{hid}_seed{seed}'
        if (out/'result.json').exists() and read(out/'result.json')['status']=='completed':
            continue
        pending[method] = (out,dict(model=MODEL+' '+method,hypothesis_id=hid,seed=seed,
                                     split_id='publisher_train_val_fabric_development_v1',
                                     is_synthetic=False,started=time.time(),comparison_complete=False))
    if not pending:
        return True
    def report(message):
        print(seed,message,flush=True)
        _,(path,meta) = next(iter(pending.items()))
        write(path/'progress.json',dict(meta,status='running',message=message))
    try:
        report('Checking frozen classifier inputs')
        if read(source/'result.json')['status']!='completed':
            raise ValueError('Source classification trial incomplete')
        signature = hashlib.sha256((source/'split.json').read_bytes()+(source/'best.pt').read_bytes()).hexdigest()
        cache = base/'vision_ood_cache'/signature
        frame,h,head = cache_features(source,cache,report)
        scores,clip = scores_for(frame,h,head,seed,report)
        frame.to_csv(cache/'embedding_ids.csv',index=False)
        for method in list(pending):
            out,meta = pending[method]
            report('Summarizing '+method)
            meta['config'] = dict(source=str(source),signature=signature,bank=str(cache),
                                  react_percentile=90,clip=clip,k=10,alarm_percentile=95)
            result = dict(meta,status='completed',metrics=analyze(out,scores,method),limitations=NOTES,
                          finished=time.time(),artifacts=dict(scores=str(out/'scores.csv'),plot=str(out/'fabric_shift.png')))
            write(out/'result.json',result)
            write(out/'progress.json',result)
            del pending[method]
        return True
    except Exception as exc:
        traceback.print_exc()
        for out,meta in pending.values():
            error = dict(meta,status='failed',error=repr(exc),finished=time.time())
            write(out/'result.json',error)
            write(out/'progress.json',error)
            (out/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        return False


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    args = parser.parse_args()
    torch.set_num_threads(4)
    raise SystemExit(0 if all([run(seed) for seed in args.seeds]) else 1)
