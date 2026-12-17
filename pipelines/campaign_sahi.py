"""Matched whole-frame vs SAHI-style slicing. No new training or official test access."""
import argparse
import json
import time
import traceback

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchvision.ops import batched_nms, box_iou
from ultralytics import YOLO
from ultralytics.utils.metrics import _match_iou, ap_per_class
import yaml

from campaign_detector import RUNS, SPLIT, digest, get_split, write


def merge(parts):
    boxes = torch.cat(parts)
    keep = batched_nms(boxes[:,:4],boxes[:,4],boxes[:,5].long(),.7)[:300]
    return boxes[keep]


def infer(model, image):
    if image.shape[:2]!=(224,224):
        raise ValueError('Expected 224 px source')
    corners = [(x,y) for x in (0,96) for y in (0,96)]
    tiles = [image[y:y+128,x:x+128] for x,y in corners]
    def predict(images):
        values = model.predict(source=images,device=0,imgsz=320,conf=.001,iou=.7,max_det=300,
                               verbose=False,save=False,rect=False)
        return [v.boxes.data.cpu().clone() for v in values]
    start = time.perf_counter()
    whole = predict([image])[0]
    tick = time.perf_counter()
    pieces = predict(tiles)
    for (x,y),boxes in zip(corners,pieces):
        boxes[:,:4] += torch.tensor([x,y,x,y])
    tiled = merge([whole,*pieces])
    end = time.perf_counter()
    return dict(whole=whole.tolist(),tiled=tiled.tolist(),
                whole_ms=1000*(tick-start),tiled_ms=1000*(end-start))


def evaluate(records,mode):
    all_tp,conf,classes,labels = [],[],[],[]
    for row in records:
        truth = torch.tensor(row['truth'],dtype=torch.float32).reshape(-1,5)
        boxes = torch.tensor(row[mode],dtype=torch.float32).reshape(-1,6)
        iou = box_iou(truth[:,1:],boxes[:,:4])
        correct_class = truth[:,0,None]==boxes[:,5]
        matched = _match_iou((iou*correct_class).numpy(),np.linspace(.50,.95,10))
        all_tp.append(matched)
        conf.append(boxes[:,4].numpy())
        classes.append(boxes[:,5].numpy())
        labels.append(truth[:,0].numpy())
    stats = ap_per_class(*[np.concatenate(group) for group in (all_tp,conf,classes,labels)])
    aps,ids = stats[5:7]
    summary = dict(map50=float(aps[:,0].mean()),map50_95=float(aps.mean()),
                   precision=float(stats[2].mean()),recall=float(stats[3].mean()),
                   median_ms=float(np.median([row[mode+'_ms'] for row in records])))
    return summary,dict(zip(ids,aps.mean(axis=1)))


def summarize(records,out,names):
    rows = []
    result = {}
    for mode in ['whole','tiled']:
        metrics,ap = evaluate(records,mode)
        result.update({mode+'_'+key:val for key,val in metrics.items()})
        for k,val in ap.items():
            rows.append(dict(mode=mode,label=names[int(k)],map50_95=val))
    result['delta_map50_95'] = result['tiled_map50_95']-result['whole_map50_95']
    table = pd.DataFrame(rows)
    table.to_csv(out/'class_ap.csv',index=False)
    pd.DataFrame([dict(name=r['name'],fabric=r['name'][0],objects=len(r['truth']),
                       whole_ms=r['whole_ms'],tiled_ms=r['tiled_ms'],
                       whole_boxes=len(r['whole']),tiled_boxes=len(r['tiled'])) for r in records]
                 ).to_csv(out/'per_image.csv',index=False)
    fig,ax = plt.subplots(figsize=(10,5),layout='constrained')
    table.pivot(index='label',columns='mode',values='map50_95').plot.barh(ax=ax)
    ax.set(xlabel='AP50–95',ylabel='',title='Whole image vs whole image + overlapping crops')
    fig.savefig(out/'slicing.png',dpi=140)
    plt.close(fig)
    return result


def run(name,seed):
    detector = RUNS/f'DATA_REAL_VISION_{name}_seed{seed}'
    out = RUNS/f'VIS_SAHI_{name}_seed{seed}'
    if (out/'result.json').exists() and json.loads((out/'result.json').read_text())['status']=='completed':
        return True
    info = dict(hypothesis_id='VIS_SAHI',seed=seed,model=name+' + slicing',started=time.time(),
                is_synthetic=False,split_id=SPLIT,comparison_complete=False)
    def report(message):
        print(name,seed,message,flush=True)
        write(out/'progress.json',dict(info,status='running',message=message))
    try:
        report('Checking matched detector fold')
        source = json.loads((detector/'result.json').read_text())
        if source['status']!='completed':
            raise ValueError('Complete detector training first')
        split = get_split(seed)
        if split!=json.loads((detector/'split.json').read_text()):
            raise ValueError('Detector split changed')
        config = yaml.safe_load(open(source['artifacts']['data'],encoding='utf8'))
        from pathlib import Path
        folder = Path(config['path'])
        checkpoint = detector/'best.pt'
        info['config'] = dict(detector=str(checkpoint),sha256=digest(checkpoint),tile=128,overlap=32,
                              conf=.001,nms=.7,imgsz=320,max_det=300)
        manifest = out/'config.json'
        if manifest.exists() and json.loads(manifest.read_text())!=info['config']:
            raise ValueError('Detector changed since slicing began')
        write(manifest,info['config'])
        model = YOLO(str(checkpoint))
        records = []
        ids = split['evaluation']
        for i in range(0,len(ids),32):
            part = out/f'batch_{i:05d}.json'
            report(f'Evaluation images {i}/{len(ids)}')
            if not part.exists():
                batch = []
                for item in ids[i:i+32]:
                    stem = Path(item).stem
                    image = cv2.imread(str(folder/config['test']/Path(item).name))
                    yolo = folder/'labels/evaluation'/(stem+'.txt')
                    truth = []
                    for line in yolo.read_text().splitlines():
                        k,x,y,w,h = map(float,line.split())
                        truth.append([int(k),224*(x-w/2),224*(y-h/2),224*(x+w/2),224*(y+h/2)])
                    batch.append(dict(name=item,truth=truth,**infer(model,image)))
                write(part,batch)
            subset = json.loads(part.read_text())
            if [r['name'] for r in subset]!=ids[i:i+32]:
                raise ValueError('Evaluation order changed')
            records.extend(subset)
        result = dict(info,status='completed',metrics=summarize(records,out,config['names']),
                      finished=time.time(),artifacts=str(out),
                      limitations=['Custom SAHI-style 2x2 tiling, no external SAHI library.',
                                   'Both modes use matched predict settings. Use paired baseline here, not trainer validation.',
                                   'Development fabrics only. CPU transfers and merge included, image loading excluded.'])
    except Exception as exc:
        traceback.print_exc()
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        result = dict(info,status='failed',finished=time.time(),error=repr(exc))
    write(out/'result.json',result)
    write(out/'progress.json',result)
    return result['status']=='completed'


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',choices=['yolo11s','yolo11x'])
    parser.add_argument('--seed',type=int,choices=[11,22,33])
    args = parser.parse_args()
    runs = [run(model,seed) for seed in ([args.seed] if args.seed else [11,22,33])
            for model in ([args.model] if args.model else ['yolo11s','yolo11x'])]
    raise SystemExit(0 if all(runs) else 1)
