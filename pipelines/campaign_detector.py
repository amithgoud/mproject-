"""Matched StitchingNet-Seg detectors on existing campaign_vision.py development folds."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import traceback

import yaml
from campaign_vision import audit_dir, base, data, root, write

RUNS = base/'runs'
SPLIT = 'publisher_train_val_fabric_development_v1'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def copy(src, dst):
    tmp = dst.with_suffix('.tmp')
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def get_split(seed):
    # Do not regenerate the fold. Require exact agreement with all classification workers.
    files = [p for p in RUNS.glob(f'*_seed{seed}/split.json')
             if p.parent.name.startswith(('VIS_CONVNEXT_', 'DATA_REAL_VISION_'))
             and 'yolo11' not in p.parent.name]
    if not files:
        raise FileNotFoundError(f'Run campaign_vision.py for seed {seed} first')
    split = json.loads(files[0].read_text())
    for path in files[1:]:
        if split != json.loads(path.read_text()):
            raise ValueError('Multiple inconsistent vision folds')
    rows = json.loads((audit_dir/'images.json').read_text())
    records = {r['name']:r for r in rows}
    official = {r['sha'] for r in rows if r['split']=='test'}
    seen, groups = set(), set()
    for part in ('train','validation','evaluation'):
        fabric = {records[n]['fabric'] for n in split[part]}
        if not fabric or fabric & groups:
            raise ValueError(f'Invalid fabric holdout for {part}')
        groups.update(fabric)
        for name in split[part]:
            sha = records[name]['sha']
            if sha in official or sha in seen:
                raise ValueError(f'Duplicate or official test content in {name}')
            seen.add(sha)
    return split


def materialize(split, folder):
    # Copies, not links, so a library JPEG repair cannot modify the source dataset.
    images = {}
    names = None
    for source in ['train','val']:
        obj = json.loads((data/f'coco_annotations/coco_{source}.json').read_text())
        cats = {c['id']-1:c['name'] for c in obj['categories']}
        if set(cats)!=set(range(7)) or (names and names!=cats):
            raise ValueError('Unexpected category map')
        names = cats
        by_id = defaultdict(list)
        for a in obj['annotations']:
            by_id[a['image_id']].append(a)
        for img in obj['images']:
            name = img['file_name']
            if name in images:
                raise ValueError(f'Duplicate COCO name {name}')
            images[name] = (img,by_id[img['id']])
    config = dict(path=folder.as_posix(), names=names)
    counts = {}
    for part,key in [('train','train'),('validation','val'),('evaluation','test')]:
        imdir = folder/'images'/part
        lbdir = folder/'labels'/part
        for d in (imdir,lbdir):
            d.mkdir(parents=True,exist_ok=True)
        config[key] = 'images/'+part
        counts[part] = [0]*7
        seen = set()
        for name in split[part]:
            img,anns = images[name]
            src = data/'dataset'/name
            if src.stem in seen or not src.resolve().is_relative_to((data/'dataset').resolve()):
                raise ValueError(f'Invalid image name {name}')
            seen.add(src.stem)
            dest = imdir/src.name
            if not dest.exists() or src.stat().st_size!=dest.stat().st_size:
                copy(src,dest)
            W,H = img['width'],img['height']
            rows = []
            for a in anns:
                x,y,w,h = a['bbox']
                k = a['category_id']-1
                if k not in names or not (0<=x<x+w<=W and 0<=y<y+h<=H):
                    raise ValueError(f'Invalid box {name}')
                counts[part][k]+=1
                rows.append(f'{k} {(x+w/2)/W:.10f} {(y+h/2)/H:.10f} {w/W:.10f} {h/H:.10f}')
            (lbdir/(src.stem+'.txt')).write_text('\n'.join(rows),encoding='ascii')
        if seen != {p.stem for p in imdir.iterdir()}:
            raise ValueError('Unexpected images in fold directory')
    path = folder/'dataset.yaml'
    path.write_text(yaml.safe_dump(config),encoding='utf8')
    write(folder/'box_counts.json',counts)
    return path


def history_row(values):
    stats = {key:float(value) for key,value in values.items()}
    row = dict(epoch=int(stats['epoch']),
               train_loss=sum(v for k,v in stats.items() if k.startswith('train/')),
               val_loss=sum(v for k,v in stats.items() if k.startswith('val/')),
               val_metric_name='mAP50-95',val_metric_value=stats['metrics/mAP50-95(B)'],
               lr=stats['lr/pg0'],metrics=stats)
    if not all(math.isfinite(v) for v in [row['train_loss'],*stats.values()]):
        raise ValueError('Nonfinite YOLO metrics')
    return row


def run(name,seed):
    out = RUNS/f'DATA_REAL_VISION_{name}_seed{seed}'
    result_path, progress = out/'result.json',out/'progress.json'
    if result_path.exists() and json.loads(result_path.read_text())['status']=='completed':
        return True
    config = dict(epochs=60,patience=15,imgsz=320,batch=8,workers=0,device=0,amp=False,
                  optimizer='AdamW',lr0=.001,save=True,plots=True,mosaic=.5,seed=seed,
                  cache=False,exist_ok=True,project=str(out),name='fit')
    meta = dict(hypothesis_id='DATA_REAL_VISION',model=name,seed=seed,split_id=SPLIT,
                started=time.time(),is_synthetic=False,config=config,max_epochs=config['epochs'])
    def report(**row):
        write(progress,dict(meta,status='running',elapsed_seconds=time.time()-meta['started'],**row))
    try:
        report(message='Checking split and preparing detector labels')
        from ultralytics import YOLO
        import ultralytics
        split = get_split(seed)
        weights = root/(name+'.pt')
        manifest = dict(config=config,weights=digest(weights),ultralytics=ultralytics.__version__,
                        annotations=[digest(data/f'coco_annotations/coco_{s}.json') for s in ('train','val')],
                        split=hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest())
        check = out/'manifest.json'
        if check.exists() and json.loads(check.read_text())!=manifest:
            raise ValueError('Different weights, environment, annotations, split or config for resume')
        write(check,manifest)
        write(out/'split.json',split)
        folder = base/'detector_data'/f"{seed}_{manifest['split'][:16]}_{manifest['annotations'][0][:12]}_{manifest['annotations'][1][:12]}"
        dataset = str(materialize(split,folder))
        history_file = out/'history.json'
        history = json.loads(history_file.read_text()) if history_file.exists() else []
        latest,best,done = out/'latest.pt',out/'best.pt',out/'training_complete.json'
        native = out/'fit/weights/last.pt'
        if native.exists() and not latest.exists() and not done.exists():
            # Older callback crashed after Ultralytics had committed its first epoch.
            with (out/'fit/results.csv').open(newline='') as f:
                history = [history_row(row) for row in csv.DictReader(f)]
            if not history:
                raise ValueError('Native checkpoint has no metrics')
            write(history_file,history)
            copy(native.with_name('best.pt'),best)
            copy(native,latest)
            if (out/'result.json').exists():
                copy(out/'result.json',out/'initial_attempt.json')

        def saved(trainer):
            epoch = trainer.epoch + 1
            # Use the same keyed loss mapping Ultralytics writes to results.csv.
            row = history_row(dict(epoch=epoch,**trainer.label_loss_items(trainer.tloss),
                                   **trainer.metrics,**trainer.lr))
            if trainer.best_fitness==trainer.fitness:
                copy(trainer.best,best)
            history[:] = [r for r in history if r['epoch']<epoch]+[row]
            write(history_file,history)
            copy(trainer.last,latest)
            if epoch%10==0:
                copy(latest,out/f'epoch_{epoch}.pt')
            if trainer.stop or epoch>=config['epochs']:
                write(done,dict(epoch=epoch))
            report(**row)
            print(name,seed,row,flush=True)

        if not done.exists():
            model = YOLO(str(latest if latest.exists() else weights))
            model.add_callback('on_model_save',saved)
            if latest.exists():
                model.train(resume=True,data=dataset)
            else:
                model.train(data=dataset,**config)
            del model
            write(done,dict(epoch=history[-1]['epoch']))
        report(message='Evaluating best checkpoint on held-out development fabrics')
        # Ultralytics "test" key maps only to the development evaluation subset.
        # A unique output directory prevents label appends if evaluation is interrupted.
        ev = out/f'eval_{time.time_ns()}'
        val = YOLO(str(best)).val(data=dataset,split='test',batch=config['batch'],imgsz=config['imgsz'],
                                  workers=0,device=0,project=str(out),name=ev.name,plots=True,
                                  save_txt=True,save_conf=True,exist_ok=True)
        per_class = {val.names[int(k)]:dict(ap50=float(val.box.ap50[j]),map50_95=float(val.box.ap[j]))
                     for j,k in enumerate(val.box.ap_class_index)}
        write(out/'class_metrics.json',per_class)
        metrics = dict(map50=float(val.box.map50),map50_95=float(val.box.map),precision=float(val.box.mp),
                       recall=float(val.box.mr),epochs=len(history),inference_ms=float(val.speed['inference']))
        write(out/'metrics.json',metrics)
        result = dict(meta,status='completed',metrics=metrics,finished=time.time(),comparison_complete=False,
                      artifacts=dict(predictions=str(ev/'labels'),best=str(best),latest=str(latest),
                                     data=dataset,curves=str(ev)),
                      limitations=['Development fabrics only. Seeds rotate folds. Near duplicates require review.',
                                   'Predictions use normalized xywh, zero-based class IDs and confidence.'])
    except Exception as e:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        traceback.print_exc()
        result = dict(meta,status='failed',error=repr(e),finished=time.time())
    write(result_path,result)
    write(progress,result)
    return result['status']=='completed'


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',choices=['yolo11s','yolo11x'])
    parser.add_argument('--seed',type=int,choices=[11,22,33])
    args = parser.parse_args()
    outcomes = [run(model,seed) for seed in ([args.seed] if args.seed else [11,22,33])
                for model in ([args.model] if args.model else ['yolo11s','yolo11x'])]
    raise SystemExit(0 if all(outcomes) else 1)
