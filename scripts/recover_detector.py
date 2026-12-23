"""Recover the interrupted local YOLO11s seed 22 trial with a retained backup."""
import json
from pathlib import Path
import shutil
import time
import zipfile

folder=Path(__file__).resolve().parents[1]/'artifacts/hypothesis_campaign/runs/DATA_REAL_VISION_yolo11s_seed22'


def recover():
    import torch
    manifest=json.loads((folder/'manifest.json').read_text())
    latest=folder/'latest.pt'
    if zipfile.is_zipfile(latest):
        raise RuntimeError('A readable latest archive already exists. Refusing to overwrite it.')
    source=folder/'epoch_30.pt'
    with zipfile.ZipFile(source) as archive:
        assert archive.testzip() is None
    # Only use the local checkpoint written by this project.
    ck=torch.load(source,map_location='cpu',weights_only=False)
    assert ck['epoch']==29 and ck['optimizer'] and ck['ema'] is not None
    for field in ['seed','epochs','batch','imgsz']:
        assert ck['train_args'][field]==manifest['config'][field],field
    assert all(torch.isfinite(p).all() for p in ck['ema'].parameters())
    hist=json.loads((folder/'history.json').read_text())
    assert [r['epoch'] for r in hist[:30]]==list(range(1,31))
    results=folder/'fit/results.csv'
    lines=results.read_text().splitlines()
    assert len(lines)>=31 and int(lines[30].split(',')[0])==30
    backup=folder/('interruption_'+str(time.time_ns()))
    for name in ['progress.json','latest.pt','history.json','fit/results.csv','fit/weights/last.pt']:
        target=backup/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(folder/name,target)
    for name in ['latest.pt','fit/weights/last.pt']:
        target=folder/name
        tmp=target.with_suffix('.recover')
        shutil.copyfile(source,tmp)
        tmp.replace(target)
    results.write_text('\n'.join(lines[:31])+'\n')
    (folder/'history.json').write_text(json.dumps(hist[:30],indent=2))
    state=dict(status='recovered',model='yolo11s',seed=22,epoch=30,max_epochs=60,backup=backup.name)
    (folder/'progress.json').write_text(json.dumps(state,indent=2))
    print(state)


if __name__=='__main__':
    recover()
