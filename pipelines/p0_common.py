"""Common event format for a serial SeamGuard reliability run."""
import json
import os
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/p0'
BASE.mkdir(parents=True,exist_ok=True)


def write_json(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,default=str,indent=2),encoding='utf8')
    for i in range(12):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if i==11:
                raise
            time.sleep(.04*(i+1))


def progress(model,step,total,detail='',**metrics):
    event=dict(model=model,step=int(step),total=int(total),detail=detail,metrics=metrics,
               stage=os.getenv('P0_STAGE','local'),time=time.time(),pid=os.getpid())
    write_json(BASE/'current.json',event)
    with (BASE/'events.jsonl').open('a',encoding='utf8') as log:
        print(json.dumps(event,default=str),file=log)
    print(f'{model} {step}/{total} {detail} {metrics}',flush=True)
