"""One campaign only. Publish completed detector families as aggregate Markdown tables."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/hypothesis_campaign'
REMOTE='https://github.com/amithgoud/mproject-.git'
MODELS=('yolo11s','yolo11x')


def git(*args):
    return subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),*args],
        cwd=ROOT,text=True,timeout=120,env={**os.environ,'GIT_TERMINAL_PROMPT':'0'}).strip()


def report(group):
    tiled=group=='tiled'
    prefix='VIS_SAHI' if tiled else 'DATA_REAL_VISION'
    keys=['whole_map50_95','tiled_map50_95'] if tiled else ['map50','map50_95','precision','recall']
    lines=['# StitchingNet-Seg development | '+group,'',
           'Exploratory comparisons on held-out fabrics. Seeds 11, 22 and 33 use AB, DE and GH respectively. The publisher test partition remains reserved.','',
           '| Model | Seed | '+' | '.join(keys)+' |','|---|---|'+'---|'*len(keys)]
    for name in MODELS if tiled else [group]:
        for seed in (11,22,33):
            path=BASE/f'runs/{prefix}_{name}_seed{seed}/result.json'
            if not path.exists():
                return None
            r=json.loads(path.read_text())
            if r['status']!='completed':
                return None
            values=[float(r['metrics'][k]) for k in keys]
            if not all(math.isfinite(v) and 0<=v<=1 for v in values):
                raise ValueError('Invalid metric range')
            lines.append(f'| {name} | {seed} | '+' | '.join(f'{v:.5f}' for v in values)+' |')
    return '\n'.join(lines)+'\n'


def publish(group,body):
    target=f'docs/campaign_{group}.md'
    if git('branch','--show-current')!='main' or git('remote','get-url','--push','--all','origin')!=REMOTE:
        raise RuntimeError('Branch or destination changed')
    if git('status','--porcelain','--',target) or git('diff','--cached','--name-only'):
        raise RuntimeError('Local changes require review')
    if git('ls-remote','origin','refs/heads/main').split()[0]!=git('rev-parse','HEAD'):
        raise RuntimeError('Remote differs from local HEAD')
    with (ROOT/target).open('x',encoding='utf8') as f:
        f.write(body)
    git('add','--',target)
    git('commit','--only','-m','Report matched development results for '+group,'--',target)
    sha=git('rev-parse','HEAD')
    git('push','origin',sha+':refs/heads/main')
    print(group,sha,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch-publish',type=int,metavar='QUEUE_PID')
    args=parser.parse_args()
    pending=[*MODELS,'tiled']
    while True:
        state=json.loads((BASE/'campaign_state.json').read_text())
        if args.watch_publish and state['pid']!=args.watch_publish:
            break
        for group in pending.copy():
            body=report(group)
            if body and args.watch_publish:
                publish(group,body)
                pending.remove(group)
            elif not args.watch_publish:
                print(body or group+' pending')
        if not args.watch_publish or not pending or state['status'] in ('Queue ended','Interrupted','Paused'):
            break
        if time.time()-state['updated']>86400:
            break
        time.sleep(60)
