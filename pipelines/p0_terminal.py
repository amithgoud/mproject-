"""Run the P0 experiments in a dedicated console with a live dashboard."""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
from p0_common import BASE, ROOT, write_json

JOBS={'reliability':'Synthetic lots | 3 chronological windows | 4 defect heads',
      'alarms':'Real ASM | causal prefixes | 86 readings per seam',
      'ensemble':'Synthetic development lots | matched predictions | 3 seeds',
      'vision':'Real StitchingNet-Seg | unseen fabrics AB / DE / GH'}
V2 = 'vision_v2' in sys.argv[1:]
V3 = 'vision_v3' in sys.argv[1:]
PHOTO = 'garments' in sys.argv[1:]
if PHOTO:
    JOBS={'encode':'DINOv3-S/16 | 512 px | front and back views',
          'fit':'Hole and stain screening | linear heads and ensembles'}
if V3:
    JOBS = {'dino2':'DINOv2-S/14 | full fine-tuning | three fabric folds',
            'dino3':'DINOv3-S/16 | joint class and mask training | three folds',
            'compare':'Fixed ensembles | 25 references | 30 matched draws'}
if V2:
    JOBS = {'detector':'YOLO11s | channel order, resolution and center crop',
            'heads':'Frozen DINOv2 + DINOv3 | adaptation and ensemble',
            'anomaly':'Dinomaly | normal calibration and held fabrics',
            'repeat':'DINO heads | 30 reference draws on six fabrics',
            'rf':'RF-DETR Nano | native attention | YOLO fusion | 3 folds'}
C='\033[38;5;215m'
T='\033[38;5;115m'
D='\033[38;5;245m'
R='\033[0m'
start=time.time()


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf8'))
    except (OSError,ValueError):
        return {}


def frame(jobs,stage,state,details):
    width,height=shutil.get_terminal_size((120,38))
    w=max(36,min(138,width-6))
    left=' '*max(1,(width-w)//2)
    lines=[]
    def line(s='',color=''):
        lines.append(left+color+str(s)[:w]+R+'\033[K')
    line('SEAMGUARD   /   WHOLE GARMENTS' if PHOTO else 'SEAMGUARD   /   VISION V3' if V3 else 'SEAMGUARD   /   VISION V2' if V2 else 'SEAMGUARD   /   P0     •     RELIABILITY LAB',C)
    line('─'*w,D)
    line('  '+state.upper()+'    /    '+time.strftime('%H:%M:%S',time.gmtime(time.time()-start))+' elapsed     /    '+time.strftime('%H:%M:%S'),T)
    line()
    for i,name in enumerate(jobs,1):
        label=details.get(name,'waiting')
        line(f'  {i:02}   {name.upper():14}   {label:11}  {JOBS[name]}',C if name==stage else T if label=='complete' else D)
    line()
    row=read(BASE/'current.json')
    if row.get('stage')==stage and row.get('time',0)>=start:
        line('  '+str(row['model']),C)
        line('  '+str(row['detail']))
        n,m=row['step'],max(1,row['total'])
        f=min(1,max(0,n/m))
        length=min(85,w-26)
        filled=int(length*f)
        line('  '+'█'*filled+'░'*(length-filled)+f'  {n}/{m}  {100*f:5.1f}%',T)
        line()
        metrics=row['metrics']
        for k,v in metrics.items():
            value=f'{v:.6f}' if isinstance(v,float) else str(v)
            line(f'  {k:24} {value}')
    else:
        line('  '+('Preparing data and loading dependencies…' if stage else 'See the saved reports and trial logs.'),C)
    line()
    line('─'*w,D)
    line('  RECENT EVENTS',C)
    with (BASE/'events.jsonl').open('rb') as f:
        f.seek(max(0,f.seek(0,2)-24000))
        rows=f.read().splitlines()
    for raw in rows[-max(1,min(10,height-len(lines)-5)):]:
        try:
            e=json.loads(raw)
            if e['time']>=start:
                line('  '+time.strftime('%H:%M:%S',time.localtime(e['time']))+'    '+str(e['model'])+f"   {e['step']}/{e['total']}   "+str(e['detail']),D)
        except ValueError:
            pass
    line()
    line('  '+str(BASE)+'    •    checkpoints / predictions / plots',T)
    line('  Keep this terminal open until the queue finishes.' if stage else '  Finished. Press Enter to close.',D)
    sys.stdout.write('\033[H'+'\n'.join(lines[:height-1])+'\033[J')
    sys.stdout.flush()


def main():
    if os.name=='nt':
        kernel=ctypes.windll.kernel32
        handle=kernel.GetStdHandle(-11)
        mode=ctypes.c_ulong()
        kernel.GetConsoleMode(handle,ctypes.byref(mode))
        kernel.SetConsoleMode(handle,mode.value|4)
        kernel.SetConsoleTitleW('SeamGuard  |  Whole garments' if PHOTO else 'SeamGuard  |  Vision V3' if V3 else 'SeamGuard  |  Vision V2' if V2 else 'SeamGuard  |  P0 reliability lab')
    print('\033[?25l\033[2J',end='')
    (BASE/'events.jsonl').touch()
    progress={}
    jobs=sys.argv[2 if V2 or V3 or PHOTO else 1:] or list(JOBS)
    def refresh(stage,state):
        write_json(BASE/'queue.json',dict(start=start,time=time.time(),stage=stage,state=state,progress=progress,pid=os.getpid()))
        frame(jobs,stage,state,progress)
    for name in jobs:
        assert name in JOBS
        progress[name]='running'
        refresh(name,'working')
        with (BASE/(name+'.log')).open('a',encoding='utf8') as log:
            print(time.ctime(),file=log,flush=True)
            command=['pipelines/vision_v2.py',name] if V2 else [f'pipelines/p0_{name}.py']
            if V3:
                command=['pipelines/vision_v3.py',name]
            if PHOTO:
                command=['pipelines/garments.py',name]
            worker=subprocess.Popen([sys.executable,'-u','-X','utf8',*command],
                      cwd=ROOT,env=dict(os.environ,P0_STAGE=name,MPLBACKEND='Agg',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3'),
                      stdout=log,stderr=subprocess.STDOUT)
            while worker.poll() is None:
                frame(jobs,name,'working',progress)
                time.sleep(.35)
            progress[name]='complete' if worker.returncode==0 else 'failed'
    refresh(None,'finished' if 'failed' not in progress.values() else 'review errors')
    print('\033[?25h',end='',flush=True)
    if sys.stdin.isatty():
        input()


if __name__=='__main__':
    main()
