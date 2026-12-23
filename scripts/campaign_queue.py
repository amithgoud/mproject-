"""Single Windows training worker. Restart this file to resume the saved queue."""
import json, os, msvcrt, subprocess, sys, time
from pathlib import Path

root=Path(__file__).resolve().parents[1]
os.chdir(root)
base=root/'artifacts/hypothesis_campaign'
logs=base/'queue_logs'
logs.mkdir(exist_ok=True)
lock=(base/'queue.lock').open('a+b')
lock.seek(0)
if '--handover' in sys.argv:
    token=base/'pause_after_job'
    with token.open('x') as f:
        f.write('refresh campaign jobs')
    while True:
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            break
        except OSError:
            time.sleep(3)
    if token.read_text()!='refresh campaign jobs':
        raise RuntimeError('Pause requested')
    token.unlink()
elif '--continue' in sys.argv or '--pending' in sys.argv:
    while True:
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            break
        except PermissionError:
            time.sleep(5)
else:
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
py=sys.executable
other=str(root/'.venv_campaign/Scripts/python.exe')
jobs=[]
for seed in ['11','22','33']:
    for net in ['mobilenetv3_small_100','convnextv2_atto']:
        jobs.append([net+'_'+seed,py,'pipelines/campaign_vision.py','--train',net,seed])
jobs.append(['image_ood',py,'pipelines/campaign_vision_ood.py'])
for seed in ['11','22','33']:
    for net in ['yolo11s','yolo11x']:
        jobs.append([net+'_'+seed,py,'pipelines/campaign_detector.py','--model',net,'--seed',seed])
worker='pipelines/campaign_tabular_telemetry.py'
jobs.extend([
    ['telemetry_gpu',other,worker,'--stage','gpu'],
    ['telemetry_cpu',other,worker,'--stage','cpu','--models','StatsLR','MultiRocket'],
    ['tabular_cpu',other,worker,'--stage','cpu','--models','LR_raw','LR_eng','CatBoost','LightGBM','ExtraTrees','EBM','RealMLP','HGB','NGBoost'],
    ['tabicl',py,worker,'--stage','cpu','--models','TabICLv2'],
    ['postprocess',other,worker,'--stage','postprocess'],
    ['extra',py,'pipelines/campaign_extra.py'],
    ['chatbot',py,'pipelines/campaign_chatbot.py']])

def save(file,obj):
    path=base/file
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2),encoding='utf8')
    tmp.replace(path)

def state(status,msg):
    save('campaign_state.json',dict(status=status,message=msg,pid=os.getpid(),updated=time.time()))

def execute(args,logname,background=False):
    with (logs/(logname+'.log')).open('a',encoding='utf8') as f:
        f.write('\n'+time.ctime()+' '+str(args)+'\n')
        f.flush()
        proc=subprocess.Popen([args[0],'-u','-X','utf8',*args[1:]],stdout=f,stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW)
    return proc if background else proc.wait()

def inventory():
    if (root/'scripts/campaign_inventory.py').exists():
        execute([py,'scripts/campaign_inventory.py'],'inventory')

research=[
    ['reliability',other,'pipelines/campaign_reliability.py'],
    ['fusion',py,'pipelines/campaign_fusion.py'],
    ['rag',py,'pipelines/campaign_rag.py']]
detectors=[j for j in jobs if j[2].endswith('campaign_detector.py')]
tiles=['tiled',py,'pipelines/campaign_sahi.py']
plan=jobs+research+[tiles]
jobs=plan
if '--research' in sys.argv:
    jobs=research
if '--continue' in sys.argv:
    jobs=research+detectors+[tiles]
if '--detectors' in sys.argv:
    jobs=detectors+[tiles]
if '--pending' in sys.argv:
    from campaign_extension import plan as extension_plan
    jobs=extension_plan()
    save('queue_extension.json',jobs)
if '--repair' in sys.argv:
    jobs=[
        ['retry_lstm',other,worker,'--stage','gpu','--models','LSTM','--seeds','11'],
        ['retry_pcgrad',py,'pipelines/campaign_extra.py','--seeds','11'],
        ['refresh_stacks',other,worker,'--stage','postprocess','--seeds','11']]
save('queue.json',plan)
state('Data integrity checks','Waiting for real image audit')
plot=execute([py,'scripts/campaign_plots.py','--watch'],'plots',True)
try:
    audit=base/'runs/DATA_REAL_VISION_audit'
    while not (audit/'result.json').exists():
        if not (audit/'progress.json').exists() or time.time()-(audit/'progress.json').stat().st_mtime>300:
            if execute([py,'pipelines/campaign_vision.py','--audit'],'audit'):
                raise RuntimeError('Check audit.log')
        time.sleep(4)
    inventory()
    errors=[]
    for i,(job,*args) in enumerate(jobs,1):
        if (base/'pause_after_job').exists():
            state('Paused',job)
            break
        if plot.poll() is not None:
            plot=execute([py,'scripts/campaign_plots.py','--watch'],'plots',True)
        state(f'{i}/{len(jobs)} {job}', 'Loading '+job)
        started=time.time()
        try:
            code=execute(args,job)
        except OSError as exc:
            code=-1
            with (logs/(job+'.log')).open('a') as log:
                print(repr(exc),file=log)
        failures=[p.parent.name for p in (base/'runs').glob('*/result.json')
                  if p.stat().st_mtime>=started and json.loads(p.read_text())['status']=='failed']
        if code or failures:
            errors.append(job)
        with (base/'queue_events.jsonl').open('a') as f:
            print(json.dumps(dict(job=job,start=started,end=time.time(),returncode=code,failed=failures)),file=f)
        inventory()
    else:
        state('Queue ended',f'Jobs requiring review: {errors}. See reports and queue_events.jsonl')
except BaseException as exc:
    state('Interrupted',repr(exc))
    raise
finally:
    if plot.poll() is None:
        plot.terminate()
        plot.wait()
    execute([py,'scripts/campaign_plots.py','--once'],'plots_final')
    inventory()
