"""Build a read-only local scorecard from saved experiments. Run from repo root."""
from pathlib import Path
import json, re, math
from collections import defaultdict
import pandas as pd

H=Path('artifacts/hypothesis_campaign')
P=Path('artifacts/presentation')
OUT=Path('docs')
records=[]
def add(section,name,split,status,metrics,source):
    flat=pd.json_normalize(metrics or {}).iloc[0].to_dict() if metrics else {}
    numbers={k:float(v) for k,v in flat.items() if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)}
    records.append((section,str(name),str(split),str(status),numbers,str(source).replace('\\','/')))

def load(p):
    return json.loads(p.read_text(encoding='utf8'))

def build():
    p=OUT/'vision_v3/summary.csv'
    if p.exists():
        for a in pd.read_csv(p).to_dict('records'):
            add('Vision V3',a['method'],'8 classes / matched six-fabric queries / 30 draws','completed',a,p)
    for task,protocol in [('repeat','8 classes / six fabrics / 25 normal references / 30 draws'),
                          ('anomaly','Dinomaly / three folds / validation thresholds'),
                          ('detector','YOLO image flags / paired real crops / confidence 0.15')]:
        p=OUT/'vision_v2'/f'{task}_summary.csv'
        for a in pd.read_csv(p).to_dict('records'):
            add('Vision V2 '+task,a['method'],protocol,'completed',a,p)
    paths={p.parent.name:p for p in sorted((H/'runs').glob('*/result.json'))}
    for p in sorted((H/'blocked_retry').glob('20*/*/result.json')):
        if p.parent.name not in paths or load(paths[p.parent.name])['status']!='completed':
            paths[p.parent.name]=p
    for key,p in paths.items():
        r=load(p)
        name=re.sub('_seed[0-9]+$','',key)
        section=name.split('_')[0]
        if name.startswith('DATA_REAL_VISION'):
            section='VIS'
        if name=='RAG_MINERU_offline_v1':
            name+=' (original attempt, see MinerU2.5 retry)'
        protocol=re.sub(r'^tab_dev_lots_(11|22|33)$','tab_dev_lots',r.get('split_id',''))
        add(section,name,protocol+(' / synthetic' if r.get('is_synthetic') else ''),r['status'],r.get('metrics'),p)
    p=H/'blocked_retry/mineru/comparison.csv'
    for a in pd.read_csv(p).to_dict('records'):
        add('RAG',a['model'],'parser retry / synthetic pages','completed',a,p)
    for kind in ('causal_rl','bandit_retry'):
        p=H/kind/'results.json'
        for a in load(p):
            if kind=='causal_rl' and a.get('section')!='causal':
                continue
            add(kind,a.get('model','unknown'),a.get('treatment','bandit')+' / synthetic',a.get('status','completed'),a,p)
    for a in load(H/'historical_baselines.json')['entries']:
        if a['metrics']:
            add('Large',a['model'],a['section']+(' / synthetic' if a['metrics'].get('is_synthetic') else ' / real'),'completed',a['metrics'],a['source'])
    for k,model,split,default in [
        ('tabular_benchmark_results','model','split','synthetic'),('tabular_benchmark_cv','model','split','synthetic'),
        ('telemetry_benchmark','model','','synthetic'),('telemetry_real_asm_benchmark','model','split_mode','ASM'),
        ('vision_benchmark','model','task','synthetic'),('ood_benchmark','detector','','synthetic'),
        ('dg_3axis_matrix','method','axis','synthetic'),('bo_optimization_benchmark','method','','synthetic'),
        ('fusion_modes_eval','mode','subset','synthetic'),('calibration_comparison','calibrator','head','synthetic'),
        ('ensemble','model','','synthetic development'),('reliability','model','policy','synthetic rolling'),
        ('vision','model','k','six fabrics / references'),('matched100','model','k','five fabrics / references'),
        ('alarms','method','budget','ASM / calibration budget')]:
        p=OUT/'p0'/f'{k}.csv'
        if not p.exists():
            p=next(P.rglob(k+'.csv'))
        for a in pd.read_csv(p).to_dict('records'):
            s=str(a.get('status','ok'))
            if s=='nan' and pd.notna(a.get('macro_pr_auc')):
                s='ok'
            add(('P0 ' if p.parent.name=='p0' else '')+k,a[model],default+' '+str(a.get(split,'')),
                'completed' if s=='ok' else s.split(':')[0][:38],a,p)
    p=next(P.rglob('rag_4gate_eval.csv'))
    a=pd.read_csv(p)
    add('RAG','Manual pipeline','synthetic manual suite','completed',dict(pass_rate=a.correct_behaviour.mean(),cases=len(a)),p)

def save():
    groups=defaultdict(list)
    for section,name,split,status,m,p in records:
        groups[section,name,split,status].append((m,p))
    rows=[]
    for key,items in sorted(groups.items()):
        section,name,split,status=key
        vals=pd.DataFrame([m for m,p in items])
        scores=vals.mean().dropna().to_dict() if status in ('completed','ceiling') else {}
        scores.pop('seed',None)
        priority='accuracy macro_f1 map50 map50_95 whole_map50 tiled_map50 wbf_map50 mean_iou defect_iou image_ap image_auroc pixel_ap_binned macro_pr_auc pr_auc mean_ap macro_roc_auc pr_auc_mean AP Brier misses fp review_pct recall fpr false_per_1000_normal test_after_perplexity pass_rate effect_rmse expected_regret auroc defect_pr_auc'.split()
        ordered=sorted(scores,key=lambda k:priority.index(k) if k in priority else len(priority))
        display=' · '.join(f'{k} {scores[k]:.5g}' for k in ordered[:5]) or '—'
        rows.append(dict(section=section,experiment=name,protocol=split,status=status,records=len(items),highlights=display,
            mean_metrics=json.dumps(scores,sort_keys=True),sources=' | '.join(dict.fromkeys(p for m,p in items))))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'MODEL_SCORES.csv',index=False,encoding='utf-8-sig')
    html=table.iloc[:,:6].to_html(index=False,border=0)
    (OUT/'MODEL_SCORES.html').write_text("""<!doctype html><meta charset=utf-8><title>SeamGuard model scores</title>
<style>body{font:15px system-ui;color:#e8e8ea;background:#15191f;margin:3%}td,th{padding:10px;border-bottom:1px solid #35414c;text-align:left;overflow-wrap:anywhere}th{position:sticky;top:0;background:#284045}table{border-collapse:collapse;width:100%;font-size:13px}input,select{padding:10px;border-radius:6px}a,b{color:#ffb26f}td:last-child{color:#a8e4d0;width:31%}</style>
<h1>SeamGuard / Model results</h1>
<p>Search by name, task or metric. Compare like protocols only. Each row averages available numeric results within the same experiment and split label. Records can be runs or precomputed summaries. Repeated seeds can share evaluation data.</p>
<p><b>Accuracy</b> measures correct classes. AP measures ranking, mAP50 measures localization and IoU measures overlap. Fractions use 0–1 except explicit counts, percentages and other units. Lower Brier, loss, error and perplexity are better. A dash means no numeric result. Failed and blocked attempts have no score. P0 vision accuracy is eight-class for DINOv3 center and binary for banks and prototype.</p>
<input id=q placeholder="Search e.g. YOLO or TEL"><select id=s><option value="">All statuses</option><option>completed</option><option>failed</option><option>blocked</option></select> <span id=count></span> · <a href="MODEL_SCORES.csv">Full numeric metrics and source paths</a>"""+html+"""
<script>const q=document.querySelector('#q'),s=document.querySelector('#s');function update(){let n=0;for(const r of document.querySelectorAll('tbody tr')){r.hidden=!r.textContent.toLowerCase().includes(q.value.toLowerCase())||(s.value&&s.value!==r.cells[3].textContent);if(!r.hidden)n++}document.querySelector('#count').textContent=n+' rows'}q.oninput=s.onchange=update;update()</script>""",encoding='utf8')
    print(table.status.value_counts())
    print(table[table.section.isin(['VIS','AD'])][['experiment','highlights']].to_string(index=False))

if __name__=='__main__':
    build()
    save()
