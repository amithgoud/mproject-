"""Read-only evidence checks on saved data, splits and model artifacts."""
import hashlib, json, sys, time, platform
from pathlib import Path
from importlib.metadata import distributions
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parents[1]
base=root/'artifacts/hypothesis_campaign'
runs=base/'runs'
reports=base/'reports'
audit=runs/'DATA_REAL_VISION_audit'

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def emit(key,metrics):
    path=runs/key
    path.mkdir(exist_ok=True)
    obj=dict(model=key,hypothesis_id=key,status='completed',comparison_complete=False,
             finished=time.time(),split_id='available_artifacts',is_synthetic=None,
             metrics=metrics,limitations=['Partial audit of available files only. See reports.'])
    tmp=path/'result.tmp'
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path/'result.json')

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def check():
    df=pd.DataFrame(read(audit/'images.json'))
    names=read(audit/'classes.json')
    df['class']=df.y.map(dict(enumerate(names)))
    df[df.duplicated('sha',keep=False)].to_csv(reports/'duplicate_images.csv',index=False)
    tables=[pd.crosstab(df.fabric,df['class']),pd.crosstab(df.split,df['class'])]
    fig,axes=plt.subplots(2,1,figsize=(12,9),height_ratios=[3,1])
    for ax,t in zip(axes,tables):
        t.to_csv(reports/f'images_by_{t.index.name}.csv')
        ax.imshow(t,cmap='Blues',aspect='auto')
        ax.set_xticks(range(len(t.columns)),t.columns,rotation=15,ha='right')
        ax.set_yticks(range(len(t)),t.index)
        ax.set_ylabel(t.index.name)
        for (i,j),v in np.ndenumerate(t.values):
            ax.text(j,i,str(v),ha='center',va='center',color='white' if v>t.values.max()*.6 else 'black')
    fig.suptitle('StitchingNet-Seg | supplied images before exact deduplication')
    plt.tight_layout()
    plt.savefig(reports/'dataset.png',dpi=120)
    plt.close()
    byname=df.set_index('name')
    checks=[]
    test=df[df.split=='test']
    for path in sorted(runs.glob('*/split.json')):
        s=read(path)
        if not isinstance(s,dict) or not {'train','validation','evaluation'}<=s.keys():
            continue
        subsets=[byname.loc[s[k]] for k in ['train','validation','evaluation']]
        for key in ['sha','fabric','dhash']:
            a,b,c=[set(d[key]) for d in subsets]
            checks.append(dict(run=path.parent.name,field=key,fit_validation=len(a&b),
                               fit_evaluation=len(a&c),validation_evaluation=len(b&c),
                               official_test=len((a|b|c)&set(test[key]))))
    pd.DataFrame(checks).to_csv(reports/'vision_overlap.csv',index=False)
    emit('ENG_SPLIT_INTEGRITY',dict(real_images=len(df),vision_splits_checked=len(checks)//3,
                                   exact_cross_publisher_groups=int((df.groupby('sha').split.nunique()>1).sum())))
    files=[]
    for pattern in ['pipelines/campaign*.py','scripts/campaign*.py']:
        files.extend(root.glob(pattern))
    for pattern in ('*/split.json','*/result.json','*/evaluation_predictions.npz','*/predictions.npz','*/best.pt'):
        files.extend(runs.glob(pattern))
    files=[p for p in files if p.parent.name!='ENG_REPRODUCIBILITY']
    manifest=dict(timestamp=time.time(),python=sys.version,platform=platform.platform(),
                  packages={d.name:d.version for d in distributions()},
                  hashes={p.relative_to(root).as_posix():digest(p) for p in files})
    (reports/f'manifest_{time.time_ns()}.json').write_text(json.dumps(manifest,indent=2))
    emit('ENG_REPRODUCIBILITY',dict(files_hashed=len(files)))

if __name__=='__main__':
    check()
