"""Regenerate manuscript figures and the RF-DETR evidence supplement from local runs."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
out=root/'paper'
out.mkdir(exist_ok=True)
base=root/'docs/vision_v2'
h=root/'artifacts/hypothesis_campaign/runs'
rows=[]
epochs=[]
for seed in (11,22,33):
    f=h/f'VIS_RFDETR_seed{seed}'
    d=json.loads((f/'result.json').read_text())
    e=json.loads((f/'history.json').read_text())
    w=json.loads((h/f'VIS_WBF_seed{seed}/result.json').read_text())
    assert d['status']==w['status']=='completed'
    assert d['metrics']['map50']==w['metrics']['det_map50']
    rows.append(dict(seed=seed,epochs=len(e),best=d['metrics']['best_epoch'],**w['metrics']))
    for a in e:
        epochs.append(dict(seed=seed,epoch=a['epoch'],loss=a['train_loss'],lr=a['lr'],val_map=a['val_metric_value']))
r=pd.DataFrame(rows)
r.to_csv(out/'RF_comparison.csv',index=False)
pd.DataFrame(epochs).to_csv(out/'RF_training.csv',index=False)
print(r.mean().round(6))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b7c6cf','text.color':'#173451','axes.labelcolor':'#173451','xtick.color':'#173451','ytick.color':'#173451'})
colors=['#163b5d','#d16a27','#0b827a','#854963']
def save(fig,key):
    fig.tight_layout()
    fig.savefig(out/(key+'.png'),dpi=240,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
a=pd.read_csv(base/'repeat_folds.csv')
b=a.groupby(['fabric','method']).accuracy.mean().unstack()*100
b.to_csv(out/'fabric_accuracy_percent.csv')
fig,ax=plt.subplots(figsize=(8,3.1))
for i,k in enumerate(['DINOv2','DINOv3','concat','mean']):
    ax.plot(b.index,b[k],marker=['o','s','^','D'][i],ls=['--',':','-','-.'][i],color=colors[i],label=['DINOv2','DINOv3','Combined features','Mean scores'][i])
ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),fontsize=9,frameon=False)
ax.grid(axis='y',alpha=.25)
ax.set(xlabel='Held fabric group',ylabel='Accuracy (%)',ylim=(40,71))
save(fig,'fabric')
fig,axes=plt.subplots(1,2,figsize=(8,3.2))
for i,(seed,g) in enumerate(pd.DataFrame(epochs).groupby('seed')):
    for ax,y in zip(axes,['loss','val_map']):
        ax.plot(g.epoch,g[y],label=['AB','DE','GH'][i],color=colors[i],ls=['-','--','-.'][i])
        ax.grid(alpha=.2)
        ax.set_xlabel('Epoch')
axes[0].set_ylabel('RF-DETR training loss')
axes[1].set_ylabel('Validation mAP50–95')
axes[0].legend(frameon=False)
save(fig,'learning')
a=pd.read_csv(root/'docs/p0/alarms.csv')
fig,ax=plt.subplots(figsize=(8,3.25))
for i,(k,g) in enumerate(a.groupby('budget')):
    ax.scatter(g.false_per_1000_normal/10,g.recall*100,c=colors[i],marker=['o','^','s'][i],label=f'{k:.0%} calibration budget',s=42)
ax.axvspan(0,5,ymin=20/24,color='#b5e1ce')
ax.text(2.5,92,'Target',fontsize=8,ha='center')
ax.grid(alpha=.2)
ax.set(xlabel='Normal seams flagged (%)',ylabel='Anomalies detected (%)',xlim=(0,48),ylim=(70,94))
ax.legend(frameon=False,loc='upper right',fontsize=9)
save(fig,'alarms')
a=pd.read_csv(root/'docs/p0/reliability.csv')
fig,ax=plt.subplots(figsize=(8,3.1))
for i,(k,g) in enumerate(a.groupby('policy')):
    ax.scatter(g.review_pct,g.caught_or_reviewed_pct,marker=['o','s','D','^','v','x'][i],color=(colors+['#866e2d','#5c66a2'])[i],label=k,s=32)
ax.axhline(90,ls=':',color='#465865')
ax.axvline(25,ls=':',color='#465865')
ax.grid(alpha=.16)
ax.set(xlabel='Decision referrals (%)',ylabel='Alerted or referred (%)',ylim=(0,103))
ax.legend(loc='lower right',frameon=False,ncol=2,fontsize=9)
save(fig,'review')
matrix=np.zeros((8,8),int)
labels=['Normal','Skipped','Overlap','Broken','Pinched','Crooked','Sagging','Stain']
for seed in (11,22,33):
    a=np.load(root/f'artifacts/vision_v2/predictions{seed}.npz')
    np.add.at(matrix,(a['y'],a['concat'].argmax(1)),1)
assert matrix.sum()==4089 and matrix[1:,0].sum()==913
pd.DataFrame(matrix,index=labels,columns=labels).to_csv(out/'confusion_first_draw.csv',index_label='Actual / predicted')
fig,ax=plt.subplots(figsize=(8.4,4.2))
ax.imshow(matrix/matrix.sum(axis=1,keepdims=True),cmap='Blues',aspect='auto',vmin=0,vmax=1)
for i,j in np.ndindex(matrix.shape):
    ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>.49*matrix[i].sum() else '#153754',fontsize=11)
ax.set_xticks(range(8),labels,fontsize=9)
ax.set_yticks(range(8),labels)
ax.set_xlabel('Predicted class')
ax.set_ylabel('Actual class')
save(fig,'confusion')
fig,ax=plt.subplots(figsize=(9,3.6))
ax.set(xlim=(0,9),ylim=(0,3.6))
ax.axis('off')
for i,(a,b,c) in enumerate([('Process settings','Tabular predictors','Four defect risks'),('Sensor readings','Sequence models','Alarm history'),('Seam photograph','Visual models','Classes and regions'),('Manual question','Evidence retrieval','Answer or refusal')]):
    y=3.2-.83*i
    for k,(x,txt) in enumerate([(1.1,a),(3.55,b),(6.02,c)]):
        ax.add_patch(plt.Rectangle((x-1.04,y-.29),2.08,.58,color=['#e0ebef','#163b5d','#dbf1ea'][k]))
        ax.text(x,y,txt,va='center',ha='center',fontsize=10,color='white' if k==1 else '#163b5d')
        ax.annotate('',xy=(x+1.43,y),xytext=(x+1.04,y),arrowprops={'arrowstyle':'->','color':'#1e6671'})
ax.add_patch(plt.Rectangle((7.46,.42),1.49,3.07,color='#fae9d8'))
ax.text(8.2,1.97,'Inspector\nreview\n\nRecord or\nescalate',ha='center',va='center',fontsize=12,color='#78400b')
save(fig,'system')
