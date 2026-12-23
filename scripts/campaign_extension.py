"""One serial continuation plan shared by inventory and the Windows queue."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/hypothesis_campaign'
TAB='DRIFT_ADWIN REG_TABICLV2 TAB_REFERENCE_FTTRANSFORMER TAB_REFERENCE_TABM DG_SWAD TEL_TS2VEC TEL_MOMENT TAB_TABPFN35'.split()
RAG=['RAG_HYBRID','RAG_QWEN_EMBED','RAG_QWEN_RERANK','RAG_COLQWEN','RAG_MINICHECK','RAG_QWEN3_GENERATOR','RAG_MINERU']
VISION={'dino':'VIS_DINOV3_CLASSIFIER','rf':'VIS_RFDETR','df':'VIS_DEIM_DFINE','mask':'VIS_MASK2FORMER','wbf':'VIS_WBF'}
MAP={
    'campaign_decisions.py':['RECOURSE_SCM','RECOURSE_PROBABILISTIC','RECOURSE_MODEL_ROBUST'],
    'campaign_search.py':['BO_SCBO','BO_SAASBO','BO_SMAC3','BO_CALIBRATED_SURROGATE'],
    'campaign_pending_rag.py':RAG,
    'campaign_pending_tabular.py':TAB,
    'campaign_pending_vision.py':['DATA_DRAEM_AUG','AD_DRAEM','AD_KNOWN_UNKNOWN_FUSION'],
    'campaign_anomaly_external.py':['AD_EFFICIENTAD','AD_ANOMALYDINO','AD_DINOV3'],
}
VARIANTS={'AD_DRAEM_LOCAL':'AD_DRAEM','DATA_DRAEM_AUG_RECT':'DATA_DRAEM_AUG'}
VARIANTS.update({'VIS_DFINE_NO_DEIM':'VIS_DEIM_DFINE','AD_ANOMALYDINO_LOCAL':'AD_ANOMALYDINO',
                 'AD_EFFICIENTAD_LOCAL':'AD_EFFICIENTAD','AD_DINOV3_LOCAL':'AD_DINOV3'})
NOTES={
    'AD_EFFICIENTAD':'Exploratory DINO teacher variant, not official EfficientAD.',
    'AD_ANOMALYDINO':'Local rotated kNN variant, no PCA.',
    'AD_DINOV3':'Feature baseline only. Official adapter and AACM require separate validation.',
    'AD_DRAEM':'Local reconstruction and segmentation variant.',
    'DATA_DRAEM_AUG':'Rectangle corruption ablation.',
    'VIS_DEIM_DFINE':'D-FINE branch only. DEIM remains a separate comparison.',
    'RAG_MINERU':'Requires pre-extracted local pages and reference checks.',
    'TAB_TABPFN35':'Requires authorized model weights.',
    'TEL_TS2VEC':'Local implementation. Check per-trial limitations.',
    'DG_SWAD':'Local averaging variant.',
    'BO_SAASBO':'MAP approximation in six dimensions, exploratory only.',
    'BO_SCBO':'Finite-pool trust-region Thompson sampling.',
    'BO_SMAC3':'SMAC suggestions snapped to the nearest unused candidate.',
    'ENG_PROMOTION':'Offline shadow comparison on simulated records only.',
    'FUSION_STACKING':'Existing synthetic branches only.'
}


def plan():
    py=str(ROOT/'.venv/Scripts/python.exe')
    other=str(ROOT/'.venv_campaign/Scripts/python.exe')
    tasks=[[job,other,'pipelines/campaign_pending_tabular.py','--jobs',job] for job in TAB]
    tasks.extend([['interventions',py,'pipelines/campaign_decisions.py'],
                  ['manual_comparisons',py,'pipelines/campaign_pending_rag.py'],
                  ['search',py,'pipelines/campaign_search.py']])
    for seed in ('11','22','33'):
        tasks.append(['vision_'+seed,py,'pipelines/campaign_pending_vision.py','--seed',seed])
        for tag in VISION:
            tasks.append([tag+'_'+seed,py,'pipelines/campaign_vision_external.py','--model',tag,'--seed',seed])
    tasks.append(['anomaly_external',py,'pipelines/campaign_anomaly_external.py'])
    return tasks


if __name__=='__main__':
    tasks=plan()
    assert len({t[0] for t in tasks})==len(tasks)
    for _,exe,script,*args in tasks:
        if not Path(exe).is_file() or not (ROOT/script).is_file():
            raise FileNotFoundError(script)
    tmp=BASE/'queue_extension.tmp'
    tmp.write_text(json.dumps(tasks,indent=2))
    tmp.replace(BASE/'queue_extension.json')
    print(len(tasks),'serial jobs')
