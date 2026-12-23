"""Offline-only follow-up on the local synthetic manuals. No application changes."""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import time
import traceback

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
STORE = ROOT/"data/vector_store"
BASE = ROOT/"artifacts/hypothesis_campaign/runs"
BGE, E5 = "BAAI/bge-m3", "intfloat/multilingual-e5-base"
RERANK_BASE="BAAI/bge-reranker-v2-m3"
CP = "vidore/colpali-v1.3"
CQ = "vidore/colqwen2.5-v0.2"
REQUIRED = {
    "RAG_HYBRID": [BGE,E5,CP,"vidore/colpaligemma-3b-pt-448-base"],
    "RAG_QWEN_EMBED": ["Qwen/Qwen3-Embedding-0.6B","Qwen/Qwen3-Embedding-4B"],
    "RAG_COLQWEN": [CQ,"vidore/colqwen2.5-base","vidore/colpaligemma-3b-pt-448-base"],
    "RAG_QWEN_RERANK": ["Qwen/Qwen3-Reranker-0.6B","Qwen/Qwen3-Reranker-4B"],
    "RAG_QWEN3_GENERATOR": ["Qwen/Qwen3-14B"],
    "RAG_MINICHECK": ["lytang/MiniCheck-Flan-T5-Large"],
    "RAG_MINERU": ["opendatalab/MinerU2.5-2509-1.2B"],
}


def snapshot(name):
    from huggingface_hub.constants import HF_HUB_CACHE
    if name=="lytang/MiniCheck-Flan-T5-Large":
        converted=ROOT/"artifacts/hf_cache/minicheck_verified"
        proof=converted/"source.sha256"
        if (proof.exists() and (converted/"model.safetensors").is_file() and
                proof.read_text().strip()=="41291881e13c6235ed47149cec903bee9493e45d9d7325587a9fa2e266c526c0"):
            return converted
    for hub in [Path(HF_HUB_CACHE),ROOT/"artifacts/hf_cache"]:
        root = hub / ("models--"+name.replace("/","--"))
        for path in sorted((root/"snapshots").glob("*")):
            if (path/"adapter_model.safetensors").is_file() and (path/"adapter_config.json").is_file():
                return path
            if not (path/"config.json").is_file():
                continue
            if (path/"model.safetensors").is_file():
                return path
            for idx in path.glob("*.safetensors.index.json"):
                weights = json.loads(idx.read_text())["weight_map"].values()
                if weights and all((path/f).is_file() for f in set(weights)):
                    return path


def check(stage):
    needs = ["torch","transformers","pandas","matplotlib"]
    if stage in ("RAG_HYBRID","RAG_COLQWEN"):
        needs += ["colpali_engine","PIL"]
    if stage=="RAG_HYBRID":
        needs += ["rank_bm25","sentence_transformers"]
    if stage=="RAG_MINERU":
        needs += ["mineru"]
    missing = [x for x in needs if not importlib.util.find_spec(x)]
    models = {k:snapshot(k) for k in REQUIRED[stage]}
    if stage in ("RAG_QWEN_EMBED","RAG_QWEN_RERANK") and any(models.values()):
        pass  # allow partial size sweeps
    else:
        missing += [k for k,v in models.items() if not v]
    for baseline in {"RAG_QWEN_EMBED":[BGE],"RAG_QWEN_RERANK":[RERANK_BASE],"RAG_COLQWEN":[CP]}.get(stage,[]):
        models[baseline]=snapshot(baseline)
        if models[baseline] is None:
            missing.append(baseline)
    if stage=="RAG_MINERU" and not (STORE/"mineru_reference.json").exists():
        missing.append("reviewed extraction reference data/vector_store/mineru_reference.json")
    if stage=="RAG_MINERU" and not (STORE/"mineru_output.json").exists():
        missing.append("offline MinerU2.5 page export data/vector_store/mineru_output.json")
    if stage=="RAG_MINICHECK" and not models[REQUIRED[stage][0]]:
        missing.append("Missing verified local MiniCheck safetensors conversion.")
    if stage=="RAG_QWEN3_GENERATOR" and not (BASE/"RAG_CHECKER_synthetic/cases.csv").exists():
        missing.append("fixed passages from campaign_rag.py")
    return dict(missing=missing, snapshots={k:str(v) if v else None for k,v in models.items()})


def atomic(path,obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def dense(name,queries,passages):
    if name==BGE:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(str(snapshot(name)),device=device,local_files_only=True)
        z = st.encode(queries+passages,normalize_embeddings=True,show_progress_bar=False)
    else:
        from transformers import AutoTokenizer,AutoModel
        tok = AutoTokenizer.from_pretrained(snapshot(name),padding_side="left",local_files_only=True)
        net = AutoModel.from_pretrained(snapshot(name),local_files_only=True,dtype=dtype).to(device).eval()
        if name==E5:
            texts = ["query: "+q for q in queries]+["passage: "+p for p in passages]
        else:
            texts = ["Instruct: Given a sewing question, retrieve relevant manual passages\nQuery: "+q for q in queries]+passages
        z=[]
        for i in range(0,len(texts),4):
            batch = tok(texts[i:i+4],padding=True,truncation=True,max_length=512,return_tensors="pt").to(device)
            h = net(**batch).last_hidden_state.float()
            mask = batch.attention_mask.unsqueeze(-1)
            h = (h*mask).sum(1)/mask.sum(1) if name==E5 else h[:,-1]
            z.extend(torch.nn.functional.normalize(h,dim=-1).cpu().numpy())
        z=np.asarray(z)
    return z[:len(queries)]@z[len(queries):].T


def visual(name,queries,pages):
    from PIL import Image
    from colpali_engine.models import ColPali,ColPaliProcessor,ColQwen2_5,ColQwen2_5_Processor
    model,proc = (ColPali,ColPaliProcessor) if name==CP else (ColQwen2_5,ColQwen2_5_Processor)
    model = model.from_pretrained(str(snapshot(name)),torch_dtype=dtype,device_map=device,local_files_only=True).eval()
    proc = proc.from_pretrained(str(snapshot(name)),local_files_only=True)
    imgs = [Image.open(ROOT/p["image_path"]).convert("RGB") for p in pages]
    docs = model(**proc.process_images(imgs).to(device))
    scores=[]
    for q in queries:
        h = model(**proc.process_queries(texts=[q]).to(device))
        scores.append(proc.score_multi_vector(h,docs)[0].float().cpu().numpy())
    return np.stack(scores)


def ranks(score):
    return np.argsort(np.argsort(-score,axis=1,kind="stable"),axis=1)+1


def rerank(name,queries,passages):
    from transformers import AutoTokenizer,AutoModelForCausalLM,AutoModelForSequenceClassification
    tok=AutoTokenizer.from_pretrained(snapshot(name),local_files_only=True)
    if name==RERANK_BASE:
        net=AutoModelForSequenceClassification.from_pretrained(snapshot(name),dtype=dtype,local_files_only=True).to(device).eval()
        rows=[]
        for query in queries:
            b=tok([query]*len(passages),passages,padding=True,truncation=True,max_length=512,return_tensors="pt").to(device)
            rows.append(net(**b).logits.flatten().float().cpu().numpy())
        return np.stack(rows)
    net=AutoModelForCausalLM.from_pretrained(snapshot(name),dtype=dtype,local_files_only=True).to(device).eval()
    ids=[tok.convert_tokens_to_ids(w) for w in ("no","yes")]
    rows=[]
    for query in queries:
        row=[]
        for text in passages:
            prompt=("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
                    'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
                    f"<Instruct>: Retrieve relevant sewing manual passages\n<Query>: {query}\n<Document>: {text}"
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            b=tok(prompt,return_tensors="pt").to(device)
            row.append(net(**b).logits[0,-1,ids].float().softmax(-1)[1].item())
        rows.append(row)
    return np.array(rows)


def retrieval(stage,path,queries,chunks,pages,tick):
    from pipelines.campaign_rag import SUPPORT
    texts=[x["text"] for x in chunks]
    docids=[x["doc_id"] for x in pages]
    pageidx=[docids.index(c["doc_id"]) for c in chunks]
    keys=[c["chunk_id"].split("::c")[-1] for c in chunks]
    gold=[[i for i,k in enumerate(keys) if k in [x.split(".")[0] for x in g.split("/")]] for g in SUPPORT]
    if len(queries)!=len(gold) or not all(gold):
        raise ValueError("Unexpected corpus or support annotations")
    values={}
    timings={}
    def compute(label,fn):
        tick(label)
        start=time.perf_counter()
        values[label]=fn()
        timings[label]=time.perf_counter()-start
        np.save(path/(label.replace("/","_")+".npy"),values[label])
        gc.collect()
        torch.cuda.empty_cache()
    if stage=="RAG_HYBRID":
        from rank_bm25 import BM25Okapi
        from src.rag.ingest import _tokenize_bm25
        bm=BM25Okapi([_tokenize_bm25(t) for t in texts])
        compute("bm25",lambda:np.stack([bm.get_scores(_tokenize_bm25(q)) for q in queries]))
        compute("bge",lambda:dense(BGE,queries,texts))
        compute("e5",lambda:dense(E5,queries,texts))
        compute("colpali_pages",lambda:visual(CP,queries,pages))
        visual_vote=1/(60+ranks(values.pop("colpali_pages"))[:,pageidx])
        for label in ["bge","e5"]:
            base=1/(60+ranks(values["bm25"]))+1/(60+ranks(values[label]))
            values[label+"+bm25"]=base
            values[label+"+bm25+visual"]=base+visual_vote
    elif stage=="RAG_COLQWEN":
        gold=[[pageidx[i] for i in indices] for indices in gold]
        for name in [CP,CQ]:
            compute(name,lambda:visual(name,queries,pages))
    else:
        fn=rerank if stage=="RAG_QWEN_RERANK" else dense
        for name in ([BGE] if fn==dense else [RERANK_BASE])+REQUIRED[stage]:
            if snapshot(name):
                compute(name,lambda:fn(name,queries,texts))
    rows=[]
    for label,v in values.items():
        for i,rank in enumerate(ranks(v)):
            r=min(rank[gold[i]])
            rows.append(dict(variant=label,query=queries[i],rank=r,hit1=int(r==1),hit3=int(r<=3),mrr=1/r))
    df=pd.DataFrame(rows)
    summary=df.groupby("variant")[["hit1","hit3","mrr"]].mean()
    summary.plot.barh(figsize=(10,5),title="Synthetic supported questions | provisional labels")
    plt.tight_layout()
    plt.savefig(path/"retrieval.png")
    plt.close()
    summary.to_csv(path/"summary.csv")
    atomic(path/"component_seconds.json",timings)
    return df,summary.to_dict("index")


def extraction(pages):
    """Compare exported page Markdown with reference text keyed by doc_id::p1."""
    from collections import Counter
    import re
    def tokens(text):
        return Counter(re.findall(r"\d+(?:\.\d+)?|[a-z]+",text.lower()))
    ref=json.loads((STORE/"mineru_reference.json").read_text(encoding="utf8"))
    parsed=json.loads((STORE/"mineru_output.json").read_text(encoding="utf8"))
    rows=[]
    for p in pages:
        key=f"{p['doc_id']}::p{p['page_num']}"
        gold=tokens(ref[key])
        if not gold:
            raise ValueError(f"Empty reference {key}")
        for label,text in [("pymupdf4llm",p["text"]),("mineru2.5",parsed[key])]:
            pred=tokens(text)
            common=sum((gold & pred).values())
            rows.append(dict(page=key,variant=label,token_f1=2*common/(sum(gold.values())+sum(pred.values()))))
    data=pd.DataFrame(rows)
    return data,data.groupby("variant").token_f1.mean().to_dict()


def verify(path,name,chunks):
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    from pipelines.campaign_rag import split,typed
    from src.rag.verifier import numeric_grounding
    _,facts=split(chunks)
    data=typed(facts,numeric_grounding)
    tok=AutoTokenizer.from_pretrained(snapshot(name),local_files_only=True)
    net=AutoModelForSeq2SeqLM.from_pretrained(snapshot(name),local_files_only=True).to(device).eval()
    doc="; ".join(" ".join(map(str,f)) for f in facts)
    # MiniCheck-Flan-T5-Large release 96eafd0 scores first decoder logits 3 and 209.
    decoder=torch.zeros((1,1),dtype=torch.long,device=device)
    scores=[]
    for claim in data.claim:
        b=tok(f"predict: {doc}</s>{claim}",return_tensors="pt").to(device)
        logits=net(**b,decoder_input_ids=decoder).logits.float()
        scores.append(logits[0,0,[3,209]].softmax(-1)[1].item())
    data["score"]=scores
    data["supported"]=data.score>=.5
    data.groupby("kind")[["expected","typed","literal","supported"]].mean().plot.bar(rot=20,ylabel="Fraction accepted")
    plt.tight_layout()
    plt.savefig(path/"claim_support.png")
    plt.close()
    return data,dict(accuracy=float(((data.score>=.5)==data.expected).mean()))


def generation(path,name,cases):
    from transformers import AutoTokenizer,AutoModelForCausalLM
    refs=pd.read_csv(BASE/"RAG_CHECKER_synthetic/cases.csv").set_index("case_id")
    tok=AutoTokenizer.from_pretrained(snapshot(name),local_files_only=True)
    net=AutoModelForCausalLM.from_pretrained(snapshot(name),local_files_only=True,dtype=dtype,device_map="auto").eval()
    rows=[]
    for case in cases:
        msg="Answer using only this passage, or abstain if unsupported.\n"+refs.loc[case["case_id"],"passage"]+"\n"+case["query"]
        prompt=tok.apply_chat_template([dict(role="user",content=msg)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        b=tok(prompt,return_tensors="pt").to(net.device)
        seq=net.generate(**b,max_new_tokens=128,do_sample=False)
        answer=tok.decode(seq[0,b.input_ids.shape[1]:],skip_special_tokens=True)
        rows.append(dict(case_id=case["case_id"],answer=answer,token_hit=any(t.lower() in answer.lower() for t in case["must_contain_any"])))
        pd.DataFrame(rows).to_csv(path/"partial.csv",index=False)
    data=pd.DataFrame(rows)
    data.token_hit.value_counts().plot.bar(rot=0,title="Expected token present | proxy only",ylabel="Questions")
    plt.tight_layout()
    plt.savefig(path/"token_hits.png")
    plt.close()
    return data,dict(token_hit_rate=float(data.token_hit.mean()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--only",choices=REQUIRED)
    args=parser.parse_args()
    stages=[args.only] if args.only else list(REQUIRED)
    checks={k:check(k) for k in stages}
    if args.preflight:
        print(json.dumps(checks,indent=2))
        return
    global torch,np,pd,plt,device,dtype
    import torch,numpy as np,pandas as pd,matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pipelines.campaign_rag import CORPUS,CASES
    device="cuda" if torch.cuda.is_available() else "cpu"
    dtype=torch.bfloat16 if device=="cuda" and torch.cuda.is_bf16_supported() else torch.float32
    corpus=json.loads(CORPUS.read_text(encoding="utf8"))
    cases=[c for c in runpy.run_path(str(CASES))["build_cases"]() if c["category"]=="supported"]
    failures=[]
    for stage,info in checks.items():
        path=BASE/(stage+"_offline_v1")
        path.mkdir(parents=True,exist_ok=True)
        if (path/"result.json").exists() and json.loads((path/"result.json").read_text())["status"]=="completed":
            continue
        meta=dict(hypothesis_id=stage,model=stage,started=time.time(),is_synthetic=True,split_id="synthetic_manual_supported_v2",
                  comparison_complete=False,dependencies=info,artifacts=str(path),device=device,
                  hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),CASES,CORPUS]},
                  limitations=["Synthetic exploratory evidence only. No reviewed, document-disjoint test set.",
                               "Retrieval uses 22 supported questions and provisional span labels. Generation token hits do not establish correctness."])
        def tick(label):
            print(stage,label,flush=True)
            atomic(path/"progress.json",dict(meta,status="running",message=label))
        try:
            if info["missing"]:
                result=dict(meta,status="blocked",blocker="Missing local prerequisites: "+", ".join(info["missing"]))
            else:
                tick("Evaluating cached models")
                with torch.inference_mode():
                    name=REQUIRED[stage][0]
                    if stage=="RAG_QWEN3_GENERATOR":
                        df,metrics=generation(path,name,cases)
                    elif stage=="RAG_MINICHECK":
                        df,metrics=verify(path,name,corpus["chunks"])
                    elif stage=="RAG_MINERU":
                        df,metrics=extraction(corpus["pages"])
                    else:
                        df,metrics=retrieval(stage,path,[c["query"] for c in cases],corpus["chunks"],corpus["pages"],tick)
                if df is not None:
                    df.to_csv(path/"predictions.csv",index=False)
                    result=dict(meta,status="completed",metrics=metrics)
        except Exception as exc:
            failures.append(stage)
            (path/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
            result=dict(meta,status="failed",error=repr(exc))
        result.update(finished=time.time(),elapsed_seconds=time.time()-meta["started"])
        for file in ["result.json","progress.json"]:
            atomic(path/file,result)
        print(stage,result["status"],flush=True)
    if failures:
        raise RuntimeError(failures)


if __name__=="__main__":
    main()
