"""Isolated offline MinerU2.5 extraction on the generated one-page manual fixtures."""
import ast, csv, hashlib, html, json, os, re, sys, time, traceback
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"artifacts/hypothesis_campaign/blocked_retry/mineru"
OUT.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(OUT/"packages"))
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
GEN=ROOT/"src/rag/manual_corpus_generator.py"
REV="1aa090b41282e64fadd79c10572221f91ec21924"
meta=dict(hypothesis_id="RAG_MINERU",model="opendatalab/MinerU2.5-2509-1.2B",revision=REV,
          started=time.time(),is_synthetic=True,comparison_complete=False,
          split_id="synthetic_manual_3pages",generator_sha256=hashlib.sha256(GEN.read_bytes()).hexdigest())

def write(name,data):
    temp=OUT/(name+".tmp")
    temp.write_text(json.dumps(data,indent=2,default=str),encoding="utf8")
    temp.replace(OUT/name)

def tick(message):
    print(message,flush=True)
    write("progress.json",dict(meta,status="running",message=message))

def sources():
    # Read literal paragraph, table and diagram strings without running the generator.
    tree=ast.parse(GEN.read_text(encoding="utf8"))
    texts={}
    key=None
    for node in sorted(ast.walk(tree),key=lambda n:getattr(n,"lineno",0)):
        if isinstance(node,ast.Assign) and isinstance(node.value,ast.BinOp):
            rhs=node.value.right
            if isinstance(rhs,ast.Constant) and str(rhs.value).endswith(".pdf"):
                key=rhs.value
                texts[key]=[]
        if not (key and isinstance(node,ast.Call) and isinstance(node.func,ast.Name)):
            continue
        if node.func.id=="Paragraph":
            texts[key].append(ast.literal_eval(node.args[0]))
        elif node.func.id=="Table":
            texts[key].extend(" ".join(row) for row in ast.literal_eval(node.args[0]))
        elif node.func.id=="_build_stitch_diagram":
            texts[key].extend(ast.literal_eval(n.args[2]) for n in ast.walk(tree)
                              if isinstance(n,ast.Call) and getattr(n.func,"id",None)=="String")
    assert len(texts)==3
    return {k:"\n".join(v) for k,v in texts.items()}

def tokens(text):
    return re.findall(r"\d+(?:\.\d+)?|[a-z]+",text.lower())

def score(gold,text):
    g,p=map(Counter,(tokens(gold),tokens(text)))
    def measure(a,b):
        return 2*sum((a&b).values())/(sum(a.values())+sum(b.values()))
    def nums(d):
        return Counter({k:v for k,v in d.items() if k[0].isdigit()})
    return dict(token_f1=measure(g,p),numeric_f1=measure(nums(g),nums(p)),
                missing=list((g-p).elements()),extra=list((p-g).elements()))

def run():
    import pymupdf
    from PIL import Image
    tick("Checking original paragraph and table strings against PDF text")
    refs=sources()
    write("reference.json",refs)
    pages={p["doc_id"]:p["text"] for p in json.loads((ROOT/"data/vector_store/corpus_meta.json").read_text(encoding="utf8"))["pages"]}
    images={}
    audit={}
    for name,ref in refs.items():
        path=ROOT/"data/raw/manuals"/name
        with pymupdf.open(path) as doc:
            assert len(doc)==1
            audit[name]=dict(score(ref,doc[0].get_text()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            pix=doc[0].get_pixmap(dpi=180,alpha=False)
            images[name]=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
    write("reference_audit.json",audit)
    if any(v["numeric_f1"]<1 or v["token_f1"]<.995 for v in audit.values()):
        raise ValueError("PDF source mismatch, see reference_audit.json")
    tick("Loading the pinned local MinerU model")
    from transformers import AutoProcessor,Qwen2VLForConditionalGeneration
    from mineru_vl_utils import MinerUClient
    from huggingface_hub.constants import HF_HUB_CACHE
    import torch
    model_path=Path(HF_HUB_CACHE)/"models--opendatalab--MinerU2.5-2509-1.2B/snapshots"/REV
    model=Qwen2VLForConditionalGeneration.from_pretrained(str(model_path),dtype=torch.bfloat16,
        device_map="cuda",use_safetensors=True,local_files_only=True,trust_remote_code=False).eval()
    processor=AutoProcessor.from_pretrained(str(model_path),use_fast=True,local_files_only=True,trust_remote_code=False)
    client=MinerUClient(backend="transformers",model=model,processor=processor,batch_size=2)
    rows=[]
    for name,img in images.items():
        tick("Extracting "+name)
        saved=OUT/(name+".json")
        if saved.exists():
            data=json.loads(saved.read_text(encoding="utf8"))
        else:
            start=time.perf_counter()
            with torch.inference_mode():
                blocks=client.two_step_extract(img)
            data=dict(blocks=blocks,seconds=time.perf_counter()-start)
            write(saved.name,data)
        parsed="\n".join(str(b.get("content") or "") for b in data["blocks"])
        text=html.unescape(re.sub(r"</?[A-Za-z][^>]*>"," ",parsed))
        for model,content in [("pymupdf4llm",pages[name]),("MinerU2.5",text)]:
            rows.append(dict(page=name,model=model,**score(refs[name],content)))
        write("metrics.json",rows)
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"comparison.csv",index=False)
    mean=frame.groupby("model")[["token_f1","numeric_f1"]].mean()
    mean.plot.bar(rot=0,ylim=(0,1.1),title="Synthetic manuals | mean page token agreement")
    plt.tight_layout()
    plt.savefig(OUT/"comparison.png")
    return mean.to_dict("index")

if __name__=="__main__":
    try:
        result=dict(meta,status="completed",metrics=run(),limitations=[
            "Three synthetic pages. Token multiset scores omit word order, table associations and diagram geometry.",
            "Source literals verified against local PDF text. Independent human sign-off remains pending."])
    except Exception as e:
        (OUT/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        result=dict(meta,status="failed",error=repr(e))
        raise
    finally:
        result.update(finished=time.time())
        write("result.json",result)
        write("progress.json",result)
        print(result)
