"""Offline QLoRA experiment on research PDFs. Does not change the serving assistant."""
import os
os.environ.update(USE_HUB_KERNELS="NO", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/hypothesis_campaign/runs/CHAT_QWEN14B_seed42"
REV = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
BASE = ROOT / "artifacts/hf_cache/models--Qwen--Qwen2.5-14B-Instruct/snapshots" / REV
META = dict(hypothesis_id="CHAT_QWEN14B", model="Qwen2.5-14B-Instruct NF4 QLoRA",
            seed=42, split_id="papers_train_1_7_10_val_8_test_9", is_synthetic=False,
            started=time.time(), config=dict(revision=REV, epochs=2, batch_size=1,
            accumulation=8, lr=5e-5, rank=16, alpha=32, dropout=.05, length=512))


def write(name, data):
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(OUT / name)


def progress(message, **kw):
    print(message, kw, flush=True)
    write("progress.json", dict(META, status="running", message=message,
          elapsed_seconds=time.time()-META["started"], max_epochs=2, **kw))


def run():
    progress("Checking offline model and documents")
    import fitz
    import torch
    from peft import (LoraConfig, get_peft_model, prepare_model_for_kbit_training,
                      get_peft_model_state_dict, set_peft_model_state_dict)
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for QLoRA")
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    rows = {}
    docs = {"train":[1,10,2,3,4,5,6,7], "val":[8], "test":[9]}
    manifest = dict(documents=docs, hashes={}, config=META["config"])
    for split, nums in docs.items():
        rows[split] = []
        for number in nums:
            path = ROOT / f"Paper {number}.pdf"
            manifest["hashes"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with fitz.open(path) as pdf:
                ids = tokenizer.encode("\n".join(p.get_text() for p in pdf), add_special_tokens=False)
            if len(ids)<128:
                raise ValueError(path)
            for i in range(0,len(ids),512):
                chunk=ids[i:i+512]
                if len(chunk)>=64:
                    rows[split].append(torch.tensor([chunk],device="cuda"))
    manifest["chunks"]={k:len(v) for k,v in rows.items()}
    if manifest["chunks"]!={"train":230, "val":22, "test":50}:
        raise ValueError(f"Different corpus from original run: {manifest['chunks']}")
    if (OUT/"corpus.json").exists() and json.loads((OUT/"corpus.json").read_text())!=manifest:
        raise ValueError("Corpus/config changed. Preserve this run and use a new output path.")
    write("corpus.json",manifest)
    progress("Loading cached 14B model with Hub kernels disabled")
    model=AutoModelForCausalLM.from_pretrained(str(BASE), local_files_only=True, use_kernels=False,
          device_map={"":0}, dtype=torch.bfloat16, attn_implementation="sdpa",
          quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
          bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16))
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(model)
    model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
                         target_modules="all-linear",task_type="CAUSAL_LM"))
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0,foreach=False)

    def loss(x):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            value=model(input_ids=x, labels=x).loss
        if not torch.isfinite(value):
            raise FloatingPointError("Non-finite language loss")
        return value

    @torch.no_grad()
    def evaluate(split, label):
        model.eval()
        values=[]
        for i,x in enumerate(rows[split]):
            if i%10==0:
                progress(f"{label} {i}/{len(rows[split])}",epoch=step/steps)
            values.append([i,x.numel()-1,loss(x).item()])
        write(label+".json",values)
        return sum(n*v for _,n,v in values)/sum(n for _,n,_ in values)

    def save(name,data):
        tmp=OUT/(name+".tmp")
        torch.save(data,tmp)
        tmp.replace(OUT/name)

    def restore(path):
        obj=torch.load(path,map_location="cpu",weights_only=True)
        set_peft_model_state_dict(model,obj["adapter"])
        return obj

    train=rows["train"]
    steps=math.ceil(len(train)/8)
    step=0
    history=[]
    best=math.inf
    if (OUT/"last.pt").exists():
        state=restore(OUT/"last.pt")
        opt.load_state_dict(state["optimizer"])
        step,history,best,before=state["step"],state["history"],state["best"],state["before"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    else:
        before=evaluate("test","test_before")
        write("baseline.json",dict(loss=before,perplexity=math.exp(before)))
    write("history.json",history)
    while step<2*steps:
        epoch,index=divmod(step,steps)
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(42+epoch)).tolist()
        batch=[train[i] for i in order[8*index:8*index+8]]
        tokens=sum(x.numel()-1 for x in batch)
        model.train()
        opt.zero_grad(set_to_none=True)
        total=0.
        for x in batch:
            term=loss(x)*((x.numel()-1)/tokens)
            term.backward()
            total+=term.item()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        lr=5e-5*(1-step/(2*steps))
        opt.param_groups[0]["lr"]=lr
        opt.step()
        step+=1
        row=dict(step=step,epoch=step/steps,train_loss=total,lr=lr)
        if step%5==0 or step%steps==0:
            val=evaluate("val",f"validation_{step}")
            row.update(val_loss=val,val_metric_name="perplexity",val_metric_value=math.exp(val))
            if val<best:
                best=val
                save("best.pt",dict(adapter=get_peft_model_state_dict(model),step=step))
        history.append(row)
        write("history.json",history)
        progress(f"Optimizer step {step}/{steps*2}",**row)
        if step%5==0 or step%steps==0:
            save("last.pt",dict(adapter=get_peft_model_state_dict(model),optimizer=opt.state_dict(),
                 rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),history=history,
                 step=step,best=best,before=before))
    selected=restore(OUT/"best.pt")["step"]
    after=evaluate("test","test_after")
    model.save_pretrained(OUT/"adapter")
    tokenizer.save_pretrained(OUT/"adapter")
    scores=dict(test_before_loss=before,test_after_loss=after,test_before_perplexity=math.exp(before),
                test_after_perplexity=math.exp(after),best_val_loss=best,best_step=selected,
                peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
    write("metrics.json",scores)
    return dict(status="completed",metrics=scores,artifacts=str(OUT),comparison_complete=False,
                limitations=["One held-out research paper. Language modeling only. No QA accuracy claim."])


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"result.json").exists() and json.loads((OUT/"result.json").read_text())["status"]=="completed":
        raise SystemExit(0)
    try:
        result=run()
    except Exception as exc:
        (OUT/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        result=dict(status="failed",error=repr(exc))
    result.update(META,finished=time.time(),elapsed_seconds=time.time()-META["started"])
    write("result.json",result)
    write("progress.json",result)
    raise SystemExit(int(result["status"]=="failed"))
