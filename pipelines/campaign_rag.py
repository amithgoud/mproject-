"""Deterministic retrieval and gate diagnostics on the synthetic manual corpus."""
from pathlib import Path
import hashlib
import json
import re
import runpy
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.schemas.data_contracts import OEMLimitValidator

OUT = ROOT / "artifacts/hypothesis_campaign/runs"
CORPUS = ROOT / "data/vector_store/corpus_meta.json"
CASES = ROOT / "pipelines/07_build_rag_index.py"
STAGES = ["RAG_STRUCTURED_CHUNKS", "RAG_REVISIONS", "RAG_TYPED_NUMBERS", "RAG_ABSTENTION", "RAG_CHECKER"]
# Local annotation of source spans in the supplied 9-chunk fixture, used only in scoring.
SUPPORT = "0 0 0 0 1/7 1 1 6.1 6.2 6.3 8.3 8.4 2 2 2 3 3 6.3 8.5 0 0 1/7".split()
FIELDS = [("speed","SPM"), ("upper tension","cN"), ("bobbin tension","cN"),
          ("density","SPI"), ("foot pressure","N"), ("needles","Nm")]


def revision(chunk):
    if "Superseded Draft" in chunk["text"]:
        return "withdrawn"
    if chunk["doc_id"] in {"OEM_Lockstitch_Manual_Rev2026.pdf","Apparel_Quality_SOP_Troubleshooting.pdf"}:
        return "current"
    return "unverified"


def split(chunks):
    passages, facts = [], []
    for ch in chunks:
        table = [line.strip("|").split("|") for line in ch["text"].splitlines() if line.startswith("|")]
        if not table:
            passages.append(ch)
            continue
        fields = FIELDS if table[0][0]=="Fabric Profile" else [
            ("approved thread", "Tex"), ("needle point",""), ("continuous use","hours")]
        for i,row in enumerate(table[1:],1):
            if len(row)!=len(fields)+1:
                raise ValueError("Check table schema")
            context = row[0]
            text = [context]
            for (setting,unit),value in zip(fields,row[1:]):
                text.append(f"{setting} ({unit}) {value}")
                if len(fields)==6 and setting!="needles":
                    lo,hi = map(int,value.split(" - "))
                    facts.append((context,setting,unit,lo,hi))
            passages.append(dict(ch, chunk_id=ch["chunk_id"]+f".{i}", text=" | ".join(text)))
    return passages,facts


def typed(facts, numeric_grounding):
    evidence = [" ".join(map(str,f)) for f in facts]
    rows = []
    for ctx,setting,unit,lo,hi in facts:
        other = next(c for c,*_ in facts if c!=ctx)
        for kind,claim in [
            ("valid",(ctx,setting,unit,lo,hi)), ("unit",(ctx,setting,"Nm",lo,hi)),
            ("setting",(ctx,"speed" if setting!="speed" else "density",unit,lo,hi)),
            ("context",(other,setting,unit,lo,hi)), ("reversed",(ctx,setting,unit,hi,lo)),
            ("invented",(ctx,setting,unit,lo,99999))]:
            statement = " ".join(map(str,claim))
            rows.append(dict(kind=kind, claim=statement, expected=kind=="valid",
                             literal=numeric_grounding(statement,evidence)[0], typed=claim in facts))
    return pd.DataFrame(rows)


def retrieve(chunks,cases):
    start = time.perf_counter()
    vector = TfidfVectorizer(stop_words="english",ngram_range=(1,2))
    docs = vector.fit_transform([ch["text"] for ch in chunks])
    scores = (vector.transform([c["query"] for c in cases]) @ docs.T).toarray()
    ms = (time.perf_counter()-start)*1000/len(cases)
    validator = OEMLimitValidator()
    rows = []
    for case,s in zip(cases,scores):
        top = np.argsort(-s,kind="stable")[:3]
        ids = [chunks[i]["chunk_id"].split("::c")[-1] for i in top]
        target = SUPPORT[int(case["case_id"][3:])-1].split("/") if case["category"]=="supported" else []
        hits = [any(k==x or k==x.split(".")[0] for x in target) for k in ids]
        invalid = bool(case["setpoints"]) and not validator.validate({**case["context"],**case["setpoints"]}).is_valid
        rows.append(dict(case_id=case["case_id"],category=case["category"],query=case["query"],
                         score=s[top[0]],top3=",".join(ids),citation=chunks[top[0]]["chunk_id"],
                         passage=chunks[top[0]]["text"],stale=revision(chunks[top[0]])!="current",
                         invalid=invalid,hit1=hits[0],hit3=any(hits),batch_ms_per_query=ms))
    return pd.DataFrame(rows)


def decision(df,threshold):
    refuse = df.invalid | df.stale | (df.score < threshold)
    supported = df.category=="supported"
    hard = df.category.isin(["missing_evidence","oem_violation"])
    return dict(threshold=threshold,hard_refusal=refuse[hard].mean(),
                supported_hit_and_accept=(~refuse & df.hit1)[supported].mean(),
                wrong_support=(~refuse & ~df.hit1)[supported].mean(),coverage=(~refuse).mean())


def experiment(stage,chunks,cases,path):
    from src.rag.verifier import is_superseded_doc,numeric_grounding
    structured,facts = split(chunks)
    approved = [c for c in structured if revision(c)=="current"]
    if stage in STAGES[:2]:
        variants = {"original":chunks,"structured":structured} if stage==STAGES[0] else {
            "unfiltered":structured,
            "filename":[c for c in structured if not is_superseded_doc(c["doc_id"])],
            "metadata":approved}
        results = {}
        for name,docs in variants.items():
            df = retrieve(docs,cases)
            df.to_csv(path/f"{name}.csv",index=False)
            sup = df[df.category=="supported"]
            results[name] = dict(recall1=sup.hit1.mean(),recall3=sup.hit3.mean(),
                                 stale_top1=df.loc[df.category=="superseded_conflict","stale"].mean())
        pd.DataFrame(results).T.plot.bar(rot=0)
        pd.DataFrame([dict(chunk=c["chunk_id"],status=revision(c),text=c["text"]) for c in structured]).to_csv(path/"passages.csv",index=False)
    elif stage=="RAG_TYPED_NUMBERS":
        df = typed(facts,numeric_grounding)
        df.to_csv(path/"claims.csv",index=False)
        results = {k:float((df[k]==df.expected).mean()) for k in ["literal","typed"]}
        df.groupby("kind")[["literal","typed"]].mean().plot.bar(rot=30,ylabel="Acceptance")
    else:
        df = retrieve(approved,cases)
        if stage=="RAG_ABSTENTION":
            # Keep duplicate queries together and omit optional refusals from policy selection.
            df = df[df.category!="superseded_conflict"].copy()
            df["partition"] = ["development" if c.startswith("OEM") or int(c[3:])%2 else "evaluation" for c in df.case_id]
            dev = df[df.partition=="development"]
            ev = df[df.partition=="evaluation"]
            curve = pd.DataFrame([decision(dev,t) for t in np.arange(0,1.01,.02)])
            chosen = curve.sort_values(["hard_refusal","supported_hit_and_accept","wrong_support","threshold"],
                                       ascending=[False,False,True,True]).iloc[0].threshold
            results = {"fixed":decision(ev,.1),"selected":decision(ev,chosen)}
            curve.to_csv(path/"development.csv",index=False)
            curve.plot(x="threshold")
            plt.axvline(chosen,color="black",linestyle="--")
        else:
            hist = pd.read_csv(ROOT/"artifacts/presentation/08_rag/rag_4gate_eval.csv")
            df = df.merge(hist[["case_id","correct_behaviour","actual_abstain","n_citations"]],on="case_id",validate="one_to_one")
            df["review_reason"] = np.select([~df.correct_behaviour, (df.category=="supported") & ~df.hit3,
                                             df.category=="superseded_conflict"],
                                            ["historical failure","retrieval miss","revision review"],default="routine")
            df["human_assessment"] = ""
            results = df.review_reason.value_counts().to_dict()
            df.review_reason.value_counts().plot.bar(rot=20,ylabel="Cases")
        df.to_csv(path/"cases.csv",index=False)
    plt.title(stage+" | synthetic diagnostics")
    plt.tight_layout()
    plt.savefig(path/"diagnostic.png")
    plt.close()
    return results


def write(path,obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def main(out=OUT):
    chunks = json.loads(CORPUS.read_text(encoding="utf8"))["chunks"]
    cases = runpy.run_path(str(CASES))["build_cases"]()
    assert len(chunks)==9 and len(cases)==46
    failed = []
    for stage in STAGES:
        path = out / (stage+"_synthetic")
        path.mkdir(parents=True,exist_ok=True)
        meta = dict(hypothesis_id=stage, model=stage, is_synthetic=True, started=time.time(),
                    split_id="synthetic_manual_v2_diagnostic", comparison_complete=False,
                    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [CORPUS,CASES,Path(__file__)]},
                    limitations=["Synthetic only. TF-IDF evidence diagnostics without generation or NLI.",
                                 "Support spans are provisional. No document-disjoint evaluation or human review.",
                                 "Typed tests use generated structured claims, no free-text extraction or unit conversion.",
                                 "Thresholds use a small query split. All OEM duplicates are development only."])
        write(path/"progress.json",dict(meta,status="running"))
        try:
            metrics = experiment(stage,chunks,cases,path)
            result = dict(meta,status="completed",metrics=metrics,artifacts=str(path))
        except Exception as exc:
            failed.append(stage)
            result = dict(meta,status="failed",error=repr(exc))
        result.update(finished=time.time(),elapsed_seconds=time.time()-meta["started"])
        for name in ["result.json","progress.json"]:
            write(path/name,result)
        print(stage,result["status"],result.get("error",""),flush=True)
    if failed:
        raise RuntimeError(failed)


if __name__=="__main__":
    main()
