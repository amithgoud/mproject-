"""Sequential, isolated larger-model experiments. Never replaces production models."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def vision(out):
    import numpy as np
    import pandas as pd
    import yaml
    from ultralytics import YOLO
    from src.vision.preprocessing import export_yolo_dataset_yaml

    df = pd.read_parquet(ROOT / "data/synthetic/stage3_vision_manifest.parquet")
    lots = df.lot_id.unique()
    a, b = int(len(lots) * .65), int(len(lots) * .8)
    tr, va, te = [np.flatnonzero(df.lot_id.isin(x)) for x in (lots[:a], lots[a:b], lots[b:])]
    assert not (set(df.iloc[tr].lot_id) & set(df.iloc[va].lot_id))
    names = df.sort_values("class_id").drop_duplicates("class_id").class_name.tolist()
    data = export_yolo_dataset_yaml(df, tr, va, out / "dataset", names)
    test_data = export_yolo_dataset_yaml(df, tr[:0], te, out / "test_dataset", names)
    cfg = yaml.safe_load(data.read_text())
    cfg["test"] = str((test_data.parent / "images/val").resolve())
    data.write_text(yaml.safe_dump(cfg))
    save_json(out / "split.json", {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist(), "is_synthetic": True})
    model = YOLO("yolo11x.pt")
    model.train(data=str(data), epochs=40, patience=10, imgsz=640, batch=4, device=0,
                workers=0, project=str(out), name="yolo11x", exist_ok=False,
                seed=42, hsv_h=.015, hsv_s=.2, hsv_v=.3, mosaic=.5, cache=False)
    best = out / "yolo11x/weights/best.pt"
    metrics = YOLO(str(best)).val(data=str(data), split="test", batch=4, device=0,
                                  project=str(out), name="test", workers=0)
    save_json(out / "metrics.json", {"is_synthetic": True, "test": metrics.results_dict, "checkpoint": best})


def telemetry(out):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import average_precision_score, roc_auc_score
    from src.telemetry.models_ts import LightPatchTST
    from src.telemetry.preprocessing import CausalTelemetryNormalizer

    torch.manual_seed(42)
    folder = ROOT / "data/raw/telemetry/asm_paper8/data"
    normal = np.load(folder / "normal-3436x86.npy").astype("float32")[:, :, None]
    anomalous = np.load(folder / "anomalous-206x86.npy").astype("float32")[:, :, None]
    # Contiguous blocks, matching existing block audit; recording IDs are unavailable.
    splits = [(normal[:2748], anomalous[:60]), (normal[2748:3092], anomalous[60:106]), (normal[3092:], anomalous[106:])]
    xs = [np.concatenate(s) for s in splits]
    ys = [np.r_[np.zeros(len(n)), np.ones(len(a))].astype("float32") for n, a in splits]
    norm = CausalTelemetryNormalizer().fit(xs[0])
    xt, xv, xe = [torch.tensor(norm.transform(x), device="cuda") for x in xs]
    yt = torch.tensor(ys[0], device="cuda")
    cfg = dict(in_channels=1, d_model=512, n_heads=8, n_layers=8, dropout=.2)
    model = LightPatchTST(**cfg).cuda()
    params = sum(p.numel() for p in model.parameters())
    print(f"PatchTST large parameters: {params:,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    pw = torch.tensor([(yt == 0).sum() / (yt == 1).sum()], device="cuda")
    best, bad, history = -1., 0, []
    for ep in range(1, 61):
        model.train()
        losses = []
        for ids in torch.randperm(len(xt), device="cuda").split(32):
            opt.zero_grad(set_to_none=True)
            rec, logits, _, patches = model(xt[ids])
            loss = F.binary_cross_entropy_with_logits(logits, yt[ids], pos_weight=pw) + .1 * F.mse_loss(rec, patches)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite telemetry loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(x)[1].sigmoid() for x in xv.split(32)]).cpu().numpy()
        ap = float(average_precision_score(ys[1], pv))
        row = dict(epoch=ep, loss=float(np.mean(losses)), val_pr_auc=ap)
        history.append(row)
        print(row, flush=True)
        save_json(out / "history.json", history)
        if ap > best:
            best, bad = ap, 0
            torch.save({"state_dict": model.state_dict(), "config": cfg, "normalizer_iqr": norm.train_iqr.tolist(), "baseline_k": norm.baseline_k, "epoch": ep}, out / "best.pt")
        else:
            bad += 1
            if bad >= 12:
                break
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True)["state_dict"])
    with torch.no_grad():
        pe = torch.cat([model(x)[1].sigmoid() for x in xe.split(32)]).cpu().numpy()
    save_json(out / "metrics.json", dict(model="PatchTST_512x8", parameters=params, is_synthetic=False,
              test_pr_auc=float(average_precision_score(ys[2], pe)), test_roc_auc=float(roc_auc_score(ys[2], pe)),
              limitation="Contiguous within-class split; recording IDs unavailable, so recording-level leakage cannot be excluded."))


def tabular(out):
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from sklearn.metrics import average_precision_score
    from src.tabular.preprocessing import TabularStage1Preprocessor
    from src.tabular.train_nn import train_tabm, predict_tabm
    from src.schemas.data_contracts import STAGE1_DEFECT_TARGETS

    df = pd.read_parquet(ROOT / "data/synthetic/stage1_process.parquet")
    splits = json.loads((ROOT / "data/processed/stage1_splits.json").read_text())
    dev, te = np.array(splits["dev_idx"]), np.array(splits["final_test_idx"])
    lots = df.iloc[dev].lot_id.unique()
    val_lots = set(lots[int(.85 * len(lots)):])
    mask = df.iloc[dev].lot_id.isin(val_lots).to_numpy()
    tr, va = dev[~mask], dev[mask]
    assert not (set(df.iloc[dev].lot_id) & set(df.iloc[te].lot_id))
    cfg = yaml.safe_load((ROOT / "configs/tabular_tabm.yaml").read_text())["tabm"]
    cfg.update(hidden_dims=[1024, 1024, 512, 256], plr_d_embedding=32, batch_size=64, lr=.0003)
    prep = TabularStage1Preprocessor(n_bins=cfg["plr_n_bins"]).fit(df.iloc[tr])

    class Progress:
        def log_epoch(self, label, epoch, **metrics):
            print(dict(model=label, epoch=epoch, **metrics), flush=True)

    model, info = train_tabm(prep, df.iloc[tr], df.iloc[va], cfg, "cuda", seed=42, ledger=Progress(), label="TabM_large")
    # Batch test prediction to keep ensemble activation memory bounded.
    probs = np.concatenate([predict_tabm(model, prep, df.iloc[ids], "cuda")["probs_mean"] for ids in np.array_split(te, max(1, len(te)//64))])
    scores = {col: float(average_precision_score(df.iloc[te][col], probs[:, k])) for k, col in enumerate(STAGE1_DEFECT_TARGETS)}
    torch.save({"state_dict": model.cpu().state_dict(), "config": cfg, "info": info}, out / "best.pt")
    with (out / "preprocessor.pkl").open("wb") as f:
        pickle.dump(prep, f)
    save_json(out / "split.json", {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()})
    save_json(out / "metrics.json", {"is_synthetic": True, "parameters": sum(p.numel() for p in model.parameters()), "test_pr_auc": scores, "macro_pr_auc": float(np.mean(list(scores.values()))), **info})


def chatbot(out):
    import fitz
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, default_data_collator

    model_id = "Qwen/Qwen2.5-14B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=str(ROOT / "artifacts/hf_cache"))
    tokenizer.pad_token = tokenizer.eos_token
    files = sorted(ROOT.glob("Paper *.pdf"))
    if len(files) < 3:
        raise ValueError("Need at least three research PDFs for document-disjoint evaluation")
    # Split whole documents before chunking. No QA targets are fabricated.
    sets = {"train": files[:-2], "val": files[-2:-1], "test": files[-1:]}
    rows, manifest = {}, {}
    for split, paths in sets.items():
        examples = []
        manifest[split] = [str(p) for p in paths]
        for path in paths:
            with fitz.open(path) as doc:
                text = "\n".join(page.get_text() for page in doc)
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) < 128:
                raise ValueError(f"Insufficient extractable text: {path}")
            for start in range(0, len(ids), 512):
                chunk = ids[start:start+512]
                if len(chunk) < 64:
                    continue
                n = len(chunk)
                examples.append(dict(input_ids=chunk + [tokenizer.pad_token_id] * (512-n),
                                     attention_mask=[1]*n + [0]*(512-n), labels=chunk + [-100]*(512-n)))
        rows[split] = examples
    save_json(out / "corpus.json", {"documents": manifest, "chunks": {k:len(v) for k,v in rows.items()},
              "method": "Experimental continued causal-language-model training on research text; not supervised chatbot QA training."})
    model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=str(ROOT / "artifacts/hf_cache"), device_map={"":0},
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, target_modules="all-linear", task_type="CAUSAL_LM"))
    model.config.use_cache = False
    model.print_trainable_parameters()
    args = TrainingArguments(output_dir=str(out / "checkpoints"), num_train_epochs=2, per_device_train_batch_size=1,
            per_device_eval_batch_size=1, gradient_accumulation_steps=8, learning_rate=5e-5, bf16=True,
            gradient_checkpointing=True, logging_steps=1, eval_strategy="epoch", save_strategy="epoch",
            load_best_model_at_end=True, save_total_limit=2, report_to="none", dataloader_num_workers=0, seed=42)
    trainer = Trainer(model=model, args=args, train_dataset=rows["train"], eval_dataset=rows["val"], data_collator=default_data_collator)
    before = trainer.evaluate(rows["test"], metric_key_prefix="test_before")
    trainer.train()
    after = trainer.evaluate(rows["test"], metric_key_prefix="test_after")
    trainer.save_model(str(out / "adapter"))
    tokenizer.save_pretrained(str(out / "adapter"))
    save_json(out / "metrics.json", {"base_model": model_id, **before, **after, "limitation": "Research-text adaptation only; chat behavior and factual accuracy require separate evaluation."})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "vision", "telemetry", "tabular", "chatbot"], default="all")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.stage != "all":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for these larger-model experiments")
        torch.set_num_threads(8)
        globals()[args.stage](args.run_dir)
        return
    state = {stage: {"status": "queued"} for stage in ("vision", "telemetry", "tabular", "chatbot")}
    for stage in ("vision", "telemetry", "tabular", "chatbot"):
        out = args.run_dir / stage
        out.mkdir(exist_ok=True)
        state[stage] = dict(status="running", started=time.time())
        save_json(args.run_dir / "status.json", state)
        print(f"Starting {stage}; log: {out / 'train.log'}", flush=True)
        with (out / "train.log").open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--stage", stage, "--run-dir", str(out)],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        state[stage].update(status="completed" if result.returncode == 0 else "failed", returncode=result.returncode, finished=time.time())
        save_json(args.run_dir / "status.json", state)
        print(f"{stage}: {state[stage]['status']}", flush=True)
        if result.returncode:
            print("Queue stopped; fix the failed stage before continuing.", flush=True)
            break
    if any(s["status"] != "completed" for s in state.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
