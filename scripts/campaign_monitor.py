"""Read-only, full-window campaign display. Closing it never stops workers."""
from __future__ import annotations
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/hypothesis_campaign"

def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}

def duration(value):
    try:
        seconds = max(0, int(float(value)))
        return f"{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}"
    except (ValueError, TypeError):
        return "--:--:--"

def main():
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        handle = kernel.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        kernel.GetConsoleMode(handle, ctypes.byref(mode))
        kernel.SetConsoleMode(handle, mode.value | 4)
        kernel.SetConsoleTitleW("SeamGuard | Experiment Campaign")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\033[?1049h\033[?25l", end="", flush=True)
    gpu, gpu_at = "Reading GPU...", 0.
    try:
        while True:
            width, height = shutil.get_terminal_size((120, 35))
            width = max(45, width - 2)
            if time.time() - gpu_at > 8:
                try:
                    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                        text=True, timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).strip()
                except Exception:
                    gpu = "GPU statistics unavailable"
                gpu_at = time.time()
            progresses = []
            for path in BASE.rglob("progress.json"):
                row = read(path)
                if isinstance(row, dict):
                    row["_mtime"] = path.stat().st_mtime
                    row["_path"] = str(path.parent.relative_to(BASE))
                    progresses.append(row)
            results = []
            for path in BASE.rglob("result.json"):
                row = read(path)
                if isinstance(row, dict) and row:
                    row["_mtime"] = path.stat().st_mtime
                    row["_path"] = str(path.parent.relative_to(BASE))
                    results.append(row)
            results.sort(key=lambda row: row["_mtime"], reverse=True)
            running = sorted([r for r in progresses if r.get("status") in ("running", "training", "evaluating", "loading")],
                             key=lambda row: row["_mtime"], reverse=True)
            campaign = read(BASE / "campaign_state.json")
            registry = read(BASE / "registry.json")
            hypotheses = registry.get("hypotheses", [])
            counts = {s: sum(x.get("status") == s for x in results) for s in ("completed", "failed", "blocked")}
            lines = ["SEAMGUARD  /  MODEL EXPERIMENT CAMPAIGN", "=" * width,
                     f"STATE  {campaign.get('status', 'Monitoring saved experiments')}   |   GPU util / used / total: {gpu}",
                     f"TRIALS  completed {counts['completed']}   failed {counts['failed']}   blocked {counts['blocked']}   active {len(running)}",
                     f"HYPOTHESES  {len(hypotheses)} registered   |   Seeds, splits, predictions and metrics saved locally", "",
                     "ACTIVE TRAINING", "-" * width]
            if not running:
                lines.append(campaign.get("message", "No training worker currently reports progress. Preparing or waiting for the next trial."))
            for row in running[:3]:
                name = row.get("model", row.get("trial_id", row["_path"]))
                epoch, maximum = row.get("epoch", 0), row.get("max_epochs", row.get("epochs", 0))
                elapsed = row.get("elapsed_seconds", time.time() - row.get("started", time.time()))
                lines.append(f"{name}   |   seed {row.get('seed', '-')}   |   {row.get('status')}   |   elapsed {duration(elapsed)}")
                if maximum:
                    fraction = min(1., float(epoch) / max(1., float(maximum)))
                    barw = min(60, width - 30)
                    filled = int(barw * fraction)
                    lines.append(f"[{'#'*filled}{'.'*(barw-filled)}]  epoch {epoch}/{maximum}")
                metrics = []
                for key in ("train_loss", "val_loss", "val_pr_auc", "val_metric_name", "val_metric_value", "message"):
                    if key in row:
                        value = row[key]
                        metrics.append(f"{key}: {value:.5f}" if isinstance(value, float) else f"{key}: {value}")
                lines.append("   ".join(metrics) or row["_path"])
                age = time.time() - row["_mtime"]
                if age > 180:
                    lines.append(f"  Last progress update {int(age)}s ago; worker may be computing, waiting or interrupted.")
                lines.append("")
            lines += ["RECENT FINISHED TRIALS", "-" * width]
            for row in results[:max(2, min(9, height-len(lines)-7))]:
                score = row.get("metrics", {})
                summary = "  ".join(f"{k}={v:.4f}" for k,v in score.items() if isinstance(v, (float,int)) and not isinstance(v,bool))[:80]
                lines.append(f"{row.get('status','?'):10}  {row.get('model', row['_path'])}  seed={row.get('seed','-')}  {summary}")
            if not results:
                lines.append("New trial results will appear here. Historical results remain in separate folders.")
            lines += ["", "=" * width, "Results: D:\\mproject\\artifacts\\hypothesis_campaign",
                      "This is a live monitor. Closing it does NOT stop training.  Ctrl+C exits monitor.",
                      "Maximize this window, or use Alt+Enter where supported, for full-screen viewing."]
            frame = "\033[H" + "\n".join(line[:width] + "\033[K" for line in lines[:max(1,height-1)]) + "\033[J"
            sys.stdout.write(frame)
            sys.stdout.flush()
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        print("\033[?25h\033[?1049l", end="", flush=True)

if __name__ == "__main__":
    main()
