"""Unified Experiment & Presentation Loss/Metric Ledger."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import ROOT_DIR


class ExperimentLedger:
    """Tracks per-epoch losses, runtime/VRAM metadata, and exports presentation-ready artifacts."""

    def __init__(self, run_name: str, folder_name: str) -> None:
        self.run_name = run_name
        self.pres_dir = ROOT_DIR / "artifacts" / "presentation" / folder_name
        self.logs_dir = ROOT_DIR / "artifacts" / "logs"
        self.summary_dir = ROOT_DIR / "artifacts" / "presentation" / "09_summary"
        self.pres_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.summary_dir.mkdir(parents=True, exist_ok=True)
        self.epoch_records: list[dict[str, Any]] = []
        self._t0 = time.perf_counter()

    def log_epoch(self, model_name: str, epoch: int, **losses: float) -> None:
        """Record one epoch's named loss/metric values."""
        row: dict[str, Any] = {"model": model_name, "epoch": int(epoch)}
        row.update({k: float(v) for k, v in losses.items()})
        self.epoch_records.append(row)

    def save_loss_history(self, filename_stem: str) -> Path:
        """Persist recorded epoch losses to CSV inside artifacts/logs/."""
        df = pd.DataFrame(self.epoch_records)
        out_csv = self.logs_dir / f"{filename_stem}_losses.csv"
        df.to_csv(out_csv, index=False)
        return out_csv

    def plot_loss_curves(
        self,
        out_filename: str,
        title: str,
        loss_cols: list[str] | None = None,
    ) -> Path | None:
        """Generate multi-panel high-DPI loss curve PNG for presentation."""
        if not self.epoch_records:
            return None
        df = pd.DataFrame(self.epoch_records)
        models = df["model"].unique().tolist()
        if loss_cols is None:
            loss_cols = [c for c in df.columns if c not in ("model", "epoch")]
        loss_cols = [c for c in loss_cols if c in df.columns]
        if not loss_cols:
            return None

        n_cols = len(loss_cols)
        fig, axes = plt.subplots(1, n_cols, figsize=(5.2 * n_cols, 4.0), squeeze=False)
        for idx, col in enumerate(loss_cols):
            ax = axes[0, idx]
            for m in models:
                sub = df[df["model"] == m].dropna(subset=[col])
                if not sub.empty:
                    ax.plot(sub["epoch"], sub[col], label=m, linewidth=1.8)
            ax.set_title(col.replace("_", " ").title())
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss / Metric")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        fig.suptitle(title, fontsize=12, fontweight="bold")
        fig.tight_layout()
        out_path = self.pres_dir / out_filename
        fig.savefig(out_path, dpi=220)
        plt.close(fig)
        return out_path

    def save_table(self, df: pd.DataFrame, filename: str) -> Path:
        """Save benchmark table CSV into the branch's presentation folder."""
        out_path = self.pres_dir / filename
        df.to_csv(out_path, index=False)
        return out_path

    def save_json(self, payload: dict[str, Any], filename: str) -> Path:
        """Save structured JSON report into the branch's presentation folder."""
        out_path = self.pres_dir / filename
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        return out_path

    def update_master_ledger(self, section_key: str, summary: dict[str, Any]) -> Path:
        """Merge section summary (metrics, timings, peak VRAM) into 09_summary/master_ablation_ledger.json."""
        master_path = self.summary_dir / "master_ablation_ledger.json"
        if master_path.exists():
            with open(master_path, "r", encoding="utf-8") as f:
                master = json.load(f)
        else:
            master = {}
        summary_copy = dict(summary)
        summary_copy["elapsed_wall_sec"] = round(time.perf_counter() - self._t0, 2)
        summary_copy["peak_vram_mb"] = round(get_peak_vram_mb(), 1)
        master[section_key] = summary_copy
        with open(master_path, "w", encoding="utf-8") as f:
            json.dump(master, f, indent=2, default=str)
        return master_path


def get_peak_vram_mb() -> float:
    """Query PyTorch peak CUDA memory allocated in MB (0.0 on CPU)."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024**2))
    except ImportError:
        pass
    return 0.0
