"""Configuration, seeding, and device utilities."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import os

ROOT_DIR = Path(os.environ.get("SEAMGUARD_ROOT", Path(__file__).resolve().parents[2]))
CONFIGS_DIR = ROOT_DIR / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file safely."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_all_configs() -> dict[str, dict[str, Any]]:
    """Load all project YAML configuration files keyed by stem."""
    return {p.stem: load_yaml(p) for p in sorted(CONFIGS_DIR.glob("*.yaml"))}


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch if available."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def get_device(prefer_cuda: bool = True) -> str:
    """Return 'cuda' when available and requested, else 'cpu'."""
    if not prefer_cuda:
        return "cpu"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def ensure_project_dirs() -> None:
    """Create all canonical workspace directories."""
    subdirs = [
        "data/raw/manuals",
        "data/raw/vision",
        "data/raw/telemetry",
        "data/synthetic",
        "data/processed",
        "data/vector_store",
        "artifacts/checkpoints",
        "artifacts/logs",
        "artifacts/presentation/01_architecture",
        "artifacts/presentation/02_tabular",
        "artifacts/presentation/03_uncertainty",
        "artifacts/presentation/04_anomaly_ood",
        "artifacts/presentation/05_domain_gen",
        "artifacts/presentation/06_vision_telemetry",
        "artifacts/presentation/07_causal_bo",
        "artifacts/presentation/08_rag",
        "artifacts/presentation/09_summary",
    ]
    for rel in subdirs:
        (ROOT_DIR / rel).mkdir(parents=True, exist_ok=True)
