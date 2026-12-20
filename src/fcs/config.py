"""Configuration loading, logging and deterministic seeding."""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config (default ``configs/full.yaml`` or ``$FCS_CONFIG``)."""
    path = Path(path or os.environ.get("FCS_CONFIG", ROOT / "configs/full.yaml"))
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    return cfg


def resolve(cfg: dict[str, Any], key: str) -> Path:
    """Return an absolute, created directory for ``cfg['paths'][key]``."""
    p = Path(cfg["paths"][key])
    p = p if p.is_absolute() else ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:  # pragma: no cover
        pass
