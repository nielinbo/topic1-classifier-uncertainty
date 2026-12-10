# -*- coding: utf-8 -*-
"""Central configuration loader (single source of truth: ``configs/config.json``).

All modules import ``CONFIG`` / ``ROOT`` from here so that paths, seeds and
Monte-Carlo settings are defined exactly once (see ``docs/PROJECT_SPEC.md``).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.json"

with open(CONFIG_PATH, "r", encoding="utf-8") as _fh:
    CONFIG = json.load(_fh)


def path_of(key: str) -> Path:
    """Absolute path of a directory declared under ``paths`` in the config."""
    rel = CONFIG["paths"][key]
    out = ROOT / rel
    out.mkdir(parents=True, exist_ok=True)
    return out


def dataset_names() -> list[str]:
    return list(CONFIG["datasets"].keys())


def model_names() -> list[str]:
    return list(CONFIG["models"].keys())


def train_seeds() -> list[int]:
    return [int(s) for s in CONFIG["train_seeds"]]


def class_names(dataset: str) -> list[str]:
    return list(CONFIG["datasets"][dataset]["classes"])


def stem(dataset: str, model: str, seed: int) -> str:
    """Canonical artifact stem: ``{dataset}__{model}__seed{k}``."""
    return f"{dataset}__{model}__seed{int(seed)}"


def bootstrap_seed(*parts: object) -> int:
    """Deterministic bootstrap seed derived from a SHA-256 (never Python hash)."""
    import hashlib

    base = CONFIG["bootstrap"]["seed"]
    payload = "|".join([str(base), *(str(p) for p in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")
