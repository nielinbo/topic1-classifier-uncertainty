# -*- coding: utf-8 -*-
"""Deterministic training CLI for the classifier-uncertainty experiments.

Contract: ``docs/PROJECT_SPEC.md`` section 2 (``src/train.py``, model-eng).

Commands (always run from the project root)::

    python src/train.py --select-hparams
    python src/train.py --run-all
    python src/train.py --dataset uci --model logreg --seed 0

Artifacts (per run, canonical stem ``{dataset}__{model}__seed{k}``):

* ``results/predictions/{stem}.npz`` : ``y_true``, ``y_pred``, ``prob``,
  ``test_idx``, ``classes``   (UCI ``prob`` always has two columns ``[p0, p1]``)
* ``results/metrics/{stem}.json`` : config / val / metrics / per_class / confusion / env
* ``results/logs/{stem}.log`` : per-epoch train/val loss and accuracy

Design notes
------------
* Everything is deterministic: ``random`` / ``numpy`` / ``torch`` seeds, the
  DataLoader shuffle generator, ``torch.use_deterministic_algorithms(True)``,
  ``torch.set_num_threads(6)`` and ``num_workers=0``.  Repeated runs of the same
  command must be bit-identical in metrics and predictions.
* Early stopping monitors the **validation loss** (patience=5, min_epochs=3) and
  restores the weights of the best validation epoch.
* Hyper-parameter selection uses **only seed=0 + validation loss** (never the
  test set); the chosen ``(lr, weight_decay)`` are frozen in
  ``configs/selected_hyperparams.json`` and reused by all 5 seeds.
* Metrics are computed by ``metrics_and_intervals.metrics_all`` (stats-eng, contract
  3.1/3.2); this script keeps no local metric implementation.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import CONFIG, ROOT, class_names, path_of, stem
from models import build_model, count_params, hidden_sizes

# --------------------------------------------------------------------------- #
# Metrics: reuse stats-eng's implementation (contract 3.1 / 2.3).
# --------------------------------------------------------------------------- #
from metrics_and_intervals import metrics_all  # stats-eng, contract 3.1/3.2

METRICS_SOURCE = "metrics_and_intervals.metrics_all"


# --------------------------------------------------------------------------- #
# Constants from the frozen config
# --------------------------------------------------------------------------- #
TRAINING_CFG = CONFIG["training"]
BATCH_SIZE = int(TRAINING_CFG["batch_size"])
PATIENCE = int(TRAINING_CFG["patience"])
MIN_EPOCHS = int(TRAINING_CFG["min_epochs"])
NUM_THREADS = int(TRAINING_CFG["num_threads"])
DATASETS = list(CONFIG["datasets"].keys())  # ["fashion_mnist", "uci"]
MODELS = list(CONFIG["models"].keys())  # ["logreg", "mlp"]
TRAIN_SEEDS = [int(s) for s in CONFIG["train_seeds"]]
EVAL_BATCH_SIZE = 1024
SELECTED_HPARAMS_PATH = ROOT / "configs" / "selected_hyperparams.json"

# Process-level cache: preprocessing does not depend on the training seed.
_BUNDLE_CACHE: dict[str, dict[str, Any]] = {}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _seed_everything(seed: int) -> None:
    """Full determinism setup (contract 2.2)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(NUM_THREADS)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)!r}")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=_json_default)
        fh.write("\n")
    os.replace(tmp, path)


def _resolve_dirs(results_root: Path | None = None) -> dict[str, Path]:
    if results_root is None:
        return {
            "predictions": path_of("predictions"),
            "metrics": path_of("metrics"),
            "logs": path_of("logs"),
        }
    root = Path(results_root)
    dirs = {
        "predictions": root / "predictions",
        "metrics": root / "metrics",
        "logs": root / "logs",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


# --------------------------------------------------------------------------- #
# Data preparation (contract 1.4: data-eng's src/data.py)
# --------------------------------------------------------------------------- #
def _split_arrays(splits: dict, dataset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    entry = splits[dataset]
    train_idx = np.asarray(entry["train_idx"], dtype=np.int64)
    val_idx = np.asarray(entry["val_idx"], dtype=np.int64)
    test_idx = np.asarray(entry["test_idx"], dtype=np.int64)
    return train_idx, val_idx, test_idx


def load_bundle(dataset: str) -> dict[str, Any]:
    """Load + preprocess one dataset, returning torch tensors and metadata.

    ``data.load_split_arrays`` returns the three raw subsets already indexed by
    the saved splits; ``data.preprocess_dataset`` then fits the preprocessing
    parameters on the **training split only** and applies a row-wise transform
    (no reordering), so ``x_test`` rows are in exactly the order of
    ``splits[dataset]["test_idx"]`` (asserted below).
    """
    if dataset in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[dataset]

    import data as data_mod  # deferred import: src/data.py is owned by data-eng

    splits = data_mod.get_splits(ROOT)
    if dataset not in splits:
        raise KeyError(f"dataset {dataset!r} missing from results/splits/splits.json")
    entry = splits[dataset]
    train_idx, val_idx, test_idx = _split_arrays(splits, dataset)

    parts = data_mod.load_split_arrays(ROOT, dataset)
    x_train, x_val, x_test, preprocess_params = data_mod.preprocess_dataset(
        dataset,
        parts["x_train_raw"],
        parts["x_val_raw"],
        parts["x_test_raw"],
        splits,
        ROOT,
    )
    x_train = np.asarray(x_train, dtype=np.float32)
    x_val = np.asarray(x_val, dtype=np.float32)
    x_test = np.asarray(x_test, dtype=np.float32)
    y_train = np.asarray(parts["y_train"], dtype=np.int64)
    y_val = np.asarray(parts["y_val"], dtype=np.int64)
    y_test = np.asarray(parts["y_test"], dtype=np.int64)

    n_test_expected = int(len(test_idx))
    if x_test.shape[0] != n_test_expected:
        raise AssertionError(
            f"{dataset}: x_test has {x_test.shape[0]} rows but splits test_idx has "
            f"{n_test_expected}; row order/alignment broken in data.preprocess_dataset"
        )
    if not (x_train.shape[0] == len(train_idx) and x_val.shape[0] == len(val_idx)):
        raise AssertionError(f"{dataset}: train/val row counts do not match split indices")

    n_classes = int(CONFIG["datasets"][dataset]["n_classes"])
    if dataset == "uci":
        expected_test = int(CONFIG["datasets"]["uci"]["n_test"])
        if n_test_expected != expected_test:
            print(
                f"[INFO] uci: test_idx has {n_test_expected} rows (config nominal "
                f"{expected_test}); using the actual split.",
                file=sys.stderr,
            )

    bundle = {
        "dataset": dataset,
        "x_train": torch.from_numpy(np.ascontiguousarray(x_train)),
        "y_train": torch.from_numpy(np.ascontiguousarray(y_train)),
        "x_val": torch.from_numpy(np.ascontiguousarray(x_val)),
        "y_val": torch.from_numpy(np.ascontiguousarray(y_val)),
        "x_test": torch.from_numpy(np.ascontiguousarray(x_test)),
        "y_test": y_test,
        "test_idx": test_idx,
        "in_dim": int(x_train.shape[1]),
        "n_classes": n_classes,
        "classes": class_names(dataset),
        "split_sha256": entry["sha256"],
        "n_train": int(x_train.shape[0]),
        "n_val": int(x_val.shape[0]),
        "n_test": int(x_test.shape[0]),
        "preprocess_params": preprocess_params,
    }
    _BUNDLE_CACHE[dataset] = bundle
    return bundle


# --------------------------------------------------------------------------- #
# Training / evaluation primitives
# --------------------------------------------------------------------------- #
def _make_loss(binary: bool) -> nn.Module:
    return nn.BCEWithLogitsLoss() if binary else nn.CrossEntropyLoss()


def _forward_loss(
    model: nn.Module, xb: torch.Tensor, yb: torch.Tensor, criterion: nn.Module, binary: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = model(xb)
    if binary:
        logits = logits.squeeze(1)  # [B, 1] -> [B]
        loss = criterion(logits, yb.to(torch.float32))
    else:
        loss = criterion(logits, yb)
    return logits, loss


def _predictions_from_logits(logits: torch.Tensor, binary: bool) -> torch.Tensor:
    if binary:
        return (logits > 0).long()
    return logits.argmax(dim=1)


@torch.no_grad()
def evaluate_loss_acc(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
    binary: bool,
) -> tuple[float, float]:
    model.eval()
    n = int(x.shape[0])
    total_loss = 0.0
    correct = 0
    for start in range(0, n, EVAL_BATCH_SIZE):
        xb = x[start : start + EVAL_BATCH_SIZE]
        yb = y[start : start + EVAL_BATCH_SIZE]
        logits, loss = _forward_loss(model, xb, yb, criterion, binary)
        total_loss += float(loss.item()) * int(xb.shape[0])
        correct += int((_predictions_from_logits(logits, binary) == yb).sum().item())
    return total_loss / n, correct / n


def train_model(
    bundle: dict[str, Any],
    model_name: str,
    seed: int,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    log_handle,
    echo_epochs: bool = False,
) -> dict[str, Any]:
    """Train one model with early stopping on the validation loss."""
    binary = int(bundle["n_classes"]) == 2
    n_classes = int(bundle["n_classes"])

    _seed_everything(seed)
    model = build_model(model_name, int(bundle["in_dim"]), n_classes)
    n_params = count_params(model)
    criterion = _make_loss(binary)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    loader = DataLoader(
        TensorDataset(bundle["x_train"], bundle["y_train"]),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
        drop_last=False,
    )

    header = (
        f"# dataset={bundle['dataset']} model={model_name} seed={int(seed)} "
        f"lr={float(lr)} weight_decay={float(weight_decay)} max_epochs={int(max_epochs)} "
        f"patience={PATIENCE} min_epochs={MIN_EPOCHS} batch_size={BATCH_SIZE}\n"
        f"# in_dim={bundle['in_dim']} n_classes={n_classes} n_params={n_params} "
        f"n_train={bundle['n_train']} n_val={bundle['n_val']} n_test={bundle['n_test']}\n"
    )
    log_handle.write(header)
    log_handle.flush()

    x_val, y_val = bundle["x_val"], bundle["y_val"]
    best_val_loss = math.inf
    best_val_acc = float("nan")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_run = 0

    train_start = time.perf_counter()
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        seen = 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            logits, loss = _forward_loss(model, xb, yb, criterion, binary)
            loss.backward()
            optimizer.step()

            batch = int(xb.shape[0])
            running_loss += float(loss.item()) * batch
            correct += int((_predictions_from_logits(logits, binary) == yb).sum().item())
            seen += batch
        train_loss = running_loss / seen
        train_acc = correct / seen

        val_loss, val_acc = evaluate_loss_acc(model, x_val, y_val, criterion, binary)
        epochs_run = epoch

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = float(val_loss)
            best_val_acc = float(val_acc)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        since_best = epoch - best_epoch if best_epoch else 0

        line = (
            f"epoch {epoch:03d} | train_loss {train_loss:.6f} | train_acc {train_acc:.6f} | "
            f"val_loss {val_loss:.6f} | val_acc {val_acc:.6f} | "
            f"best_epoch {best_epoch:03d} | since_best {since_best:02d}"
            f"{' | *improved' if improved else ''}\n"
        )
        log_handle.write(line)
        log_handle.flush()
        if echo_epochs:
            print(line, end="")

        if epoch >= MIN_EPOCHS and (epoch - best_epoch) >= PATIENCE:
            break
    train_time_sec = time.perf_counter() - train_start

    if best_state is not None:
        model.load_state_dict(best_state)
    val_loss, val_acc = evaluate_loss_acc(model, x_val, y_val, criterion, binary)

    footer = (
        f"# stop: best_epoch={best_epoch} epochs_run={epochs_run} "
        f"val_loss={val_loss:.8f} val_acc={val_acc:.8f} train_time_sec={train_time_sec:.3f}\n"
    )
    log_handle.write(footer)
    log_handle.flush()

    return {
        "model": model,
        "n_params": n_params,
        "best_epoch": int(best_epoch),
        "epochs_run": int(epochs_run),
        "val_loss": float(val_loss),
        "val_acc": float(val_acc),
        "train_time_sec": float(train_time_sec),
        "binary": binary,
    }


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor, binary: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(prob [N, C] float32, y_pred [N] int64)`` in input order."""
    model.eval()
    n = int(x.shape[0])
    chunks: list[np.ndarray] = []
    for start in range(0, n, EVAL_BATCH_SIZE):
        xb = x[start : start + EVAL_BATCH_SIZE]
        logits = model(xb)
        if binary:
            p1 = torch.sigmoid(logits.squeeze(1)).to(torch.float64)
            prob = torch.stack([1.0 - p1, p1], dim=1)
        else:
            prob = torch.softmax(logits.to(torch.float64), dim=1)
        chunks.append(prob.cpu().numpy())
    prob = np.concatenate(chunks, axis=0).astype(np.float32)
    y_pred = np.argmax(prob, axis=1).astype(np.int64)
    return prob, y_pred


# --------------------------------------------------------------------------- #
# Hyper-parameter selection (seed=0 validation loss only)
# --------------------------------------------------------------------------- #
def _grid() -> list[tuple[float, float]]:
    lrs = [float(v) for v in TRAINING_CFG["hparam_grid"]["lr"]]
    wds = [float(v) for v in TRAINING_CFG["hparam_grid"]["weight_decay"]]
    return [(lr, wd) for lr in lrs for wd in wds]


def _choose_trial(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Lowest validation loss; ties -> smaller lr, then smaller weight_decay."""
    min_loss = min(float(t["val_loss"]) for t in trials)
    tied = [t for t in trials if abs(float(t["val_loss"]) - min_loss) <= 1e-12]
    tied.sort(key=lambda t: (float(t["lr"]), float(t["weight_decay"])))
    return tied[0]


def select_hparams(
    results_root: Path | None = None,
    max_epochs_override: int | None = None,
    echo_epochs: bool = False,
) -> dict[str, Any]:
    dirs = _resolve_dirs(results_root)
    selection_logs = dirs["logs"] / "hparam_selection"
    selection_logs.mkdir(parents=True, exist_ok=True)
    out_path = (
        SELECTED_HPARAMS_PATH if results_root is None else dirs["logs"].parent / "selected_hyperparams.json"
    )

    selection_seed = int(CONFIG["primary_seed"])
    grid = _grid()
    payload: dict[str, Any] = {
        "selection_seed": selection_seed,
        "criterion": (
            "minimum validation loss at seed=0; ties broken by smaller lr, then "
            "smaller weight_decay; test set never used"
        ),
        "grid": {
            "lr": [float(v) for v in TRAINING_CFG["hparam_grid"]["lr"]],
            "weight_decay": [float(v) for v in TRAINING_CFG["hparam_grid"]["weight_decay"]],
        },
        "training": {
            "optimizer": "adam",
            "batch_size": BATCH_SIZE,
            "patience": PATIENCE,
            "min_epochs": MIN_EPOCHS,
        },
        "split_sha256": {},
        "datasets": {},
        "selected": {},
    }

    print("=" * 78)
    print("Hyper-parameter selection: seed=0, validation loss only (test set untouched)")
    print("=" * 78)
    for dataset in DATASETS:
        bundle = load_bundle(dataset)
        payload["split_sha256"][dataset] = bundle["split_sha256"]
        ds_entry: dict[str, Any] = {}
        payload["datasets"][dataset] = ds_entry
        payload["selected"][dataset] = {}
        for model_name in MODELS:
            max_epochs = (
                int(max_epochs_override)
                if max_epochs_override is not None
                else int(TRAINING_CFG["max_epochs"][dataset][model_name])
            )
            trials: list[dict[str, Any]] = []
            for lr, wd in grid:
                tag = f"{dataset}__{model_name}__lr{lr:g}__wd{wd:g}"
                log_path = selection_logs / f"{tag}.log"
                trial: dict[str, Any] = {"lr": float(lr), "weight_decay": float(wd)}
                with open(log_path, "w", encoding="utf-8") as log_handle:
                    result = train_model(
                        bundle,
                        model_name,
                        selection_seed,
                        lr,
                        wd,
                        max_epochs,
                        log_handle,
                        echo_epochs=echo_epochs,
                    )
                trial.update(
                    {
                        "val_loss": result["val_loss"],
                        "val_acc": result["val_acc"],
                        "best_epoch": result["best_epoch"],
                        "epochs_run": result["epochs_run"],
                        "train_time_sec": result["train_time_sec"],
                        "n_params": result["n_params"],
                        "max_epochs": max_epochs,
                    }
                )
                trials.append(trial)
                print(
                    f"  [{dataset:13s} | {model_name:6s}] lr={lr:<7g} wd={wd:<8g} "
                    f"val_loss={result['val_loss']:.8f} val_acc={result['val_acc']:.6f} "
                    f"best_epoch={result['best_epoch']:3d} epochs={result['epochs_run']:3d} "
                    f"time={result['train_time_sec']:7.2f}s"
                )
            chosen = _choose_trial(trials)
            selected = {
                "lr": float(chosen["lr"]),
                "weight_decay": float(chosen["weight_decay"]),
                "val_loss": float(chosen["val_loss"]),
                "val_acc": float(chosen["val_acc"]),
                "best_epoch": int(chosen["best_epoch"]),
                "epochs_run": int(chosen["epochs_run"]),
                "max_epochs": int(chosen["max_epochs"]),
            }
            ds_entry[model_name] = {"trials": trials, "selected": selected}
            payload["selected"][dataset][model_name] = dict(selected)
            print(
                f"  -> SELECTED {dataset}/{model_name}: lr={selected['lr']:g} "
                f"weight_decay={selected['weight_decay']:g} val_loss={selected['val_loss']:.8f}"
            )

    _write_json(out_path, payload)
    print(f"[select-hparams] wrote {out_path}")
    return payload


def load_selected_hparams(dataset: str, model_name: str) -> tuple[float, float]:
    if not SELECTED_HPARAMS_PATH.exists():
        raise SystemExit(
            f"{SELECTED_HPARAMS_PATH} not found; run `python src/train.py --select-hparams` first."
        )
    with open(SELECTED_HPARAMS_PATH, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    try:
        entry = payload["selected"][dataset][model_name]
        return float(entry["lr"]), float(entry["weight_decay"])
    except KeyError as exc:  # pragma: no cover - defensive
        raise SystemExit(
            f"{SELECTED_HPARAMS_PATH} lacks selected hyper-parameters for "
            f"{dataset}/{model_name}; re-run --select-hparams."
        ) from exc


# --------------------------------------------------------------------------- #
# Single run: train + evaluate + persist artifacts
# --------------------------------------------------------------------------- #
def run_one(
    dataset: str,
    model_name: str,
    seed: int,
    *,
    force: bool = False,
    results_root: Path | None = None,
    max_epochs_override: int | None = None,
    lr_override: float | None = None,
    weight_decay_override: float | None = None,
    echo_epochs: bool = True,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    dirs = _resolve_dirs(results_root)
    name = stem(dataset, model_name, seed)
    pred_path = dirs["predictions"] / f"{name}.npz"
    metrics_path = dirs["metrics"] / f"{name}.json"
    log_path = dirs["logs"] / f"{name}.log"

    if not force and pred_path.exists() and metrics_path.exists():
        print(f"[skip] {name}: artifacts already exist")
        return {"stem": name, "status": "skipped"}

    if lr_override is not None and weight_decay_override is not None:
        lr, weight_decay = float(lr_override), float(weight_decay_override)
    else:
        lr, weight_decay = load_selected_hparams(dataset, model_name)

    max_epochs = (
        int(max_epochs_override)
        if max_epochs_override is not None
        else int(TRAINING_CFG["max_epochs"][dataset][model_name])
    )
    bundle = load_bundle(dataset)
    n_classes = int(bundle["n_classes"])

    print(
        f"[run] {name}: lr={lr:g} weight_decay={weight_decay:g} max_epochs={max_epochs} "
        f"(n_train={bundle['n_train']}, n_val={bundle['n_val']}, n_test={bundle['n_test']}, "
        f"in_dim={bundle['in_dim']}, n_classes={n_classes})"
    )
    with open(log_path, "w", encoding="utf-8") as log_handle:
        result = train_model(
            bundle,
            model_name,
            seed,
            lr,
            weight_decay,
            max_epochs,
            log_handle,
            echo_epochs=echo_epochs,
        )
        model = result["model"]
        prob, y_pred = predict_proba(model, bundle["x_test"], result["binary"])
        y_true = np.asarray(bundle["y_test"], dtype=np.int64)
        test_idx = np.asarray(bundle["test_idx"], dtype=np.int64)

        if prob.shape[0] != len(y_true) or y_pred.shape[0] != len(y_true):
            raise AssertionError("prediction length mismatch")
        if not np.isfinite(prob).all():
            raise AssertionError(f"{name}: non-finite probabilities")
        row_sums = prob.astype(np.float64).sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-4):
            raise AssertionError(f"{name}: probability rows do not sum to 1")
        if prob.shape[1] != n_classes:
            raise AssertionError(f"{name}: prob has {prob.shape[1]} columns, expected {n_classes}")

        metrics = metrics_all(y_true, prob, bundle["classes"])
        total_time_sec = time.perf_counter() - t_start

        payload = {
            "dataset": dataset,
            "model": model_name,
            "seed": int(seed),
            "n_params": int(result["n_params"]),
            "config": {
                "arch": {"hidden": list(hidden_sizes(model_name, n_classes))},
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "batch_size": BATCH_SIZE,
                "max_epochs": int(max_epochs),
                "patience": PATIENCE,
                "min_epochs": MIN_EPOCHS,
                "optimizer": "adam",
            },
            "split_sha256": bundle["split_sha256"],
            "n_test": int(len(y_true)),
            "val": {
                "acc": float(result["val_acc"]),
                "loss": float(result["val_loss"]),
                "best_epoch": int(result["best_epoch"]),
                "epochs_run": int(result["epochs_run"]),
            },
            "metrics": {
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "macro_auc": metrics["macro_auc"],
                "macro_ap": metrics["macro_ap"],
                "kappa": metrics["kappa"],
            },
            "per_class": metrics["per_class"],
            "confusion": metrics["confusion"],
            "train_time_sec": float(result["train_time_sec"]),
            "total_time_sec": float(total_time_sec),
            "env": {
                "torch": str(torch.__version__),
                "numpy": str(np.__version__),
                "python": f"{sys.version_info.major}.{sys.version_info.minor}",
                "device": "cpu",
                "torch_num_threads": int(torch.get_num_threads()),
                "deterministic_algorithms": True,
            },
            "metrics_source": METRICS_SOURCE,
        }

        # Predictions (contract 2.3): exactly the required keys.
        tmp_npz = pred_path.with_name(pred_path.name + ".tmp")
        with open(tmp_npz, "wb") as fh:
            np.savez(
                fh,
                y_true=y_true.astype(np.int64),
                y_pred=y_pred.astype(np.int64),
                prob=prob.astype(np.float32),
                test_idx=test_idx.astype(np.int64),
                classes=np.asarray(bundle["classes"]),
            )
        os.replace(tmp_npz, pred_path)
        _write_json(metrics_path, payload)

        log_handle.write(
            f"# test: n={len(y_true)} acc={metrics['accuracy']:.6f} "
            f"macro_f1={metrics['macro_f1']:.6f} macro_auc={metrics['macro_auc']:.6f} "
            f"macro_ap={metrics['macro_ap']:.6f} kappa={metrics['kappa']:.6f}\n"
            f"# total_time_sec={total_time_sec:.3f}\n"
        )

    print(
        f"[done] {name}: val_loss={result['val_loss']:.6f} val_acc={result['val_acc']:.6f} "
        f"test_acc={metrics['accuracy']:.6f} test_macro_f1={metrics['macro_f1']:.6f} "
        f"best_epoch={result['best_epoch']} epochs={result['epochs_run']} "
        f"train={result['train_time_sec']:.2f}s total={total_time_sec:.2f}s"
    )
    print(f"       -> {pred_path}")
    print(f"       -> {metrics_path}")
    return {
        "stem": name,
        "status": "done",
        "pred_path": str(pred_path),
        "metrics_path": str(metrics_path),
        "log_path": str(log_path),
        "test_acc": float(metrics["accuracy"]),
        "train_time_sec": float(result["train_time_sec"]),
        "total_time_sec": float(total_time_sec),
    }


def run_all(
    *,
    force: bool = False,
    results_root: Path | None = None,
    max_epochs_override: int | None = None,
) -> list[dict[str, Any]]:
    if not SELECTED_HPARAMS_PATH.exists():
        raise SystemExit(
            f"{SELECTED_HPARAMS_PATH} not found; run `python src/train.py --select-hparams` first."
        )
    print("=" * 78)
    print(
        f"--run-all: {len(TRAIN_SEEDS)} seeds x {len(DATASETS)} datasets x {len(MODELS)} models "
        f"= {len(TRAIN_SEEDS) * len(DATASETS) * len(MODELS)} runs "
        "(existing artifacts are skipped)"
    )
    print("=" * 78)
    outcomes: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for seed in TRAIN_SEEDS:
        for dataset in DATASETS:
            for model_name in MODELS:
                outcomes.append(
                    run_one(
                        dataset,
                        model_name,
                        seed,
                        force=force,
                        results_root=results_root,
                        max_epochs_override=max_epochs_override,
                        echo_epochs=False,
                    )
                )
    elapsed = time.perf_counter() - t_all
    done = sum(1 for o in outcomes if o.get("status") == "done")
    skipped = sum(1 for o in outcomes if o.get("status") == "skipped")
    total_train = sum(float(o.get("train_time_sec", 0.0)) for o in outcomes)
    print("=" * 78)
    print(
        f"--run-all finished: {done} trained, {skipped} skipped, "
        f"wall={elapsed / 60.0:.2f} min, sum(train_time)={total_train / 60.0:.2f} min"
    )
    print("=" * 78)
    return outcomes


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Deterministic training for topic1 (FashionMNIST / UCI, logreg / MLP). "
            "Contract: docs/PROJECT_SPEC.md section 2."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=DATASETS, help="dataset to train on")
    parser.add_argument("--model", choices=MODELS, help="model family")
    parser.add_argument("--seed", type=int, help="training seed (formal runs: 0..4)")
    parser.add_argument(
        "--select-hparams",
        action="store_true",
        help="run the 4-point (lr, weight_decay) grid on seed=0 validation loss and "
        "write configs/selected_hyperparams.json",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="train all seeds x datasets x models (20 runs); skip existing artifacts",
    )
    # Developer-only overrides (smoke tests / reproducibility checks; never used
    # for the formal results).  They write under --results-root when given, so the
    # official artifact namespace is not polluted.
    parser.add_argument("--force", action="store_true", help="re-train even if artifacts exist")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="override the results root (developer smoke/reproducibility checks)",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="override max_epochs (developer smoke checks only)",
    )
    parser.add_argument("--lr", type=float, default=None, help="override selected lr (developer use)")
    parser.add_argument(
        "--weight-decay", type=float, default=None, help="override selected weight decay (developer use)"
    )
    parser.add_argument("--quiet", action="store_true", help="do not echo per-epoch lines")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    torch.set_num_threads(NUM_THREADS)
    torch.use_deterministic_algorithms(True)

    modes = [bool(args.select_hparams), bool(args.run_all)]
    if sum(modes) > 1:
        parser.error("--select-hparams and --run-all are mutually exclusive")
    if not any(modes) and (args.dataset is None or args.model is None or args.seed is None):
        parser.error("either --select-hparams, --run-all, or --dataset/--model/--seed is required")
    if any(modes) and (args.dataset is not None or args.model is not None or args.seed is not None):
        parser.error("--dataset/--model/--seed cannot be combined with --select-hparams/--run-all")

    if args.select_hparams:
        select_hparams(
            results_root=args.results_root,
            max_epochs_override=args.max_epochs,
            echo_epochs=not args.quiet,
        )
        return 0
    if args.run_all:
        run_all(
            force=args.force,
            results_root=args.results_root,
            max_epochs_override=args.max_epochs,
        )
        return 0

    run_one(
        args.dataset,
        args.model,
        int(args.seed),
        force=args.force,
        results_root=args.results_root,
        max_epochs_override=args.max_epochs,
        lr_override=args.lr,
        weight_decay_override=args.weight_decay,
        echo_epochs=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
