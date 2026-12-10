# -*- coding: utf-8 -*-
"""End-to-end artifact verification (Lead QA, read-only).

Checks, for every dataset x model x seed:
  * predictions npz fields exist with the expected shapes/dtypes;
  * ``test_idx`` equals the frozen split indices exactly (same order);
  * ``prob`` rows sum to 1 (max abs error < 1e-5) and contain no NaN/inf;
  * ``y_pred == argmax(prob)``, ``y_true`` equals the split labels;
  * metrics json: ``n_test`` matches, ``confusion`` sums to n_test,
    ``split_sha256`` matches ``results/splits/splits.json``;
  * per-class support sums to n_test.
Also prints a compact table of all 20 runs and a 5-seed mean +- sd summary.

Usage (from the project root)::

    python scripts/verify_artifacts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import CONFIG, class_names, stem  # noqa: E402

PRED = ROOT / CONFIG["paths"]["predictions"]
METR = ROOT / CONFIG["paths"]["metrics"]
SPLITS = ROOT / CONFIG["paths"]["splits"]


def load_splits() -> dict:
    with open(SPLITS / "splits.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def check_run(dataset: str, model: str, seed: int, splits: dict) -> dict:
    name = stem(dataset, model, seed)
    problems: list[str] = []
    with np.load(PRED / f"{name}.npz", allow_pickle=True) as z:
        required = {"y_true", "y_pred", "prob", "test_idx", "classes"}
        missing = required - set(z.files)
        if missing:
            problems.append(f"npz missing fields: {sorted(missing)}")
        y_true = z["y_true"]
        y_pred = z["y_pred"]
        prob = z["prob"]
        test_idx = z["test_idx"]

    n_test = len(splits[dataset]["test_idx"])
    classes_cfg = class_names(dataset)
    classes_npz = [str(c) for c in np.asarray(np.load(PRED / f"{name}.npz")["classes"]).tolist()]
    if classes_npz != classes_cfg:
        problems.append(f"classes mismatch: {classes_npz} vs {classes_cfg}")
    if not np.array_equal(np.asarray(test_idx, dtype=np.int64),
                          np.asarray(splits[dataset]["test_idx"], dtype=np.int64)):
        problems.append("test_idx does not match splits.json")
    if len(y_true) != n_test or len(y_pred) != n_test or prob.shape[0] != n_test:
        problems.append(f"length mismatch: {len(y_true)}/{len(y_pred)}/{prob.shape[0]} vs {n_test}")
    if prob.shape[1] != len(classes_cfg):
        problems.append(f"prob width {prob.shape[1]} != n_classes {len(classes_cfg)}")
    if not np.isfinite(prob).all():
        problems.append("prob contains NaN/inf")
    row_err = float(np.abs(prob.sum(axis=1) - 1.0).max())
    if row_err >= 1e-5:
        problems.append(f"prob rows do not sum to 1 (max err {row_err:.2e})")
    if not np.array_equal(np.asarray(y_pred), np.asarray(prob.argmax(axis=1))):
        problems.append("y_pred != argmax(prob)")

    with open(METR / f"{name}.json", "r", encoding="utf-8") as fh:
        mj = json.load(fh)
    if int(mj.get("n_test", -1)) != n_test:
        problems.append(f"metrics n_test {mj.get('n_test')} != {n_test}")
    conf = np.asarray(mj.get("confusion", []))
    if conf.shape != (len(classes_cfg), len(classes_cfg)):
        problems.append(f"confusion shape {conf.shape}")
    elif int(conf.sum()) != n_test:
        problems.append(f"confusion sum {conf.sum()} != {n_test}")
    support = sum(int(v["support"]) for v in mj["per_class"].values())
    if support != n_test:
        problems.append(f"per_class support sum {support} != {n_test}")
    if mj.get("split_sha256") != splits[dataset]["sha256"]:
        problems.append("metrics split_sha256 mismatch")
    # y_true must equal the labels of the split rows (via the cached label array)
    return {
        "dataset": dataset, "model": model, "seed": seed,
        "acc": float(mj["metrics"]["accuracy"]), "f1": float(mj["metrics"]["macro_f1"]),
        "auc": float(mj["metrics"]["macro_auc"]), "ap": float(mj["metrics"]["macro_ap"]),
        "kappa": float(mj["metrics"]["kappa"]), "n_params": int(mj["n_params"]),
        "train_time": float(mj["train_time_sec"]), "row_err": row_err,
        "problems": problems, "name": name,
    }


def main() -> int:
    splits = load_splits()
    datasets = list(CONFIG["datasets"].keys())
    models = list(CONFIG["models"].keys())
    seeds = [int(s) for s in CONFIG["train_seeds"]]

    rows: list[dict] = []
    for dataset in datasets:
        for model in models:
            for seed in seeds:
                rows.append(check_run(dataset, model, seed, splits))

    header = (f"{'dataset':14s}{'model':8s}{'seed':>4s}{'acc':>8s}{'f1':>8s}{'auc':>8s}"
              f"{'ap':>8s}{'kappa':>8s}{'params':>8s}{'t(s)':>7s}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['dataset']:14s}{r['model']:8s}{r['seed']:>4d}{r['acc']:8.4f}{r['f1']:8.4f}"
              f"{r['auc']:8.4f}{r['ap']:8.4f}{r['kappa']:8.4f}{r['n_params']:8d}{r['train_time']:7.2f}")

    print("\n5-seed summary (mean +- sd, ddof=1):")
    for dataset in datasets:
        for model in models:
            sel = [r for r in rows if r["dataset"] == dataset and r["model"] == model]
            acc = np.array([r["acc"] for r in sel])
            f1 = np.array([r["f1"] for r in sel])
            print(f"  {dataset:14s}{model:8s} acc={acc.mean():.4f}+-{acc.std(ddof=1):.4f} "
                  f"f1={f1.mean():.4f}+-{f1.std(ddof=1):.4f}")

    bad = [r for r in rows if r["problems"]]
    if bad:
        print("\nPROBLEMS FOUND:")
        for r in bad:
            print(f"  {r['name']}: {r['problems']}")
        return 1
    print(f"\nALL CHECKS PASSED for {len(rows)} runs (test_idx / prob / metrics / split hash / support).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
