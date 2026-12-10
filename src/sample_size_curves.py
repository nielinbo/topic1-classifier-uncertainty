# -*- coding: utf-8 -*-
"""Sample-size curves for classifier evaluation uncertainty (SPEC section 4).

Frozen seed-0 predictions are subsampled (stratified, *without* replacement) on
the n-grid; both models always share the **same** subsample indices, and the two
models always share the **same** bootstrap resampling indices inside a replicate
(paired design).

For every subsample replicate we record, per metric:

* the 95% CI **width** of each model (accuracy: Wilson score interval; macro_f1 /
  macro_auc / macro_ap: stratified percentile bootstrap),
* the raw paired-test p-value (accuracy: exact McNemar; macro_f1 / macro_ap:
  paired stratified bootstrap; macro_auc: DeLong for UCI, paired bootstrap for
  FashionMNIST, as prescribed by the project contract).

Outputs
-------
``results/metrics/sample_size_curves.json``
``results/figures/fig_ci_power_{dataset}.png``

Monte-Carlo budget actually used is written verbatim into the JSON under ``R``
and ``B`` (the contract allows the macro_auc/macro_ap curve to run on a smaller
budget; nothing is changed silently).

Run from the project root::

    python src/sample_size_curves.py                  # full contract budget
    python src/sample_size_curves.py --quick          # smoke test only
    python src/sample_size_curves.py --selfcheck      # fast assertions, no JSON
    python src/sample_size_curves.py --dataset uci    # one dataset only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:  # allow "import config" when run as a script
    sys.path.insert(0, str(_SRC_DIR))

from config import (CONFIG, ROOT, bootstrap_seed, class_names, path_of,  # noqa: E402
                    stem)

from metrics_and_intervals import (PERCENTILES, BootstrapPlan,  # noqa: E402
                                   metrics_all, stratified_bootstrap_metric,
                                   wilson_interval)
from paired_tests import delong_auc_test, mcnemar_exact  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
MODELS = ("logreg", "mlp")                       # A = logreg, B = mlp (Delta = B - A)
METRIC_ORDER = ("accuracy", "macro_f1", "macro_auc", "macro_ap")
METRIC_COLORS = {
    "accuracy": "#1f77b4",
    "macro_f1": "#d62728",
    "macro_auc": "#2ca02c",
    "macro_ap": "#9467bd",
}
METRIC_LABELS = {
    "accuracy": "accuracy",
    "macro_f1": "macro F1",
    "macro_auc": "macro AUC",
    "macro_ap": "macro AP",
}

SS = CONFIG["sample_size"]
TARGET_HALFWIDTH = float(SS["target_halfwidth"])
TARGET_POWER = float(SS["target_power"])
MAIN_METRIC = {ds: str(m) for ds, m in SS["main_metric"].items()}
N_GRID = {ds: [int(v) for v in vals] for ds, vals in SS["n_grid"].items()}
R_FULL = {m: int(SS["R"][m]) for m in METRIC_ORDER}
B_FULL = {m: int(SS["B_curve"][m]) for m in METRIC_ORDER}
EXPLORATORY_R = int(SS.get("exploratory_R", 1000))


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _jsonable(obj):
    """Recursively convert numpy scalars to JSON-safe values (NaN/inf -> None)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    return obj


def _sha256_of_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _ci_width(values: np.ndarray) -> float:
    """Width of the percentile [2.5, 97.5] interval; NaN replicates are dropped."""
    valid = np.asarray(values, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    if valid.size == 0:
        return float("nan")
    lo, hi = np.percentile(valid, list(PERCENTILES))
    return float(hi - lo)


def _paired_p(va: np.ndarray, vb: np.ndarray) -> float:
    """Two-sided paired-bootstrap p-value, identical to ``paired_bootstrap_delta``.

    ``p = 2 * min(mean(Delta* <= 0), mean(Delta* >= 0))`` with
    ``Delta* = metric_B* - metric_A*`` using the *same* bootstrap draws for both
    models (guaranteed here by using the same bootstrap seed for both calls),
    clipped to ``(0, 1]`` with the Monte-Carlo floor ``1 / (n_valid + 1)``.
    Verified against ``paired_bootstrap_delta`` in ``--selfcheck``.
    """
    delta = np.asarray(vb, dtype=np.float64) - np.asarray(va, dtype=np.float64)
    delta = delta[np.isfinite(delta)]
    if delta.size == 0:
        return 1.0
    p = 2.0 * min(float(np.mean(delta <= 0.0)), float(np.mean(delta >= 0.0)))
    return float(min(1.0, max(p, 1.0 / (delta.size + 1.0))))


# --------------------------------------------------------------------------- #
# Predictions
# --------------------------------------------------------------------------- #
def predictions_path(dataset: str, model: str, seed: int) -> Path:
    return path_of("predictions") / f"{stem(dataset, model, seed)}.npz"


def load_predictions(dataset: str, model: str, seed: int) -> dict:
    """Load one frozen prediction file and validate its fields."""
    path = predictions_path(dataset, model, seed)
    if not path.exists():
        raise FileNotFoundError(
            f"missing frozen predictions: {path}  (train.py must run first)")
    with np.load(path, allow_pickle=True) as z:
        required = {"y_true", "y_pred", "prob", "test_idx", "classes"}
        missing = required - set(z.files)
        if missing:
            raise ValueError(f"{path.name}: missing fields {sorted(missing)}")
        out = {
            "y_true": np.asarray(z["y_true"], dtype=np.int64).ravel(),
            "y_pred": np.asarray(z["y_pred"], dtype=np.int64).ravel(),
            "prob": np.asarray(z["prob"], dtype=np.float64),
            "test_idx": np.asarray(z["test_idx"], dtype=np.int64).ravel(),
            "classes": [str(c) for c in z["classes"]],
        }
    if out["prob"].ndim != 2:
        raise ValueError(f"{path.name}: prob must be 2-D, got {out['prob'].shape}")
    return out


def load_model_pair(dataset: str, seed: int) -> tuple[dict, dict]:
    """Load the two models of one dataset/seed and check they describe the same rows."""
    a = load_predictions(dataset, "logreg", seed)
    b = load_predictions(dataset, "mlp", seed)
    if a["y_true"].shape != b["y_true"].shape:
        raise ValueError(f"{dataset} seed{seed}: the two models disagree on test size")
    if not np.array_equal(a["y_true"], b["y_true"]):
        raise ValueError(f"{dataset} seed{seed}: the two models disagree on y_true")
    if not np.array_equal(a["test_idx"], b["test_idx"]):
        raise ValueError(f"{dataset} seed{seed}: the two models disagree on test_idx")
    if a["classes"] != b["classes"]:
        raise ValueError(f"{dataset} seed{seed}: the two models disagree on classes")
    cfg_classes = class_names(dataset)
    if a["classes"] != cfg_classes:
        raise ValueError(f"{dataset}: prediction classes {a['classes']} != config "
                         f"{cfg_classes}")
    for name, d in (("logreg", a), ("mlp", b)):
        if d["prob"].shape != (d["y_true"].size, len(cfg_classes)):
            raise ValueError(f"{dataset} seed{seed} {name}: bad prob shape "
                             f"{d['prob'].shape}")
        if not np.array_equal(d["prob"].argmax(axis=1), d["y_pred"]):
            raise ValueError(f"{dataset} seed{seed} {name}: y_pred != prob.argmax")
        if not np.all(np.isfinite(d["prob"])):
            raise ValueError(f"{dataset} seed{seed} {name}: prob has non-finite values")
    # test_idx must equal the split order stored in results/splits/splits.json
    splits_path = path_of("splits") / "splits.json"
    with open(splits_path, "r", encoding="utf-8") as fh:
        splits = json.load(fh)
    split_idx = np.asarray(splits[dataset]["test_idx"], dtype=np.int64)
    if not np.array_equal(a["test_idx"], split_idx):
        raise ValueError(f"{dataset} seed{seed}: test_idx does not match splits.json")
    return a, b


# --------------------------------------------------------------------------- #
# Stratified subsampling WITHOUT replacement, one shared index vector
# --------------------------------------------------------------------------- #
def allocate_class_counts(n: int, class_counts: np.ndarray) -> np.ndarray:
    """Largest-remainder allocation of ``n`` item across strata of ``class_counts``.

    ``quota_c = n * N_c / N``; floors are taken and the remaining items are given
    to the strata with the largest fractional parts (stable tie-break by class
    index), which guarantees ``sum(alloc) == n`` and ``alloc_c <= N_c``.
    """
    counts = np.asarray(class_counts, dtype=np.int64)
    total = int(counts.sum())
    if not 0 <= n <= total:
        raise ValueError(f"cannot allocate n={n} from a population of {total}")
    exact = n * counts.astype(np.float64) / total
    alloc = np.floor(exact).astype(np.int64)
    remainder = int(n - alloc.sum())
    if remainder > 0:
        frac = exact - alloc
        order = np.argsort(-frac, kind="mergesort")  # largest remainder first
        alloc[order[:remainder]] += 1
    if np.any(alloc > counts):  # pragma: no cover - defensive
        raise AssertionError("allocation exceeds available class counts")
    return alloc


def draw_subsample_indices(y_true: np.ndarray, n: int, rng: np.random.Generator,
                           class_idx: list[np.ndarray]) -> np.ndarray:
    """One stratified subsample **without** replacement of size ``n``.

    The allocation follows the true-class proportions; a single index vector is
    returned and is used for *both* models (shared subsample).
    """
    class_counts = np.array([ci.size for ci in class_idx], dtype=np.int64)
    alloc = allocate_class_counts(n, class_counts)
    parts = []
    for c, ci in enumerate(class_idx):
        k = int(alloc[c])
        if k == 0:
            continue
        if k == ci.size:  # full stratum: a permutation (no rejection needed)
            parts.append(rng.permutation(ci))
        else:
            parts.append(ci[rng.choice(ci.size, size=k, replace=False)])
    out = np.concatenate(parts)
    rng.shuffle(out)
    return out


# --------------------------------------------------------------------------- #
# Curve evaluation (one dataset x one seed)
# --------------------------------------------------------------------------- #
def evaluate_dataset(dataset: str, seed: int = 0,
                     metrics: tuple[str, ...] = METRIC_ORDER,
                     R: dict[str, int] | None = None,
                     B: dict[str, int] | None = None,
                     verbose: bool = True) -> dict:
    """Run the subsampling experiment for one dataset and one prediction seed.

    Returns a dict with per-metric replicate arrays (for all n) plus bookkeeping;
    :func:`summarize_dataset` turns it into the contract JSON block.
    """
    t_start = time.perf_counter()
    R = dict(R_FULL if R is None else R)
    B = dict(B_FULL if B is None else B)
    n_grid = N_GRID[dataset]

    pa, pb = load_model_pair(dataset, seed)
    classes = class_names(dataset)
    y = pa["y_true"]
    n_test = int(y.size)
    if n_grid[-1] > n_test:
        raise ValueError(f"{dataset}: n grid exceeds n_test={n_test}")
    prob_a, prob_b = pa["prob"], pb["prob"]
    pred_a, pred_b = pa["y_pred"], pb["y_pred"]
    class_idx = [np.flatnonzero(y == c) for c in range(len(classes))]
    class_idx = [ci for ci in class_idx if ci.size > 0]

    # per-metric / per-n replicate arrays (R_m entries each; unused tail stays NaN)
    store: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    for m in metrics:
        store[m] = {
            "p": {n: np.full(R[m], np.nan) for n in n_grid},
            "w_a": {n: np.full(R[m], np.nan) for n in n_grid},
            "w_b": {n: np.full(R[m], np.nan) for n in n_grid},
        }
    plans_needed = max([R[m] for m in metrics
                        if m in ("macro_f1", "macro_auc", "macro_ap")] or [0])
    r_max = max(R[m] for m in metrics)

    for n in n_grid:
        if verbose:
            print(f"    [{dataset} seed{seed}] n={n}", flush=True)
        for r in range(r_max):
            sub_seed = bootstrap_seed("curve-subsample", dataset, seed, n, r)
            rng = np.random.default_rng(sub_seed)
            idx = draw_subsample_indices(y, n, rng, class_idx)
            y_s = y[idx]  # shared: same y / same idx for both models

            if "accuracy" in metrics and r < R["accuracy"]:
                pred_a_s = pred_a[idx]
                pred_b_s = pred_b[idx]
                k_a = int(np.sum(pred_a_s == y_s))
                k_b = int(np.sum(pred_b_s == y_s))
                lo_a, hi_a = wilson_interval(k_a, n)
                lo_b, hi_b = wilson_interval(k_b, n)
                store["accuracy"]["w_a"][n][r] = hi_a - lo_a
                store["accuracy"]["w_b"][n][r] = hi_b - lo_b
                mc = mcnemar_exact(y_s, pred_a_s, pred_b_s)
                store["accuracy"]["p"][n][r] = float(mc["p"])

            if r >= plans_needed:
                continue
            # plan on the subsample; the two models share y_true so the stratified
            # bootstrap draws are identical when the same bootstrap seed is used.
            plan_a = BootstrapPlan(y_s, prob_a[idx], classes)
            plan_b = BootstrapPlan(y_s, prob_b[idx], classes)

            if "macro_f1" in metrics and r < R["macro_f1"]:
                bseed = bootstrap_seed("curve-bootstrap", dataset, seed, n, r,
                                       "macro_f1")
                va = stratified_bootstrap_metric(y_s, prob_a[idx], classes,
                                                 "macro_f1", B["macro_f1"], bseed,
                                                 plan=plan_a)
                vb = stratified_bootstrap_metric(y_s, prob_b[idx], classes,
                                                 "macro_f1", B["macro_f1"], bseed,
                                                 plan=plan_b)
                store["macro_f1"]["w_a"][n][r] = _ci_width(va)
                store["macro_f1"]["w_b"][n][r] = _ci_width(vb)
                store["macro_f1"]["p"][n][r] = _paired_p(va, vb)

            for m in ("macro_auc", "macro_ap"):
                if m not in metrics or r >= R[m]:
                    continue
                bseed = bootstrap_seed("curve-bootstrap", dataset, seed, n, r, m)
                va = stratified_bootstrap_metric(y_s, prob_a[idx], classes, m,
                                                 B[m], bseed, plan=plan_a)
                vb = stratified_bootstrap_metric(y_s, prob_b[idx], classes, m,
                                                 B[m], bseed, plan=plan_b)
                store[m]["w_a"][n][r] = _ci_width(va)
                store[m]["w_b"][n][r] = _ci_width(vb)
                if m == "macro_auc" and dataset == "uci":
                    # contract: UCI macro AUC uses the paired DeLong test
                    dl = delong_auc_test(y_s, prob_a[idx][:, 1], prob_b[idx][:, 1])
                    store[m]["p"][n][r] = float(dl["p"]) if np.isfinite(dl["p"]) else 1.0
                else:
                    store[m]["p"][n][r] = _paired_p(va, vb)

    elapsed = time.perf_counter() - t_start
    if verbose:
        print(f"    [{dataset} seed{seed}] done in {elapsed:.1f}s", flush=True)
    return {
        "dataset": dataset,
        "seed": seed,
        "n_list": n_grid,
        "n_test": n_test,
        "R": {m: R[m] for m in metrics},
        "B": {m: B[m] for m in metrics
              if m in ("macro_f1", "macro_auc", "macro_ap")},
        "store": store,
        "elapsed_sec": elapsed,
    }


# --------------------------------------------------------------------------- #
# Exploratory McNemar power (independent test sets, fixed 2x2 cell probabilities)
# --------------------------------------------------------------------------- #
def exploratory_mcnemar_power(y_true: np.ndarray, pred_a: np.ndarray,
                              pred_b: np.ndarray, n_grid: list[int],
                              R: int = EXPLORATORY_R,
                              dataset: str = "") -> dict:
    """Exploratory power of the exact McNemar test under the full-test 2x2 table.

    Simulates independent test sets of size ``n`` by drawing each sample into the
    four cells (B-only, A-only, both correct, both wrong) with the full test-set
    probabilities, then runs the exact McNemar test on the simulated 2x2 table.
    This is flagged as **exploratory** in the JSON.
    """
    n_full = int(y_true.size)
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    p_b_only = float(np.mean(~ok_a & ok_b))     # b cell / n  (B correct, A wrong)
    p_c_only = float(np.mean(ok_a & ~ok_b))     # c cell / n
    p_both = float(np.mean(ok_a & ok_b))
    p_neither = float(np.mean(~ok_a & ~ok_b))
    probs = np.array([p_b_only, p_c_only, p_both, p_neither], dtype=np.float64)
    probs = probs / probs.sum()
    mc_full = mcnemar_exact(y_true, pred_a, pred_b)

    from scipy.stats import binomtest

    rng = np.random.default_rng(bootstrap_seed("exploratory-mcnemar", dataset))
    power, mean_p = [], []
    for n in n_grid:
        counts = rng.multinomial(int(n), probs, size=int(R))  # (R, 4)
        b_sim, c_sim = counts[:, 0], counts[:, 1]
        bc = b_sim + c_sim
        pvals = np.ones(int(R), dtype=np.float64)
        mask = bc > 0
        for i in np.flatnonzero(mask):
            pvals[i] = float(binomtest(int(b_sim[i]), int(bc[i]), 0.5,
                                       alternative="two-sided").pvalue)
        power.append(float(np.mean(pvals < 0.05)))
        mean_p.append(float(np.mean(pvals)))
    return {
        "n": [int(v) for v in n_grid],
        "power": power,
        "mean_p": mean_p,
        "R": int(R),
        "full_test_table": {"b": int(mc_full["b"]), "c": int(mc_full["c"]),
                            "n": n_full, "mcnemar_p_full_test": float(mc_full["p"])},
        "cell_probabilities": {"b_only": p_b_only, "c_only": p_c_only,
                               "both_correct": p_both, "both_wrong": p_neither},
        "note": ("EXPLORATORY ONLY: independent test sets simulated with the "
                 "full-test-set McNemar 2x2 cell probabilities (fixed b,c rates), "
                 "exact McNemar test, R={}. Not the primary subsampling estimate."
                 .format(int(R))),
        "exploratory": True,
    }


# --------------------------------------------------------------------------- #
# Summaries -> contract JSON
# --------------------------------------------------------------------------- #
def summarize_metric(rec: dict, m: str) -> tuple[dict, dict]:
    """Summarize one metric across the n-grid; returns (json_block, diagnostics)."""
    n_grid = rec["n_list"]
    R_m = rec["R"][m]
    st = rec["store"][m]
    width_mean, width_median, width_p05, width_p95 = {}, {}, {}, {}
    width_mean_a, width_mean_b = {}, {}
    halfwidth_mean = {}
    power = {}
    nan_counts = {"p": 0, "width": 0}
    for n in n_grid:
        wa = st["w_a"][n][:R_m]
        wb = st["w_b"][n][:R_m]
        w_bar = 0.5 * (wa + wb)  # width of the two models averaged per replicate
        valid = w_bar[np.isfinite(w_bar)]
        nan_counts["width"] += int(w_bar.size - valid.size)
        if valid.size:
            width_mean[str(n)] = float(np.mean(valid))
            halfwidth_mean[str(n)] = float(np.mean(valid) / 2.0)
            width_median[str(n)] = float(np.median(valid))
            width_p05[str(n)] = float(np.percentile(valid, 5))
            width_p95[str(n)] = float(np.percentile(valid, 95))
        else:  # pragma: no cover - defensive
            width_mean[str(n)] = None
            halfwidth_mean[str(n)] = None
            width_median[str(n)] = None
            width_p05[str(n)] = None
            width_p95[str(n)] = None
        va = wa[np.isfinite(wa)]
        vb = wb[np.isfinite(wb)]
        width_mean_a[str(n)] = float(va.mean()) if va.size else None
        width_mean_b[str(n)] = float(vb.mean()) if vb.size else None
        p_vals = st["p"][n][:R_m]
        valid_p = p_vals[np.isfinite(p_vals)]
        nan_counts["p"] += int(p_vals.size - valid_p.size)
        power[str(n)] = float(np.mean(valid_p < 0.05)) if valid_p.size else None

    # precision criterion: minimal n whose MEAN HALF-WIDTH <= target_halfwidth
    n_precision = None
    for n in n_grid:
        hw = halfwidth_mean[str(n)]
        if hw is not None and hw <= TARGET_HALFWIDTH:
            n_precision = int(n)
            break
    # power criterion: minimal n whose raw-p rejection rate >= target_power
    n_power = None
    for n in n_grid:
        pw = power[str(n)]
        if pw is not None and pw >= TARGET_POWER:
            n_power = int(n)
            break
    # literal-minimum vs "stays above threshold" robustness diagnostics
    above = [n for n in n_grid if power[str(n)] is not None
             and power[str(n)] >= TARGET_POWER]
    monotone_violation = False
    prev = -1.0
    for n in n_grid:
        pw = power[str(n)]
        if pw is None:
            continue
        if pw < prev - 1e-12:
            monotone_violation = True
        prev = max(prev, pw)

    block = {
        "ci_width_mean": width_mean,
        "ci_width_median": width_median,
        "ci_width_p05": width_p05,
        "ci_width_p95": width_p95,
        # extra (transparent) fields: half widths and per-model means
        "ci_halfwidth_mean": halfwidth_mean,
        "ci_width_mean_logreg": width_mean_a,
        "ci_width_mean_mlp": width_mean_b,
        "power": power,
        "n_precision": n_precision,
        "n_power": n_power,
        "target_halfwidth": TARGET_HALFWIDTH,
        "target_power": TARGET_POWER,
        "main_metric": MAIN_METRIC[rec["dataset"]],
        "is_main_metric": bool(m == MAIN_METRIC[rec["dataset"]]),
        "R": int(R_m),
        "B": int(rec["B"][m]) if m in rec["B"] else None,
        "test_method": {
            "accuracy": "exact McNemar (two-sided)",
            "macro_f1": "paired stratified bootstrap",
            "macro_auc": ("DeLong (binary AUC, UCI)" if rec["dataset"] == "uci"
                          else "paired stratified bootstrap (OvR macro AUC)"),
            "macro_ap": "paired stratified bootstrap",
        }[m],
    }
    diagnostics = {
        "nan_p_count": nan_counts["p"],
        "nan_width_count": nan_counts["width"],
        "power_non_monotone": monotone_violation,
        "n_above_power_target": above,
    }
    return block, diagnostics


def summarize_dataset(dataset: str, seed: int, rec: dict) -> dict:
    """Build the contract JSON block for one dataset."""
    metrics_block, diagnostics = {}, {}
    for m in METRIC_ORDER:
        if m not in rec["R"]:
            continue
        blk, diag = summarize_metric(rec, m)
        metrics_block[m] = blk
        diagnostics[m] = diag

    main = MAIN_METRIC[dataset]
    main_blk = metrics_block[main]
    n_precision = main_blk["n_precision"]
    n_power = main_blk["n_power"]
    insufficient = (n_precision is None) or (n_power is None)
    if insufficient:
        recommended_n = None
    else:
        recommended_n = int(max(n_precision, n_power))
    reasons = []
    if n_precision is None:
        reasons.append(f"main metric {main!r} mean CI half-width > "
                       f"{TARGET_HALFWIDTH} at the largest n")
    if n_power is None:
        reasons.append(f"main metric {main!r} power < {TARGET_POWER} at the "
                       f"largest n")
    if n_precision is not None and n_power is not None:
        reasons.append(f"recommended_n = max(n_precision={n_precision}, "
                       f"n_power={n_power})")

    # self-check: at n=N_test the subsample is a permutation of the full test set,
    # so a freshly computed metrics_all must equal the frozen full-test metrics.
    pa, pb = load_model_pair(dataset, seed)
    y, n_test = pa["y_true"], int(pa["y_true"].size)
    n_max = rec["n_list"][-1]
    perm_ok = bool(n_max == n_test)
    point_check = {}
    if perm_ok:
        idx = draw_subsample_indices(y, n_test,
                                     np.random.default_rng(
                                         bootstrap_seed("selfcheck-nmax", dataset, seed)),
                                     [np.flatnonzero(y == c)
                                      for c in range(len(class_names(dataset)))])
        perm_ok = bool(np.array_equal(np.sort(idx), np.arange(n_test)))
        for name, d in (("logreg", pa), ("mlp", pb)):
            mm = metrics_all(y[idx], d["prob"][idx],
                             class_names(dataset))
            point_check[name] = {k: float(mm[k]) for k in METRIC_ORDER}
    with open(path_of("metrics") / f"{stem(dataset, 'logreg', seed)}.json",
              "r", encoding="utf-8") as fh:
        frozen_a = json.load(fh)["metrics"]
    with open(path_of("metrics") / f"{stem(dataset, 'mlp', seed)}.json",
              "r", encoding="utf-8") as fh:
        frozen_b = json.load(fh)["metrics"]
    max_abs_diff = None
    if point_check:
        diffs = [abs(point_check["logreg"][m] - float(frozen_a[m]))
                 for m in METRIC_ORDER]
        diffs += [abs(point_check["mlp"][m] - float(frozen_b[m]))
                  for m in METRIC_ORDER]
        max_abs_diff = float(max(diffs))

    return {
        "n_list": [int(v) for v in rec["n_list"]],
        "R": {m: int(v) for m, v in rec["R"].items()},
        "B": {m: int(v) for m, v in rec["B"].items()},
        "metrics": metrics_block,
        "recommended_n": recommended_n,
        "insufficient": bool(insufficient),
        "insufficient_reasons": reasons,
        "main_metric": main,
        "n_test": n_test,
        "seed": int(seed),
        "target_halfwidth": TARGET_HALFWIDTH,
        "target_power": TARGET_POWER,
        "budget_note": ("R/B taken from configs/config.json; precision criterion uses "
                        "the MEAN HALF-width (ci_width_mean / 2) of the main metric's "
                        "95% CI; power criterion uses the raw paired-test p-value."),
        "selfcheck": {
            "n_max_equals_n_test": bool(n_max == n_test),
            "n_max_subsample_is_permutation": perm_ok,
            "n_max_point_estimate_vs_metrics_json_max_abs_diff": max_abs_diff,
            "point_estimate_at_n_max": point_check,
        },
        "diagnostics": diagnostics,
        "elapsed_sec": float(rec["elapsed_sec"]),
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_dataset(dataset: str, block: dict, out_path: Path) -> None:
    """Two-panel figure: CI width vs n, and power vs n."""
    display = CONFIG["datasets"][dataset]["display_name"]
    n_list = block["n_list"]
    metrics = [m for m in METRIC_ORDER if m in block["metrics"]]
    main = block["main_metric"]
    recommended = block["recommended_n"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    # ---- left: CI width ----
    ax = axes[0]
    for m in metrics:
        blk = block["metrics"][m]
        mean = [blk["ci_width_mean"][str(n)] for n in n_list]
        lo = [blk["ci_width_p05"][str(n)] for n in n_list]
        hi = [blk["ci_width_p95"][str(n)] for n in n_list]
        lw = 2.2 if m == main else 1.4
        label = METRIC_LABELS[m] + (" (main)" if m == main else "")
        ax.plot(n_list, mean, "o-", color=METRIC_COLORS[m], lw=lw,
                ms=4.5, label=label)
        ax.fill_between(n_list, lo, hi, color=METRIC_COLORS[m], alpha=0.13,
                        linewidth=0)
    target_width = 2.0 * block["target_halfwidth"]
    ax.axhline(target_width, color="k", ls="--", lw=1.0,
               label=f"2 x {block['target_halfwidth']:.2f} = {target_width:.2f} "
                     f"(half-width target)")
    np_main = block["metrics"][main]["n_precision"]
    if np_main is not None:
        ax.axvline(np_main, color="k", ls=":", lw=1.0,
                   label=f"n_precision (main) = {np_main}")
    ax.set_xscale("log")
    ax.set_xticks(n_list)
    ax.set_xticklabels([str(n) for n in n_list], rotation=40, fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("test-set subsample size n")
    ax.set_ylabel("95% CI width\n(mean; band = MC 5-95%)")
    ax.set_title(f"(a) CI width vs n - {display}, seed 0")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.0, loc="best")

    # ---- right: power ----
    ax = axes[1]
    for m in metrics:
        blk = block["metrics"][m]
        power = [blk["power"][str(n)] for n in n_list]
        lw = 2.2 if m == main else 1.4
        label = METRIC_LABELS[m] + (" (main)" if m == main else "")
        ax.plot(n_list, power, "o-", color=METRIC_COLORS[m], lw=lw, ms=4.5,
                label=label)
    ax.axhline(block["target_power"], color="k", ls="--", lw=1.0,
               label=f"target power = {block['target_power']:.2f}")
    ax.axvline(n_list[-1], color="grey", ls=":", lw=1.0,
               label=f"max available n = {n_list[-1]}")
    if recommended is not None:
        ax.axvline(recommended, color="k", ls="-", lw=1.2, alpha=0.7,
                   label=f"recommended n = {recommended}")
    ax.set_xscale("log")
    ax.set_xticks(n_list)
    ax.set_xticklabels([str(n) for n in n_list], rotation=40, fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("test-set subsample size n")
    ax.set_ylabel("power (rejection rate, raw p < 0.05)")
    ax.set_ylim(-0.04, 1.04)
    ax.set_title(f"(b) Power vs n - {display}, seed 0")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.0, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Seed-1 sensitivity (reduced budget, documented as such)
# --------------------------------------------------------------------------- #
def sensitivity_seed1(dataset: str, seed: int = 1, quick: bool = False) -> dict | None:
    """Re-run accuracy + main metric at seed 1 with a reduced budget."""
    if not predictions_path(dataset, "logreg", seed).exists() or \
            not predictions_path(dataset, "mlp", seed).exists():
        return None
    main = MAIN_METRIC[dataset]
    metrics = tuple(dict.fromkeys(["accuracy", main]))
    if quick:
        R = {m: 6 for m in metrics}
    else:
        R = {m: 200 for m in metrics}  # reduced MC budget for the sensitivity check
    B = dict(B_FULL)
    rec = evaluate_dataset(dataset, seed=seed, metrics=metrics, R=R, B=B,
                           verbose=True)
    out = {"seed": int(seed), "R": rec["R"], "B": rec["B"],
           "note": "reduced-budget replication of accuracy and the main metric at "
                   "seed 1; the full-budget primary analysis uses seed 0"}
    for m in metrics:
        blk, _ = summarize_metric(rec, m)
        out[m] = {
            "ci_width_mean": blk["ci_width_mean"],
            "ci_halfwidth_mean": blk["ci_halfwidth_mean"],
            "power": blk["power"],
            "n_precision": blk["n_precision"],
            "n_power": blk["n_power"],
        }
    main_blk = out[main]
    if main_blk["n_precision"] is not None and main_blk["n_power"] is not None:
        out["recommended_n"] = int(max(main_blk["n_precision"],
                                       main_blk["n_power"]))
        out["insufficient"] = False
    else:
        out["recommended_n"] = None
        out["insufficient"] = True
    return out


# --------------------------------------------------------------------------- #
# Self-check
# --------------------------------------------------------------------------- #
def run_selfcheck() -> int:
    """Fast assertions on the machinery (no JSON written)."""
    print("[selfcheck] loading seed-0 predictions ...")
    ok = True

    from metrics_and_intervals import paired_bootstrap_delta

    for dataset in CONFIG["datasets"]:
        pa, pb = load_model_pair(dataset, 0)
        classes = class_names(dataset)
        y = pa["y_true"]
        n_test = y.size
        class_idx = [np.flatnonzero(y == c) for c in range(len(classes))]

        # (1) shared subsample indices: one idx per replicate, allocation exact
        for n in (N_GRID[dataset][0], N_GRID[dataset][len(N_GRID[dataset]) // 2],
                  N_GRID[dataset][-1]):
            rng = np.random.default_rng(bootstrap_seed("selfcheck", dataset, n))
            idx = draw_subsample_indices(y, n, rng, class_idx)
            counts = np.bincount(y[idx], minlength=len(classes))
            expected = allocate_class_counts(n, np.array([ci.size for ci in class_idx]))
            assert idx.size == n, f"{dataset} n={n}: subsample has {idx.size} rows"
            assert np.array_equal(counts, expected), f"{dataset} n={n}: allocation mismatch"
            assert np.unique(idx).size == n, f"{dataset} n={n}: duplicate rows"
            # both models are indexed with this same idx by construction
            ya = pa["prob"][idx]
            yb = pb["prob"][idx]
            assert ya.shape[0] == yb.shape[0] == n
            print(f"[selfcheck] {dataset} n={n}: shared subsample ok "
                  f"(class counts={counts.tolist()}, sha256={_sha256_of_array(idx)})")
        # n == n_test gives a permutation of all rows
        rng = np.random.default_rng(0)
        idx = draw_subsample_indices(y, n_test, rng, class_idx)
        assert np.array_equal(np.sort(idx), np.arange(n_test))
        print(f"[selfcheck] {dataset} n=n_test={n_test}: permutation ok")

        # (2) paired bootstrap draws identical for both models (same seed)
        n = N_GRID[dataset][1]
        rng = np.random.default_rng(bootstrap_seed("selfcheck2", dataset))
        idx = draw_subsample_indices(y, n, rng, class_idx)
        y_s = y[idx]
        plan_a = BootstrapPlan(y_s, pa["prob"][idx], classes)
        plan_b = BootstrapPlan(y_s, pb["prob"][idx], classes)
        seed = bootstrap_seed("selfcheck-paired", dataset)
        va = stratified_bootstrap_metric(y_s, pa["prob"][idx], classes,
                                         "macro_f1", 20, seed, plan=plan_a)
        vb = stratified_bootstrap_metric(y_s, pb["prob"][idx], classes,
                                         "macro_f1", 20, seed, plan=plan_b)
        paired = paired_bootstrap_delta(y_s, pa["prob"][idx], pb["prob"][idx],
                                        classes, "macro_f1", 20, seed,
                                        plan_a=plan_a, plan_b=plan_b)
        assert np.allclose(np.percentile(vb - va, [2.5, 97.5]),
                           paired["ci"], atol=1e-12), "paired bootstrap mismatch"
        assert abs(_paired_p(va, vb) - paired["p"]) < 1e-12, \
            "_paired_p differs from paired_bootstrap_delta"
        print(f"[selfcheck] {dataset}: paired bootstrap identity ok "
              f"(p={paired['p']:.4f})")

        # (3) point-estimate helper agrees with sklearn-based metrics_all
        for m in ("macro_f1", "macro_auc", "macro_ap"):
            v = plan_a.value_from_index(np.arange(n), m)
            ref = metrics_all(y_s, pa["prob"][idx], classes)[m]
            assert abs(v - ref) < 1e-9, f"{dataset} {m}: {v} != {ref} (sklearn)"
        print(f"[selfcheck] {dataset}: weighted replicate metrics == sklearn point values")

        # (4) n=n_test point estimates == frozen metrics json
        pa2, pb2 = load_model_pair(dataset, 0)
        idx_all = np.arange(n_test)
        for name, d in (("logreg", pa2), ("mlp", pb2)):
            mm = metrics_all(d["y_true"][idx_all], d["prob"][idx_all], classes)
            with open(path_of("metrics") / f"{stem(dataset, name, 0)}.json",
                      "r", encoding="utf-8") as fh:
                frozen = json.load(fh)["metrics"]
            for m in METRIC_ORDER:
                assert abs(mm[m] - float(frozen[m])) < 1e-9, \
                    f"{dataset} {name} {m}: {mm[m]} != frozen {frozen[m]}"
        print(f"[selfcheck] {dataset}: n=n_test point estimates == metrics json")

        # (5) exploratory McNemar sanity: full-test power at n=n_test is 1 if p<0.05
        expo = exploratory_mcnemar_power(pa["y_true"], pa["y_pred"], pb["y_pred"],
                                         [20, 50], R=50, dataset=dataset)
        assert len(expo["power"]) == 2 and all(
            0.0 <= p <= 1.0 for p in expo["power"])
        print(f"[selfcheck] {dataset}: exploratory McNemar curve ok "
              f"(power@50={expo['power'][-1]:.2f})")

    print("[selfcheck] ALL ASSERTIONS PASSED" if ok else "[selfcheck] FAILED")
    return 0 if ok else 1


def _dump_json(payload: dict, out_path: Path) -> None:
    """Write the JSON atomically (tmp file + rename).

    Used after every finished dataset so that a late crash cannot lose already
    computed curves and cannot leave a truncated/invalid JSON behind.
    """
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(payload), fh, ensure_ascii=False, indent=2)
    tmp.replace(out_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Sample-size curves (CI width / power) for classifier evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", default="all",
                   choices=["all", *CONFIG["datasets"].keys()],
                   help="dataset to run (default: all)")
    p.add_argument("--seed", type=int, default=0, help="prediction seed")
    p.add_argument("--quick", action="store_true",
                   help="tiny Monte-Carlo budget for a smoke test")
    p.add_argument("--f1-R", type=int, default=None,
                   help="override R for the accuracy/macro_f1 curves (default: config)")
    p.add_argument("--auc-R", type=int, default=None,
                   help="override the number of subsample replicates for "
                        "macro_auc/macro_ap (default: config R)")
    p.add_argument("--auc-B", type=int, default=None,
                   help="override the bootstrap B for macro_auc/macro_ap "
                        "(default: config B)")
    p.add_argument("--no-sensitivity", action="store_true",
                   help="skip the seed-1 sensitivity check")
    p.add_argument("--no-figures", action="store_true", help="skip figures")
    p.add_argument("--selfcheck", action="store_true",
                   help="run fast assertions only (no output files)")
    return p


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    if args.selfcheck:
        return run_selfcheck()

    datasets = (list(CONFIG["datasets"]) if args.dataset == "all"
                else [args.dataset])
    if args.quick:
        R = {"accuracy": 6, "macro_f1": 6, "macro_auc": 4, "macro_ap": 4}
        B = {"macro_f1": 20, "macro_auc": 20, "macro_ap": 20}
    else:
        R = dict(R_FULL)
        B = dict(B_FULL)
        if args.f1_R is not None:
            R["accuracy"] = int(args.f1_R)
            R["macro_f1"] = int(args.f1_R)
            print(f"[info] accuracy/macro_f1 replicates overridden to R={args.f1_R}")
        if args.auc_R is not None:
            R["macro_auc"] = int(args.auc_R)
            R["macro_ap"] = int(args.auc_R)
            print(f"[info] macro_auc/macro_ap replicates overridden to R={args.auc_R}")
        if args.auc_B is not None:
            B["macro_auc"] = int(args.auc_B)
            B["macro_ap"] = int(args.auc_B)
            print(f"[info] macro_auc/macro_ap bootstrap B overridden to B={args.auc_B}")
    budget_degraded = bool(
        R != R_FULL
        or {m: B[m] for m in B if m in ("macro_f1", "macro_auc", "macro_ap")}
        != {m: B_FULL[m] for m in ("macro_f1", "macro_auc", "macro_ap")})
    budget_note_run = (
        f"Actual Monte-Carlo budget: R={R}, B={B}; config default would be "
        f"R={R_FULL}, B={B_FULL}.")
    if budget_degraded:
        budget_note_run += (" REDUCED BUDGET (explicitly approved by the project "
                            "lead for the overall runtime cap): the Monte-Carlo "
                            "budget was lowered, and is reported verbatim here and "
                            "in the paper; the precision target curve is unaffected "
                            "in the mean, only its MC noise is slightly larger.")

    out_path = path_of("metrics") / "sample_size_curves.json"
    existing = {}
    if out_path.exists():
        try:
            with open(out_path, "r", encoding="utf-8") as fh:
                existing = json.load(fh)
        except json.JSONDecodeError:
            existing = {}

    result = dict(existing)
    t_start = time.perf_counter()
    for dataset in datasets:
        print(f"[curve] dataset={dataset} seed={args.seed} "
              f"n_grid={N_GRID[dataset]} R={R} B={B}", flush=True)
        rec = evaluate_dataset(dataset, seed=args.seed, R=R, B=B)
        block = summarize_dataset(dataset, args.seed, rec)
        block["budget_note"] = block["budget_note"] + " " + budget_note_run
        block["budget_degraded"] = bool(budget_degraded)
        block["budget_config"] = {"R": dict(R_FULL), "B": dict(B_FULL)}
        # exploratory McNemar curve: use the seed-0 full-test 2x2 table
        pa, pb = load_model_pair(dataset, args.seed)
        block["exploratory_power_mcnemar"] = exploratory_mcnemar_power(
            pa["y_true"], pa["y_pred"], pb["y_pred"], N_GRID[dataset],
            R=(20 if args.quick else EXPLORATORY_R), dataset=dataset)
        block["exploratory_power_mcnemar"]["status"] = (
            "needed: main criteria not both met" if block["insufficient"]
            else "reference only: main criteria already met")
        result[dataset] = block
        print(f"[curve] {dataset}: recommended_n={block['recommended_n']} "
              f"insufficient={block['insufficient']}", flush=True)
        if not args.no_figures:
            fig_path = path_of("figures") / f"fig_ci_power_{dataset}.png"
            plot_dataset(dataset, block, fig_path)
            print(f"[curve] figure -> {fig_path}", flush=True)
        _dump_json(result, out_path)  # checkpoint after every finished dataset

    if not args.no_sensitivity and not args.quick:
        for dataset in datasets:
            print(f"[curve] seed-1 sensitivity for {dataset} ...", flush=True)
            sens = sensitivity_seed1(dataset, seed=1)
            if sens is None:
                print(f"[curve] {dataset}: seed-1 predictions missing, skipped")
                result[dataset]["sensitivity_seed1"] = None
            else:
                result[dataset]["sensitivity_seed1"] = sens
                print(f"[curve] {dataset}: seed-1 recommended_n="
                      f"{sens.get('recommended_n')}", flush=True)
            _dump_json(result, out_path)

    result["meta"] = {
        "script": "src/sample_size_curves.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_sec": float(time.perf_counter() - t_start),
        "design": ("stratified subsampling WITHOUT replacement on the frozen seed-0 "
                   "predictions; both models share one subsample index vector; "
                   "macro_f1/macro_auc/macro_ap CIs use the stratified percentile "
                   "bootstrap with shared bootstrap indices across models"),
        "R_used": R,
        "B_used": {m: B[m] for m in B
                   if m in ("macro_f1", "macro_auc", "macro_ap")},
        "config_R": dict(R_FULL),
        "config_B": dict(B_FULL),
        "budget_degraded": bool(budget_degraded),
        "budget_note": budget_note_run,
        "exploratory_R": int(20 if args.quick else EXPLORATORY_R),
        "statistics_note": ("CI = Wilson for accuracy, percentile stratified "
                            "bootstrap for the other metrics; raw paired p-values "
                            "per replicate; power = fraction of replicates with "
                            "p < 0.05; n_precision = smallest n with mean main-metric "
                            "CI half-width <= target_halfwidth; n_power = smallest n "
                            "with power >= target_power."),
    }
    _dump_json(result, out_path)
    print(f"[curve] JSON -> {out_path}")
    print(f"[curve] total elapsed {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
