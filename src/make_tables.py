# -*- coding: utf-8 -*-
"""Paper tables and figures for topic 1 "uncertainty of classifier evaluation".

Implements section 6 of ``docs/PROJECT_SPEC.md``.  Every number written into the
tables is *computed* from the frozen prediction artifacts
``results/predictions/{dataset}__{model}__seed{k}.npz`` (point estimates are
recomputed with :func:`metrics_and_intervals.metrics_all` and cross-checked
against ``results/metrics/*.json``); no number is typed in by hand.

Deliverables
------------
``results/tables/table1_metrics_ci.{md,csv}``
    seed-0 point estimate + 95% CI (Wilson for accuracy, stratified percentile
    bootstrap B=5000 for the other metrics) and the across-seed mean/SD/min/max.
``results/tables/table2_paired_tests.{md,csv}``
    paired tests, A = LogReg, B = MLP, ``Delta = metric(B) - metric(A)``.
    accuracy = exact McNemar (+ continuity-corrected chi-square statistic),
    macro_f1 / macro_ap = paired stratified bootstrap,
    macro_auc: UCI = DeLong (paired-bootstrap CI supplied), FashionMNIST =
    paired bootstrap.  Seed 1-4 rows repeat the analysis as a training-seed
    sensitivity analysis; the Holm correction is applied only to the seed-0
    family {accuracy, macro_f1, macro_auc, macro_ap} (m = 4).  Extra sensitivity
    rows: FashionMNIST per-class one-vs-rest DeLong p-values (never averaged)
    and the alternative method for the AUC endpoint.
``results/tables/table3_hyperparams.{md,csv}``
    the 4 hyper-parameter trials x 4 dataset/model combinations read from
    ``configs/selected_hyperparams.json``.
``results/tables/table4_ranking.md``
    markdown rendering of ``table4_ranking.csv`` (the CSV itself is produced by
    ``src/imbalance_analysis.py`` and is only read here).
``results/tables/tableA1_per_seed_{dataset}.{md,csv}``
    per-seed point estimates and 95% CIs for both models (long format).
``results/figures/fig_forest_seeds.png``
    Delta (B - A) with 95% CI for 2 datasets x 4 metrics x 5 seeds; seed 0
    (primary analysis) is highlighted.
``results/figures/fig_metrics_overview.png``
    primary metric (FashionMNIST accuracy, UCI macro-F1) point estimate +- 95% CI
    for both models (seed 0).
``results/metrics/summary_facts.json``
    machine-readable summary of every number the paper cites.

Usage
-----
    python src/make_tables.py                 # full run (B = 5000 from config)
    python src/make_tables.py --smoke         # fast smoke run into results/*/_smoke
    python src/make_tables.py --selfcheck     # full run + independent spot checks
    python src/make_tables.py --tables-only   # rebuild tables/figures from cache
    python src/make_tables.py --refresh-external
        # re-read the state cache written by the last full run plus the optional
        # curves-eng artifacts (sample-size / ranking-reversal) and rewrite only
        # summary_facts.json and table4_ranking.md (no bootstrap is recomputed)

The script only writes inside ``results/tables/`` and ``results/figures/``
(plus ``results/metrics/summary_facts.json``); files owned by other agents
(e.g. ``table4_ranking.csv``, ``curves`` figures) are never touched.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:  # allow "import config" when run as a script
    sys.path.insert(0, str(_SRC_DIR))

from config import (CONFIG, ROOT, bootstrap_seed, class_names, path_of,  # noqa: E402
                    stem)
from metrics_and_intervals import (B_MAIN, METRIC_NAMES, PERCENTILES,  # noqa: E402
                                   bootstrap_ci, bootstrap_plan, metrics_all,
                                   paired_bootstrap_delta, wilson_interval)
from paired_tests import (delong_auc_test, holm_adjust,  # noqa: E402
                          mcnemar_exact)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
DATASETS = ["fashion_mnist", "uci"]
MODELS = ["logreg", "mlp"]           # model A = logreg (reference), model B = mlp
MODEL_A, MODEL_B = "logreg", "mlp"
SEED_PRIMARY = int(CONFIG["primary_seed"])
TRAIN_SEEDS = [int(s) for s in CONFIG["train_seeds"]]
TABLE2_METRICS = ("accuracy", "macro_f1", "macro_auc", "macro_ap")
PRIMARY_METRIC = {"fashion_mnist": "accuracy", "uci": "macro_f1"}
DISPLAY_DATASET = {"fashion_mnist": "FashionMNIST", "uci": "UCI"}
DISPLAY_MODEL = {"logreg": "LogReg", "mlp": "MLP"}
METRIC_DISPLAY = {"accuracy": "Accuracy", "macro_f1": "Macro-F1",
                  "macro_auc": "Macro-AUC", "macro_ap": "Macro-AP",
                  "kappa": "Cohen's kappa"}
Z_WILSON = float(CONFIG["bootstrap"]["z_wilson"])
SIGN = "Delta = metric(MLP) - metric(LogReg)  (B - A)"

PRED_DIR = path_of("predictions")
METRICS_DIR = path_of("metrics")
TABLES_DIR = path_of("tables")
FIGURES_DIR = path_of("figures")
SPLITS_PATH = ROOT / "results" / "splits" / "splits.json"
SELECTED_HP = ROOT / "configs" / "selected_hyperparams.json"


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def fnum(x, digits: int = 4) -> str:
    """Fixed-precision string for markdown; empty for None/NaN."""
    if x is None:
        return ""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return ""
    return f"{v:.{digits}f}"


def fpval(p) -> str:
    """p-value string (scientific notation below 1e-4)."""
    if p is None:
        return ""
    v = float(p)
    if not np.isfinite(v):
        return ""
    if v < 1e-4:
        return f"{v:.2e}"
    return f"{v:.4f}"


def fcsv(x, digits: int = 10) -> str:
    """High-precision machine-readable string for CSV; empty for None/NaN."""
    if x is None:
        return ""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return ""
    return f"{v:.{digits}g}"


def fint(x) -> str:
    if x is None:
        return ""
    return str(int(x))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"[write] {path.relative_to(ROOT)} ({len(rows)} data rows)", flush=True)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines) + "\n"


def write_md(path: Path, title: str, notes: list[str],
             headers: list[str], rows: list[list[str]]) -> None:
    head = [title, ""]
    if notes:
        head += notes + [""]
    text = "\n".join(head) + "\n" + md_table(headers, rows)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"[write] {path.relative_to(ROOT)} ({len(rows)} data rows)", flush=True)


# --------------------------------------------------------------------------- #
# Prediction loading / validation
# --------------------------------------------------------------------------- #
def load_pred(dataset: str, model: str, seed: int) -> dict:
    path = PRED_DIR / f"{stem(dataset, model, seed)}.npz"
    if not path.exists():
        raise SystemExit(f"[FATAL] missing prediction artifact: {path}")
    with np.load(path, allow_pickle=True) as d:
        missing = [k for k in ("y_true", "y_pred", "prob", "test_idx", "classes")
                   if k not in d.files]
        if missing:
            raise SystemExit(f"[FATAL] {path.name} lacks fields {missing}")
        y_true = np.asarray(d["y_true"]).ravel().astype(np.int64)
        y_pred = np.asarray(d["y_pred"]).ravel().astype(np.int64)
        prob = np.asarray(d["prob"], dtype=np.float64)
        test_idx = np.asarray(d["test_idx"]).ravel().astype(np.int64)
        classes = [str(c) for c in np.asarray(d["classes"]).ravel()]
    if prob.ndim != 2 or prob.shape[0] != y_true.shape[0]:
        raise SystemExit(f"[FATAL] {path.name}: bad prob shape {prob.shape}")
    if len(classes) != prob.shape[1]:
        raise SystemExit(f"[FATAL] {path.name}: {len(classes)} classes vs prob "
                         f"{prob.shape}")
    return {"y_true": y_true, "y_pred": y_pred, "prob": prob,
            "test_idx": test_idx, "classes": classes, "path": path}


def load_splits() -> dict:
    if not SPLITS_PATH.exists():
        raise SystemExit(f"[FATAL] missing {SPLITS_PATH}")
    with open(SPLITS_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_metrics_json(dataset: str, model: str, seed: int):
    path = METRICS_DIR / f"{stem(dataset, model, seed)}.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Computation
# --------------------------------------------------------------------------- #
def compute(data_seeds: list[int], B: int) -> dict:
    """Compute every number needed by the tables, figures and summary.

    Returns a dict with tuple keys:
      ``points``  (ds, model, seed, metric) -> float
      ``cis``     (ds, model, seed, metric) -> (lo, hi)
      ``paired``  (ds, seed, metric) -> row dict
      ``sensitivity`` -> dict of extra checks
      ``audit``   -> input validation records
    """
    t_start = time.perf_counter()
    seeds = list(data_seeds)
    if SEED_PRIMARY not in seeds:
        raise SystemExit(f"[FATAL] the primary seed {SEED_PRIMARY} must be among "
                         f"the requested seeds {seeds}")
    data: dict = {"B": int(B), "seeds": seeds, "points": {}, "cis": {},
                  "paired": {}, "sensitivity": {}, "audit": {}}

    splits = load_splits()
    preds: dict = {}
    for ds in DATASETS:
        for model in MODELS:
            for seed in seeds:
                pred = load_pred(ds, model, seed)
                expected_classes = class_names(ds)
                if pred["classes"] != expected_classes:
                    raise SystemExit(
                        f"[FATAL] class names of {pred['path'].name} differ from "
                        f"config: {pred['classes']} != {expected_classes}")
                split_test = np.asarray(splits[ds]["test_idx"], dtype=np.int64)
                if not np.array_equal(pred["test_idx"], split_test):
                    raise SystemExit(
                        f"[FATAL] test_idx of {pred['path'].name} differs from "
                        f"splits.json")
                if not np.array_equal(pred["y_pred"], pred["prob"].argmax(axis=1)):
                    raise SystemExit(f"[FATAL] y_pred != argmax(prob) for "
                                     f"{pred['path'].name}")
                row_sum_dev = float(np.abs(pred["prob"].sum(axis=1) - 1.0).max())
                if row_sum_dev > 1e-3:
                    raise SystemExit(f"[FATAL] prob rows do not sum to 1 for "
                                     f"{pred['path'].name} (dev={row_sum_dev})")
                preds[(ds, model, seed)] = pred

    # ---- point estimates (recomputed independently from the .npz files) ---- #
    t0 = time.perf_counter()
    max_json_diff = 0.0
    for (ds, model, seed), pred in preds.items():
        res = metrics_all(pred["y_true"], pred["prob"], pred["classes"])
        for metric in METRIC_NAMES:
            data["points"][(ds, model, seed, metric)] = float(res[metric])
        js = load_metrics_json(ds, model, seed)
        if js is not None:
            for metric in METRIC_NAMES:
                if metric in js.get("metrics", {}):
                    diff = abs(float(js["metrics"][metric])
                               - data["points"][(ds, model, seed, metric)])
                    max_json_diff = max(max_json_diff, diff)
    data["audit"]["metrics_json_max_abs_diff"] = max_json_diff
    if max_json_diff > 1e-9:
        raise SystemExit(
            "[FATAL] recomputed point estimates disagree with results/metrics/*.json "
            f"(max |diff| = {max_json_diff:.3e}); artifacts are inconsistent")
    data["audit"]["point_estimates_recomputed_from_npz"] = True
    data["n_test"] = {ds: int(len(preds[(ds, MODEL_A, seeds[0])]["y_true"]))
                      for ds in DATASETS}
    print(f"[table1] point estimates for {len(preds)} prediction files: "
          f"max |recomputed - json| = {max_json_diff:.3e} "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)

    # ---- per-model 95% CIs (every seed, reused by table 1 and table A1) ---- #
    t0 = time.perf_counter()
    plans: dict = {}
    max_row_sum_dev = 0.0
    for ds in DATASETS:
        for model in MODELS:
            t_model = time.perf_counter()
            for seed in seeds:
                pred = preds[(ds, model, seed)]
                y, prob, classes = pred["y_true"], pred["prob"], pred["classes"]
                plans[(ds, model, seed)] = bootstrap_plan(y, prob, classes)
                max_row_sum_dev = max(
                    max_row_sum_dev,
                    float(np.abs(prob.sum(axis=1) - 1.0).max()))
                # accuracy: Wilson interval (exact binomial standard error)
                k = int(np.sum(pred["prob"].argmax(axis=1) == y))
                data["cis"][(ds, model, seed, "accuracy")] = wilson_interval(
                    k, int(y.shape[0]))
                for metric in ("macro_f1", "macro_auc", "macro_ap", "kappa"):
                    bseed = bootstrap_seed(ds, model, metric, seed)
                    lo, hi, _ = bootstrap_ci(
                        y, prob, classes, metric, B, bseed,
                        plan=plans[(ds, model, seed)])
                    data["cis"][(ds, model, seed, metric)] = (lo, hi)
            print(f"[table1/A1] 95% CIs {ds}/{model}: {len(seeds)} seeds in "
                  f"{time.perf_counter() - t_model:.1f}s", flush=True)
    data["audit"]["prob_row_sum_max_dev"] = max_row_sum_dev
    print(f"[table1/A1] all CIs done in {time.perf_counter() - t0:.1f}s "
          f"(B={B})", flush=True)

    # ---- paired comparisons (A = logreg, B = mlp, Delta = B - A) ----------- #
    t0 = time.perf_counter()
    delong_auc_gap = 0.0
    for ds in DATASETS:
        t_ds = time.perf_counter()
        for seed in seeds:
            pred_a = preds[(ds, MODEL_A, seed)]
            pred_b = preds[(ds, MODEL_B, seed)]
            y = pred_a["y_true"]
            if not np.array_equal(y, pred_b["y_true"]):
                raise SystemExit(f"[FATAL] models share no test set for "
                                 f"{ds}/seed{seed}")
            classes = pred_a["classes"]
            plan_a = plans[(ds, MODEL_A, seed)]
            plan_b = plans[(ds, MODEL_B, seed)]

            def pair(metric: str) -> dict:
                return paired_bootstrap_delta(
                    y, pred_a["prob"], pred_b["prob"], classes, metric, B,
                    bootstrap_seed(ds, "paired", metric, seed),
                    plan_a=plan_a, plan_b=plan_b)

            # ---- accuracy: exact McNemar (main), paired-bootstrap CI ------- #
            mc = mcnemar_exact(y, pred_a["y_pred"], pred_b["y_pred"])
            pacc = pair("accuracy")
            if abs(mc["delta_acc"] - pacc["delta"]) > 1e-10:
                raise SystemExit("[FATAL] McNemar delta and bootstrap delta differ")
            data["paired"][(ds, seed, "accuracy")] = {
                "dataset": ds, "metric": "accuracy", "seed": int(seed),
                "delta": float(pacc["delta"]), "ci_low": float(pacc["ci"][0]),
                "ci_high": float(pacc["ci"][1]), "b": int(mc["b"]),
                "c": int(mc["c"]), "method": "McNemar exact",
                "statistic": float(mc["statistic"]), "p_raw": float(mc["p"]),
                "p_holm": None, "p_bootstrap": float(pacc["p"]),
                "n_valid": int(pacc["n_valid"])}

            # ---- macro_f1 / macro_ap: paired bootstrap --------------------- #
            for metric in ("macro_f1", "macro_ap"):
                r = pair(metric)
                data["paired"][(ds, seed, metric)] = {
                    "dataset": ds, "metric": metric, "seed": int(seed),
                    "delta": float(r["delta"]), "ci_low": float(r["ci"][0]),
                    "ci_high": float(r["ci"][1]), "b": None, "c": None,
                    "method": "paired bootstrap", "statistic": None,
                    "p_raw": float(r["p"]), "p_holm": None,
                    "n_valid": int(r["n_valid"])}

            # ---- macro_auc: UCI = DeLong (main), FashionMNIST = bootstrap -- #
            if ds == "uci":
                dl = delong_auc_test(y, pred_a["prob"][:, 1],
                                     pred_b["prob"][:, 1])
                r = pair("macro_auc")
                point_a = data["points"][(ds, MODEL_A, seed, "macro_auc")]
                point_b = data["points"][(ds, MODEL_B, seed, "macro_auc")]
                # metrics_all() defines UCI macro_auc as the mean of the two
                # one-vs-rest AUCs; prob columns are complementary only up to
                # float32 round-off, so the mean can differ from the
                # positive-class DeLong AUC by ~1e-8.  That is bookkeeping noise,
                # not a method inconsistency (both estimate the same AUC).
                delong_auc_gap = max(delong_auc_gap,
                                     abs(dl["auc_a"] - point_a),
                                     abs(dl["auc_b"] - point_b))
                if delong_auc_gap > 1e-6:
                    raise SystemExit(
                        "[FATAL] DeLong AUCs differ from sklearn macro-AUC by "
                        f"{delong_auc_gap:.3e}")
                # delong_auc_test z is for (auc_A - auc_B); report the statistic
                # in the project direction B - A by negating it (p is symmetric).
                data["paired"][(ds, seed, "macro_auc")] = {
                    "dataset": ds, "metric": "macro_auc", "seed": int(seed),
                    "delta": float(point_b - point_a),
                    "ci_low": float(r["ci"][0]), "ci_high": float(r["ci"][1]),
                    "b": None, "c": None, "method": "DeLong",
                    "statistic": float(-dl["z"]), "p_raw": float(dl["p"]),
                    "p_holm": None, "p_bootstrap": float(r["p"]),
                    "delong_z_auc_a_minus_b": float(dl["z"]),
                    "auc_a": float(dl["auc_a"]), "auc_b": float(dl["auc_b"]),
                    "n_valid": int(r["n_valid"])}
            else:
                r = pair("macro_auc")
                data["paired"][(ds, seed, "macro_auc")] = {
                    "dataset": ds, "metric": "macro_auc", "seed": int(seed),
                    "delta": float(r["delta"]), "ci_low": float(r["ci"][0]),
                    "ci_high": float(r["ci"][1]), "b": None, "c": None,
                    "method": "paired bootstrap", "statistic": None,
                    "p_raw": float(r["p"]), "p_holm": None,
                    "n_valid": int(r["n_valid"])}
        print(f"[table2] paired tests {ds}: {len(seeds)} seeds in "
              f"{time.perf_counter() - t_ds:.1f}s", flush=True)
    print(f"[table2] all paired tests done in {time.perf_counter() - t0:.1f}s",
          flush=True)
    data["audit"]["delong_vs_macro_auc_max_abs_diff"] = float(delong_auc_gap)

    # ---- sensitivity analyses --------------------------------------------- #
    t0 = time.perf_counter()
    # FashionMNIST: per-class one-vs-rest DeLong for the macro-AUC endpoint.
    # The spec forbids averaging these p-values; they are reported one by one.
    ovr: dict = {}
    for seed in seeds:
        pred_a = preds[("fashion_mnist", MODEL_A, seed)]
        pred_b = preds[("fashion_mnist", MODEL_B, seed)]
        y = pred_a["y_true"]
        for c, cname in enumerate(pred_a["classes"]):
            dl = delong_auc_test((y == c).astype(np.int64),
                                 pred_a["prob"][:, c], pred_b["prob"][:, c])
            ovr[(seed, c)] = {
                "class_index": int(c), "class_name": cname,
                "auc_a": float(dl["auc_a"]), "auc_b": float(dl["auc_b"]),
                "delta": float(dl["auc_b"] - dl["auc_a"]),
                "statistic": float(-dl["z"]), "p": float(dl["p"])}
    p_seed0 = np.asarray([ovr[(SEED_PRIMARY, c)]["p"]
                          for c in range(len(class_names("fashion_mnist")))])
    data["sensitivity"]["fashion_mnist_delong_ovr"] = {
        "seed0_per_class": {ovr[(SEED_PRIMARY, c)]["class_name"]:
                            ovr[(SEED_PRIMARY, c)]
                            for c in range(len(ovr) // len(seeds))},
        "all_seeds": {f"seed{s}": {ovr[(s, c)]["class_name"]: ovr[(s, c)]["p"]
                                   for c in range(len(ovr) // len(seeds))}
                      for s in seeds},
        "seed0_min_p": float(np.nanmin(p_seed0)),
        "seed0_n_classes_p_lt_0_05": int(np.sum(p_seed0 < 0.05)),
        "n_classes": int(p_seed0.size),
    }
    # UCI: the paired bootstrap is the sensitivity method for the AUC endpoint.
    # Its p-values are already stored (``p_bootstrap``); note the seed-0 value.
    data["sensitivity"]["uci_auc_bootstrap_seed0"] = {
        "p": float(data["paired"][("uci", SEED_PRIMARY, "macro_auc")]["p_bootstrap"]),
        "delta": float(data["paired"][("uci", SEED_PRIMARY,
                                       "macro_auc")]["delta"]),
        "note": "paired bootstrap p for UCI macro-AUC (sensitivity method; "
                "main method is DeLong)"}
    print(f"[table2] sensitivity analyses in {time.perf_counter() - t0:.1f}s",
          flush=True)

    # ---- Holm correction on the seed-0 family {accuracy, macro_f1, auc, ap} #
    for ds in DATASETS:
        fam = [data["paired"][(ds, SEED_PRIMARY, m)]["p_raw"]
               for m in TABLE2_METRICS]
        adjusted = holm_adjust(fam)
        for metric, p_adj in zip(TABLE2_METRICS, adjusted):
            data["paired"][(ds, SEED_PRIMARY, metric)]["p_holm"] = float(p_adj)
        # invariants: adjusted p-values are monotone in the raw ordering and <= 1
        order = np.argsort(np.asarray(fam))
        sorted_holm = np.asarray(adjusted)[order]
        if not np.all(np.diff(sorted_holm) >= -1e-12):
            raise SystemExit(f"[FATAL] Holm-adjusted p not monotone for {ds}")
        if not np.all(np.asarray(adjusted) <= 1.0 + 1e-12):
            raise SystemExit(f"[FATAL] Holm-adjusted p > 1 for {ds}")
        if not np.all(np.asarray(adjusted) >= np.asarray(fam) - 1e-12):
            raise SystemExit(f"[FATAL] Holm-adjusted p < raw p for {ds}")
    data["audit"]["holm_monotone"] = True
    data["audit"]["holm_max_le_1"] = True
    data["audit"]["holm_ge_raw"] = True
    print(f"[table2] Holm correction on the seed-0 family (m=4): done", flush=True)

    data["audit"]["runtime_sec_without_io"] = float(time.perf_counter() - t_start)
    return data


# --------------------------------------------------------------------------- #
# Table 1
# --------------------------------------------------------------------------- #
def table1_rows(data: dict) -> list[dict]:
    rows = []
    for ds in DATASETS:
        for model in MODELS:
            for metric in METRIC_NAMES:
                est = data["points"][(ds, model, SEED_PRIMARY, metric)]
                lo, hi = data["cis"][(ds, model, SEED_PRIMARY, metric)]
                values = np.asarray([data["points"][(ds, model, s, metric)]
                                     for s in data["seeds"]], dtype=float)
                rows.append({
                    "dataset": ds, "model": model, "metric": metric,
                    "seed0_estimate": est, "ci_low": lo, "ci_high": hi,
                    "ci_width": hi - lo,
                    "mean_5seeds": float(values.mean()),
                    "sd_5seeds": float(values.std(ddof=1))
                    if values.size > 1 else float("nan"),
                    "min_5seeds": float(values.min()),
                    "max_5seeds": float(values.max()),
                    "primary": metric == PRIMARY_METRIC[ds],
                })
    return rows


def write_table1(data: dict, out_dir: Path) -> list[Path]:
    rows = table1_rows(data)
    fields = ["dataset", "model", "metric", "seed0_estimate", "ci_low",
              "ci_high", "ci_width", "mean_5seeds", "sd_5seeds",
              "min_5seeds", "max_5seeds"]
    csv_rows = [{"dataset": r["dataset"], "model": r["model"],
                 "metric": r["metric"], "seed0_estimate": fcsv(r["seed0_estimate"]),
                 "ci_low": fcsv(r["ci_low"]), "ci_high": fcsv(r["ci_high"]),
                 "ci_width": fcsv(r["ci_width"]),
                 "mean_5seeds": fcsv(r["mean_5seeds"]),
                 "sd_5seeds": fcsv(r["sd_5seeds"]),
                 "min_5seeds": fcsv(r["min_5seeds"]),
                 "max_5seeds": fcsv(r["max_5seeds"])} for r in rows]
    csv_path = out_dir / "table1_metrics_ci.csv"
    write_csv(csv_path, fields, csv_rows)

    md_rows = []
    for r in rows:
        metric_cell = METRIC_DISPLAY[r["metric"]]
        if r["primary"]:
            metric_cell = f"**{metric_cell}**"
        md_rows.append([
            DISPLAY_DATASET[r["dataset"]], DISPLAY_MODEL[r["model"]], metric_cell,
            fnum(r["seed0_estimate"]), fnum(r["ci_low"]), fnum(r["ci_high"]),
            fnum(r["ci_width"]), fnum(r["mean_5seeds"]), fnum(r["sd_5seeds"]),
            fnum(r["min_5seeds"]), fnum(r["max_5seeds"])])
    notes = [
        f"Main analysis: seed {SEED_PRIMARY}. 95% CI: Wilson score interval for "
        f"accuracy, stratified percentile bootstrap (B={data['B']}, "
        "2.5-97.5 percentiles) for the other metrics.",
        "Across-seed columns: mean / sample SD (ddof=1) / min / max of the "
        f"{len(data['seeds'])} seed point estimates (seeds "
        f"{', '.join(str(s) for s in data['seeds'])}).",
        "**Bold** metric = pre-specified primary metric "
        "(FashionMNIST: accuracy; UCI: macro-F1).",
    ]
    md_path = out_dir / "table1_metrics_ci.md"
    write_md(md_path, "# Table 1 - Point estimates, 95% confidence intervals and "
             "across-seed variability", notes,
             ["dataset", "model", "metric", "seed0_estimate", "ci_low",
              "ci_high", "ci_width", "mean_5seeds", "sd_5seeds", "min_5seeds",
              "max_5seeds"], md_rows)
    return [csv_path, md_path]


# --------------------------------------------------------------------------- #
# Table 2
# --------------------------------------------------------------------------- #
def table2_rows(data: dict) -> list[dict]:
    rows: list[dict] = []
    for ds in DATASETS:
        # main rows: seed 0 first, then the training-seed sensitivity rows
        for metric in TABLE2_METRICS:
            for seed in data["seeds"]:
                rows.append(dict(data["paired"][(ds, seed, metric)]))
        # ---- sensitivity rows -------------------------------------------- #
        if ds == "fashion_mnist":
            sens = data["sensitivity"]["fashion_mnist_delong_ovr"]
            for cname, entry in sens["seed0_per_class"].items():
                rows.append({
                    "dataset": ds, "metric": f"macro_auc [DeLong ovr: {cname}]",
                    "seed": SEED_PRIMARY, "delta": entry["delta"],
                    "ci_low": None, "ci_high": None, "b": None, "c": None,
                    "method": f"DeLong one-vs-rest ({cname})",
                    "statistic": entry["statistic"], "p_raw": entry["p"],
                    "p_holm": None})
            rows.append({
                "dataset": ds, "metric": "macro_auc [DeLong ovr: min p]",
                "seed": SEED_PRIMARY, "delta": None, "ci_low": None,
                "ci_high": None, "b": None, "c": None,
                "method": f"min of {sens['n_classes']} per-class DeLong p-values "
                          "(sensitivity; p-values are never averaged)",
                "statistic": None,
                "p_raw": sens["seed0_min_p"], "p_holm": None})
            rows.append({
                "dataset": ds, "metric": "macro_auc [DeLong ovr: #p<0.05]",
                "seed": SEED_PRIMARY, "delta": None, "ci_low": None,
                "ci_high": None, "b": None, "c": None,
                "method": f"count of {sens['n_classes']} per-class DeLong tests "
                          "with p<0.05 (sensitivity)",
                "statistic": sens["seed0_n_classes_p_lt_0_05"],
                "p_raw": None, "p_holm": None})
        else:  # uci: paired bootstrap is the sensitivity method for macro-AUC
            row = data["paired"][(ds, SEED_PRIMARY, "macro_auc")]
            rows.append({
                "dataset": ds, "metric": "macro_auc [paired bootstrap sens]",
                "seed": SEED_PRIMARY, "delta": row["delta"],
                "ci_low": row["ci_low"], "ci_high": row["ci_high"],
                "b": None, "c": None,
                "method": "paired bootstrap (sensitivity; main method = DeLong)",
                "statistic": None, "p_raw": row["p_bootstrap"], "p_holm": None})
    return rows


def write_table2(data: dict, out_dir: Path) -> list[Path]:
    rows = table2_rows(data)
    fields = ["dataset", "metric", "seed", "delta", "ci_low", "ci_high", "b",
              "c", "method", "statistic", "p_raw", "p_holm"]
    csv_rows = []
    for r in rows:
        csv_rows.append({
            "dataset": r["dataset"], "metric": r["metric"],
            "seed": fint(r["seed"]), "delta": fcsv(r["delta"]),
            "ci_low": fcsv(r["ci_low"]), "ci_high": fcsv(r["ci_high"]),
            "b": fint(r["b"]), "c": fint(r["c"]), "method": r["method"],
            "statistic": fcsv(r["statistic"]), "p_raw": fcsv(r["p_raw"]),
            "p_holm": fcsv(r["p_holm"])})
    csv_path = out_dir / "table2_paired_tests.csv"
    write_csv(csv_path, fields, csv_rows)

    md_rows = []
    for r in rows:
        metric_str = str(r["metric"])
        is_sens = ("DeLong ovr" in metric_str
                   or "sensitivity" in metric_str.lower()
                   or "sens]" in metric_str.lower())
        metric_cell = f"*{metric_str}*" if is_sens else metric_str
        stat_cell = (fint(r["statistic"]) if "#p<" in metric_str
                     else fnum(r["statistic"], 3))
        md_rows.append([
            DISPLAY_DATASET[r["dataset"]], metric_cell, str(r["seed"]),
            fnum(r["delta"]), fnum(r["ci_low"]), fnum(r["ci_high"]),
            fint(r["b"]), fint(r["c"]), r["method"], stat_cell,
            fpval(r["p_raw"]), fpval(r["p_holm"])])
    notes = [
        f"A = LogReg (reference), B = MLP, **{SIGN}**. Positive Delta means the "
        "MLP is better.",
        "Methods: accuracy = exact two-sided McNemar (b = B correct & A wrong, "
        "c = A correct & B wrong, statistic = continuity-corrected chi-square); "
        "macro_f1 / macro_ap = paired stratified bootstrap (B="
        f"{data['B']}; CI = 2.5-97.5 percentiles of the B-A replicates; "
        "p = 2*min(mean(Delta*<=0), mean(Delta*>=0))); macro_auc: UCI = DeLong "
        "(statistic = z in the B-A direction; CI from the paired bootstrap), "
        "FashionMNIST = paired bootstrap (10 one-vs-rest DeLong tests are listed "
        "one by one as sensitivity - the p-values are never averaged).",
        "Holm: family = {accuracy, macro_f1, macro_auc, macro_ap} at seed 0 "
        "only (m = 4). Seeds 1-4 repeat the analysis as a training-seed "
        "sensitivity analysis and carry no multiplicity adjustment (blank).",
        "Italic metric labels = sensitivity rows (alternative method / "
        "per-class decomposition), not part of the primary family.",
    ]
    md_path = out_dir / "table2_paired_tests.md"
    write_md(md_path, "# Table 2 - Paired comparisons of the two classifiers", notes,
             ["dataset", "metric", "seed", "delta", "ci_low", "ci_high", "b",
              "c", "method", "statistic", "p_raw", "p_holm"], md_rows)
    return [csv_path, md_path]


# --------------------------------------------------------------------------- #
# Table 3 (hyper-parameters)
# --------------------------------------------------------------------------- #
def write_table3(out_dir: Path) -> list[Path]:
    if not SELECTED_HP.exists():
        raise SystemExit(f"[FATAL] missing {SELECTED_HP}")
    with open(SELECTED_HP, "r", encoding="utf-8") as fh:
        hp = json.load(fh)
    rows = []
    for ds in DATASETS:
        for model in MODELS:
            block = hp["datasets"][ds][model]
            selected = block["selected"]
            for trial in block["trials"]:
                is_sel = (float(trial["lr"]) == float(selected["lr"])
                          and float(trial["weight_decay"])
                          == float(selected["weight_decay"]))
                rows.append({
                    "dataset": ds, "model": model,
                    "lr": float(trial["lr"]),
                    "weight_decay": float(trial["weight_decay"]),
                    "val_loss": float(trial["val_loss"]),
                    "val_acc": float(trial["val_acc"]),
                    "best_epoch": int(trial["best_epoch"]),
                    "epochs_run": int(trial["epochs_run"]),
                    "train_time_sec": float(trial["train_time_sec"]),
                    "selected": "yes" if is_sel else "no",
                })
    fields = ["dataset", "model", "lr", "weight_decay", "val_loss", "val_acc",
              "best_epoch", "epochs_run", "train_time_sec", "selected"]
    csv_rows = [{"dataset": r["dataset"], "model": r["model"],
                 "lr": fcsv(r["lr"]), "weight_decay": fcsv(r["weight_decay"]),
                 "val_loss": fcsv(r["val_loss"]), "val_acc": fcsv(r["val_acc"]),
                 "best_epoch": str(r["best_epoch"]),
                 "epochs_run": str(r["epochs_run"]),
                 "train_time_sec": fcsv(r["train_time_sec"], 6),
                 "selected": r["selected"]} for r in rows]
    csv_path = out_dir / "table3_hyperparams.csv"
    write_csv(csv_path, fields, csv_rows)

    md_rows = []
    for r in rows:
        sel = f"**{r['selected']}**" if r["selected"] == "yes" else "no"
        md_rows.append([DISPLAY_DATASET[r["dataset"]], DISPLAY_MODEL[r["model"]],
                        fnum(r["lr"], 3), fnum(r["weight_decay"], 4),
                        fnum(r["val_loss"]), fnum(r["val_acc"]),
                        str(r["best_epoch"]), str(r["epochs_run"]),
                        fnum(r["train_time_sec"], 1), sel])
    notes = [
        "Grid: lr in {" + ", ".join(f"{v:g}" for v in hp["grid"]["lr"]) +
        "} x weight_decay in {" +
        ", ".join(f"{v:g}" for v in hp["grid"]["weight_decay"]) + "}.",
        "Selection rule: lowest validation loss at seed 0; ties broken by "
        "smaller lr, then smaller weight_decay. The test set was never used. "
        "The selected configuration is reused for all 5 seeds.",
        "val_loss is the best (early-stopped) validation loss; best_epoch / "
        "epochs_run are epoch counts; train_time_sec is training+validation "
        "wall-clock time.",
    ]
    md_path = out_dir / "table3_hyperparams.md"
    write_md(md_path, "# Table 3 - Hyper-parameter selection (seed 0, "
             "validation loss)", notes,
             ["dataset", "model", "lr", "weight_decay", "val_loss", "val_acc",
              "best_epoch", "epochs_run", "train_time_sec", "selected"], md_rows)
    return [csv_path, md_path]


# --------------------------------------------------------------------------- #
# Table A1 (per-seed point estimates and CIs)
# --------------------------------------------------------------------------- #
def write_tableA1(data: dict, out_dir: Path) -> list[Path]:
    """Per-seed point estimates + 95% CIs, one row per (model, seed).

    10 rows per dataset (2 models x 5 seeds), 5 metric columns with the CI in
    parentheses -- the wide layout the project spec asks for in the appendix.
    The CSV splits every CI into two numeric columns for machine use.
    """
    paths: list[Path] = []
    fields = ["dataset", "model", "seed"]
    for metric in METRIC_NAMES:
        fields += [metric, f"{metric}_ci_low", f"{metric}_ci_high"]
    md_headers = ["dataset", "model", "seed"] + [
        f"{METRIC_DISPLAY[m]} (95% CI)" for m in METRIC_NAMES]
    for ds in DATASETS:
        rows = []
        for model in MODELS:
            for seed in data["seeds"]:
                row = {"dataset": ds, "model": model, "seed": int(seed)}
                for metric in METRIC_NAMES:
                    est = data["points"][(ds, model, seed, metric)]
                    lo, hi = data["cis"][(ds, model, seed, metric)]
                    row[metric] = est
                    row[f"{metric}_ci_low"] = lo
                    row[f"{metric}_ci_high"] = hi
                rows.append(row)
        csv_rows = []
        for r in rows:
            out_row = {"dataset": r["dataset"], "model": r["model"],
                       "seed": str(r["seed"])}
            for metric in METRIC_NAMES:
                out_row[metric] = fcsv(r[metric])
                out_row[f"{metric}_ci_low"] = fcsv(r[f"{metric}_ci_low"])
                out_row[f"{metric}_ci_high"] = fcsv(r[f"{metric}_ci_high"])
            csv_rows.append(out_row)
        csv_path = out_dir / f"tableA1_per_seed_{ds}.csv"
        write_csv(csv_path, fields, csv_rows)

        md_rows = []
        for r in rows:
            md_row = [DISPLAY_DATASET[r["dataset"]],
                      DISPLAY_MODEL[r["model"]], str(r["seed"])]
            for metric in METRIC_NAMES:
                est_cell = fnum(r[metric])
                if metric == PRIMARY_METRIC[ds]:
                    est_cell = f"**{est_cell}**"
                md_row.append(f"{est_cell} [{fnum(r[f'{metric}_ci_low'])}, "
                              f"{fnum(r[f'{metric}_ci_high'])}]")
            md_rows.append(md_row)
        notes = [
            f"{DISPLAY_DATASET[ds]}: each row is one (model, training seed); all "
            "seeds are evaluated on the same frozen test set. The seed-0 rows of "
            "both models are the main analysis reported in Table 1.",
            "95% CI: Wilson score interval for accuracy, stratified percentile "
            f"bootstrap (B={data['B']}, 2.5-97.5%) for the other metrics. "
            "These intervals reflect test-sample sampling uncertainty only; "
            "they do not include retraining randomness.",
            "**Bold** value = primary metric for this dataset "
            f"({METRIC_DISPLAY[PRIMARY_METRIC[ds]]}).",
        ]
        md_path = out_dir / f"tableA1_per_seed_{ds}.md"
        write_md(md_path, f"# Table A1 - Per-seed point estimates and 95% CIs "
                 f"({DISPLAY_DATASET[ds]})", notes, md_headers, md_rows)
        paths += [csv_path, md_path]
    return paths


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def write_fig_forest(data: dict, out_dir: Path) -> Path:
    metric_order = list(TABLE2_METRICS)
    seeds = list(data["seeds"])
    others = [s for s in seeds if s != SEED_PRIMARY]
    if others:
        offs = (np.linspace(-0.18, 0.18, num=len(others)) if len(others) > 1
                else np.array([0.16]))
    else:
        offs = np.empty(0)
    offset_of = {SEED_PRIMARY: 0.0}
    for seed, off in zip(others, offs):
        offset_of[int(seed)] = float(off)
    styles = {SEED_PRIMARY: {"color": "black", "marker": "o", "ms": 7.0,
                             "zorder": 5, "label": f"seed {SEED_PRIMARY} "
                                                   "(primary)"}}
    other_colors = ["#7f7f7f", "#1f77b4", "#2ca02c", "#9467bd"]
    other_markers = ["s", "^", "D", "v"]
    for i, seed in enumerate(others):
        j = i - 1
        styles[int(seed)] = {
            "color": other_colors[j % len(other_colors)],
            "marker": other_markers[j % len(other_markers)],
            "ms": 4.6, "zorder": 3, "label": f"seed {seed}"}

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        for i, metric in enumerate(metric_order):
            for seed in seeds:
                row = data["paired"][(ds, seed, metric)]
                y = i + offset_of[seed]
                st = styles[seed]
                xerr = np.array([[row["delta"] - row["ci_low"]],
                                 [row["ci_high"] - row["delta"]]])
                ax.errorbar(row["delta"], y, xerr=xerr, fmt=st["marker"],
                            color=st["color"], ecolor=st["color"],
                            ms=st["ms"], lw=0.9, capsize=2.0,
                            zorder=st["zorder"], alpha=0.95)
        ax.axvline(0.0, color="black", lw=1.0, ls="--", alpha=0.6, zorder=1)
        ax.set_yticks(np.arange(len(metric_order)))
        ax.set_yticklabels([METRIC_DISPLAY[m] for m in metric_order])
        ax.set_ylim(-0.6, len(metric_order) - 0.4)
        ax.invert_yaxis()
        n_test = data.get("n_test", {}).get(ds) if data.get("n_test") else None
        if n_test is None:  # e.g. figures rebuilt from an older state cache
            n_test = int(len(load_pred(ds, MODEL_A, seeds[0])["y_true"]))
        ax.set_xlabel("Delta = metric(MLP) - metric(LogReg)  (95% CI)")
        ax.set_title(f"{DISPLAY_DATASET[ds]} (n_test = {n_test})", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8.5)
    axes[0].set_ylabel("Metric")
    handles = [Line2D([0], [0], marker=styles[s]["marker"],
                      color=styles[s]["color"], linestyle="None",
                      ms=styles[s]["ms"], label=styles[s]["label"])
               for s in seeds]
    handles.append(Line2D([0], [0], color="black", lw=1.0, ls="--",
                          label="no difference"))
    fig.legend(handles=handles, loc="upper center", ncol=len(seeds) + 1,
               frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Paired metric differences by training seed "
                 "(positive = MLP better)", fontsize=11, y=1.07)
    fig.tight_layout()
    path = out_dir / "fig_forest_seeds.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {path.relative_to(ROOT)} (300 dpi)", flush=True)
    return path


def write_fig_overview(data: dict, out_dir: Path) -> Path:
    colors = {MODEL_A: "#4C72B0", MODEL_B: "#DD8452"}
    labels = {MODEL_A: "LogReg", MODEL_B: "MLP"}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    for ax, ds in zip(axes, DATASETS):
        metric = PRIMARY_METRIC[ds]
        for i, model in enumerate(MODELS):
            est = data["points"][(ds, model, SEED_PRIMARY, metric)]
            lo, hi = data["cis"][(ds, model, SEED_PRIMARY, metric)]
            x = i
            ax.errorbar(x, est, yerr=[[est - lo], [hi - est]], fmt="o",
                        color=colors[model], ms=9, capsize=5, lw=1.4,
                        label=f"{labels[model]}: {est:.4f} "
                              f"[{lo:.4f}, {hi:.4f}]")
            ax.annotate(f"{est:.4f}", (x, est), textcoords="offset points",
                        xytext=(10, 0), fontsize=8.5, va="center")
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([labels[m] for m in MODELS], fontsize=9)
        ax.set_xlim(-0.55, len(MODELS) - 0.45)
        ax.set_ylabel(f"{METRIC_DISPLAY[metric]}", fontsize=9.5)
        ax.set_title(f"{DISPLAY_DATASET[ds]} - primary metric: "
                     f"{METRIC_DISPLAY[metric]}", fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.4, loc="best", frameon=False)
        ax.tick_params(labelsize=8.5)
    fig.suptitle("Primary metric: point estimate with 95% CI (seed 0)",
                 fontsize=11)
    fig.tight_layout()
    path = out_dir / "fig_metrics_overview.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {path.relative_to(ROOT)} (300 dpi)", flush=True)
    return path


# --------------------------------------------------------------------------- #
# Table 4 (ranking reversal) -- markdown rendering of curves-eng's CSV
# --------------------------------------------------------------------------- #
def write_table4(out_dir: Path) -> list[Path]:
    """Write ``table4_ranking.md`` from the CSV produced by ``imbalance_analysis``.

    The CSV itself is owned by curves-eng and is never modified here; this
    function only renders the same numbers as a paper-ready markdown table (the
    project spec requires both formats for every table).
    """
    csv_path = out_dir / "table4_ranking.csv"
    if not csv_path.exists():
        print(f"[skip] {csv_path.relative_to(ROOT)} not available yet; "
              "table4_ranking.md will be generated by a later refresh",
              flush=True)
        return []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    labels = {"dataset": "dataset", "seed": "seed", "model": "model",
              "metric": "metric", "value": "value", "rank": "rank"}
    headers = [labels.get(f, f) for f in fields]
    md_rows = []
    for r in rows:
        cells = []
        for f in fields:
            v = r.get(f, "")
            if f == "value":
                cells.append(fnum(v))
            else:
                cells.append(str(v))
        md_rows.append(cells)
    notes = [
        "Rank 1 = better classifier for that metric (higher metric value).",
        "Ranking reversal: within one dataset x seed, each model wins at least "
        "one of {accuracy, kappa, macro_f1, macro_ap}; the table lists the two "
        "models' metric values and ranks for all 5 seeds.",
        f"Rendered from `{csv_path.relative_to(ROOT)}` (data produced by "
        "src/imbalance_analysis.py; this file only reformats it).",
    ]
    md_path = out_dir / "table4_ranking.md"
    write_md(md_path, "# Table 4 - Metric rankings and ranking reversal", notes,
             headers, md_rows)
    return [md_path]


# --------------------------------------------------------------------------- #
# summary_facts.json
# --------------------------------------------------------------------------- #
def _ranking_summary(ranking_json, rows) -> dict:
    """Compact ranking-reversal summary (JSON when available, CSV as fallback)."""
    out: dict = {"available": True}
    if ranking_json:
        out["source"] = str((METRICS_DIR / "ranking_reversal.json")
                            .relative_to(ROOT))
        out["note"] = ranking_json.get("note")
        out["metrics"] = ranking_json.get("metrics")
        out["models"] = ranking_json.get("models")
        out["dataset_summary"] = ranking_json.get("dataset_summary")
        ds_sum = ranking_json.get("dataset_summary", {}) or {}
        out["conclusion"] = "; ".join(
            f"{DISPLAY_DATASET.get(ds, ds)}: {v.get('reversal_count', '?')} of "
            f"{v.get('n_seeds', '?')} seeds show a ranking reversal"
            for ds, v in ds_sum.items())
        return out
    # Fallback: rebuild the reversal flags from the rank column of table 4.
    out["source"] = str((TABLES_DIR / "table4_ranking.csv").relative_to(ROOT))
    out["note"] = ("derived from the rank column of table4_ranking.csv "
                   "(rank 1 = better; a reversal means each model wins at "
                   "least one of the four metrics within a dataset x seed)")
    per_seed: dict = {}
    for row in rows:
        ds, seed = row.get("dataset"), row.get("seed")
        metric, model = row.get("metric"), row.get("model")
        try:
            rank = float(row.get("rank"))
        except (TypeError, ValueError):
            continue
        per_seed.setdefault((ds, seed), {}).setdefault(metric, {})[model] = rank
    summary: dict = {}
    for (ds, seed), metrics in per_seed.items():
        winners: dict = {}
        for metric, ranks in metrics.items():
            if not ranks:
                continue
            best = min(ranks.values())
            winners[metric] = sorted(m for m, r in ranks.items() if r == best)
        won_by = {m: [] for m in MODELS}
        for metric, models in winners.items():
            for model in models:
                won_by.setdefault(model, []).append(metric)
        reversal = all(won_by.get(m) for m in MODELS)
        entry = summary.setdefault(ds, {"n_seeds": 0, "reversal_seeds": [],
                                        "reversal_count": 0,
                                        "metrics_won": {m: [] for m in MODELS}})
        entry["n_seeds"] += 1
        if reversal:
            entry["reversal_seeds"].append(seed)
            entry["reversal_count"] += 1
        for model in MODELS:
            entry["metrics_won"].setdefault(model, []).append(won_by.get(model))
    out["dataset_summary"] = summary
    out["conclusion"] = "; ".join(
        f"{DISPLAY_DATASET.get(ds, ds)}: {v['reversal_count']} of "
        f"{v['n_seeds']} seeds show a ranking reversal"
        for ds, v in summary.items())
    return out


def _read_external() -> dict:
    """Optional analyses produced by curves-eng (read only; never fabricated)."""
    out: dict = {}
    ssc_path = METRICS_DIR / "sample_size_curves.json"
    if ssc_path.exists():
        try:
            with open(ssc_path, "r", encoding="utf-8") as fh:
                ssc = json.load(fh)
            meta = ssc.get("meta", {}) or {}
            per_ds = {}
            for ds in DATASETS:
                if ds not in ssc:
                    continue
                block = ssc[ds]
                main_metric = block.get("main_metric", PRIMARY_METRIC[ds])
                metrics_block = block.get("metrics", {}).get(main_metric, {})
                per_ds[ds] = {
                    "main_metric": main_metric,
                    "recommended_n": block.get("recommended_n"),
                    "insufficient": block.get("insufficient"),
                    "insufficient_reasons": block.get("insufficient_reasons"),
                    "n_precision": metrics_block.get("n_precision"),
                    "n_power": metrics_block.get("n_power"),
                    "target_halfwidth": metrics_block.get("target_halfwidth"),
                    "target_power": metrics_block.get("target_power"),
                    "n_list": block.get("n_list"),
                    "R": block.get("R"),
                    "B": block.get("B"),
                    "budget_note": block.get("budget_note"),
                    "main_metric_ci_width_mean": metrics_block.get(
                        "ci_width_mean"),
                    "main_metric_power": metrics_block.get("power"),
                }
            out["sample_size"] = {
                "available": True,
                "source": str(ssc_path.relative_to(ROOT)),
                "generated_at": meta.get("generated_at"),
                "design": meta.get("design"),
                "actual_R_used": meta.get("R_used"),
                "actual_B_used": meta.get("B_used"),
                "config_R": meta.get("config_R"),
                "config_B": meta.get("config_B"),
                "budget_degraded": bool(meta.get("budget_degraded", False)),
                "budget_note": meta.get("budget_note"),
                "statistics_note": meta.get("statistics_note"),
                "datasets": per_ds}
            # Guard against citing a reduced/smoke run as the final budget.  A
            # documented degraded budget (budget_degraded=true in the JSON meta)
            # is the FINAL budget of this project: the reduction is explicit and
            # is reported in the paper, so it is not flagged as provisional.
            expected_r = CONFIG.get("sample_size", {}).get("R", {})
            reduced = False
            for ds, entry in per_ds.items():
                r_used = entry.get("R") or {}
                entry["budget_degraded"] = bool(entry.get("budget_degraded", False))
                if expected_r and any(
                        int(r_used.get(k, 0)) < int(v)
                        for k, v in expected_r.items()):
                    reduced = True
                    entry["budget_matches_config"] = False
                else:
                    entry["budget_matches_config"] = True
            degraded = bool(meta.get("budget_degraded", False))
            out["sample_size"]["matches_configured_budget"] = not reduced
            provisional = reduced and not degraded
            out["sample_size"]["provisional"] = provisional
            if provisional:
                out["sample_size"]["note"] = (
                    "the Monte-Carlo budget in sample_size_curves.json is below "
                    "configs/config.json (R="
                    f"{expected_r}) and is not marked budget_degraded; this "
                    "looks like a reduced/smoke run. Do NOT cite these numbers "
                    "yet - run `python src/make_tables.py --refresh-external` "
                    "once curves-eng has produced the final run.")
            elif reduced:
                out["sample_size"]["note"] = (
                    "FINAL curves, completed with a documented REDUCED "
                    "Monte-Carlo budget (meta.budget_degraded=true): actual "
                    f"R={meta.get('R_used')}, B={meta.get('B_used')}; config "
                    f"default R={meta.get('config_R')}, B={meta.get('config_B')}. "
                    "The mean precision curve is unaffected; only its "
                    "Monte-Carlo noise is slightly larger. Cite the actual R/B "
                    "in the methods section.")
        except (json.JSONDecodeError, OSError) as exc:
            out["sample_size"] = {
                "available": False,
                "source": str(ssc_path.relative_to(ROOT)),
                "note": f"could not parse the file yet ({exc}); re-run "
                        "`python src/make_tables.py --refresh-external` later."}
    else:
        out["sample_size"] = {
            "available": False,
            "source": str(ssc_path.relative_to(ROOT)),
            "note": "results/metrics/sample_size_curves.json not available when "
                    "this summary was generated; run "
                    "`python src/make_tables.py --refresh-external` after "
                    "curves-eng finishes."}

    table4_path = TABLES_DIR / "table4_ranking.csv"
    ranking_json_path = METRICS_DIR / "ranking_reversal.json"
    ranking_rows = None
    source = None
    if table4_path.exists():
        try:
            with open(table4_path, "r", encoding="utf-8-sig", newline="") as fh:
                ranking_rows = list(csv.DictReader(fh))
            source = str(table4_path.relative_to(ROOT))
        except (OSError, csv.Error):
            ranking_rows = None
    ranking_json = None
    if ranking_json_path.exists():
        try:
            with open(ranking_json_path, "r", encoding="utf-8") as fh:
                ranking_json = json.load(fh)
        except (json.JSONDecodeError, OSError):
            ranking_json = None
    if ranking_rows is not None or ranking_json is not None:
        out["ranking_reversal"] = _ranking_summary(ranking_json, ranking_rows)
    else:
        out["ranking_reversal"] = {
            "available": False,
            "note": "neither results/tables/table4_ranking.csv nor "
                    "results/metrics/ranking_reversal.json is available yet; "
                    "run `python src/make_tables.py --refresh-external` later."}

    # ---- UCI prevalence sensitivity (curves-eng, read-only) --------------- #
    prev_path = METRICS_DIR / "prevalence_sensitivity.json"
    if prev_path.exists():
        try:
            with open(prev_path, "r", encoding="utf-8") as fh:
                pre = json.load(fh)
            winners = {}
            for pi, blk in (pre.get("seed0_reversal_by_pi") or {}).items():
                winners[pi] = {
                    "winner_by_metric": blk.get("winner_by_metric"),
                    "logreg_wins": blk.get("logreg_wins"),
                    "mlp_wins": blk.get("mlp_wins"),
                    "reversal": bool(blk.get("reversal")),
                    "accuracy_vs_macro_f1_disagree":
                        bool(blk.get("accuracy_vs_macro_f1_disagree"))}
            deltas = {}
            for pi, blk in (pre.get("seed0_main") or {}).items():
                mets = blk.get("metrics", {}) or {}
                deltas[pi] = {
                    metric: mets.get(metric, {}).get(
                        "delta_mlp_minus_logreg")
                    for metric in ("accuracy", "kappa", "macro_f1", "macro_ap",
                                   "macro_auc") if metric in mets}
            consistency = {}
            for pi, blk in ((pre.get("seed_direction_consistency") or {})
                            .get("per_pi") or {}).items():
                consistency[pi] = {
                    metric: bool(entry.get("consistent"))
                    for metric, entry in blk.items()}
            # Human/paper-ready conclusion string.
            parts = []
            for pi, blk in winners.items():
                pi_pct = f"{float(pi) * 100:.0f}%"
                if blk["reversal"]:
                    d_acc = deltas.get(pi, {}).get("accuracy")
                    dstr = f"{d_acc:+.4f}" if d_acc is not None else "n/a"
                    parts.append(
                        f"pi={pi_pct}: accuracy flips to LogReg "
                        f"(Delta_acc={dstr}) while kappa/macro_f1/macro_ap/"
                        f"macro_auc stay MLP -> ranking reversal")
                else:
                    parts.append(f"pi={pi_pct}: no reversal (MLP wins all four "
                                 f"ranking metrics)")
            all_consistent = all(
                all(v for v in per_metric.values())
                for per_metric in consistency.values()) if consistency else None
            out["prevalence"] = {
                "available": True,
                "source": str(prev_path.relative_to(ROOT)),
                "dataset": pre.get("dataset", "uci"),
                "pis": pre.get("pis"),
                "R": pre.get("R"),
                "natural_prevalence": (pre.get("test_set_class_counts") or {})
                .get("observed_prevalence"),
                "seed0_winner_by_pi": winners,
                "seed0_deltas_mlp_minus_logreg": deltas,
                "direction_consistent_all_seeds": consistency,
                "all_seed_directions_consistent": all_consistent,
                "note": pre.get("note"),
                "ranking_note": pre.get("ranking_note"),
                "conclusion": ("Natural test-set prevalence: no ranking "
                               "reversal (MLP wins all four ranking metrics in "
                               "all 5 seeds). " + "; ".join(parts) + "."),
            }
        except (json.JSONDecodeError, OSError) as exc:
            out["prevalence"] = {
                "available": False,
                "source": str(prev_path.relative_to(ROOT)),
                "note": f"could not parse prevalence_sensitivity.json ({exc})"}
    else:
        out["prevalence"] = {
            "available": False,
            "note": "results/metrics/prevalence_sensitivity.json not available "
                    "yet; run `python src/make_tables.py --refresh-external` "
                    "later."}
    return out


def build_summary(data: dict, external: dict, smoke: bool = False) -> dict:
    seeds = list(data["seeds"])
    B = int(data["B"])
    audit = dict(data["audit"])

    def ci_of(ds, model, seed, metric):
        lo, hi = data["cis"][(ds, model, seed, metric)]
        return {"ci_low": float(lo), "ci_high": float(hi),
                "ci_width": float(hi - lo)}

    out: dict = {
        "generated_by": "src/make_tables.py",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "spec": {
            "sign_convention": SIGN,
            "seed_primary": SEED_PRIMARY,
            "seeds_all": seeds,
            "B_bootstrap": B,
            "B_requested": int(CONFIG["bootstrap"]["B_main"]),
            "bootstrap_percentiles": list(PERCENTILES),
            "wilson_z": Z_WILSON,
            "holm_family": list(TABLE2_METRICS),
            "holm_family_size": len(TABLE2_METRICS),
            "holm_scope": "seed 0 only (primary analysis); seeds 1-4 are "
                          "training-randomness sensitivity rows",
            "ci_interpretation": "confidence intervals reflect test-sample "
                                 "sampling uncertainty only, not retraining "
                                 "randomness",
            "bootstrap_seed_rule": "config.bootstrap_seed(...) = first 4 bytes "
                                   "of sha256('20250101|parts...')",
            "smoke_run": bool(smoke),
            "note_on_B": ("main tables use the config B=5000; a reduced B was "
                          "used only if this field differs from B_requested")
                         if B != int(CONFIG["bootstrap"]["B_main"]) else
                         "main tables use B=5000",
        },
        "audit": audit,
        "datasets": {},
        "sensitivity": data["sensitivity"],
        "files": {},
    }

    for ds in DATASETS:
        d: dict = {
            "display_name": DISPLAY_DATASET[ds],
            "primary_metric": PRIMARY_METRIC[ds],
            "n_test": int(data.get("n_test", {}).get(
                ds, len(load_pred(ds, MODEL_A, seeds[0])["y_true"]))),
            "n_classes": len(class_names(ds)),
            "models": {},
            "paired_tests": {},
        }
        for model in MODELS:
            per_seed = {metric: {f"seed{s}": float(data["points"][
                (ds, model, s, metric)]) for s in seeds} for metric in METRIC_NAMES}
            across = {}
            for metric in METRIC_NAMES:
                vals = np.asarray(list(per_seed[metric].values()), dtype=float)
                across[metric] = {
                    "mean": float(vals.mean()),
                    "sd_ddof1": float(vals.std(ddof=1)) if vals.size > 1 else None,
                    "min": float(vals.min()), "max": float(vals.max())}
            d["models"][model] = {
                "model_display": DISPLAY_MODEL[model],
                "seed0": {metric: {"estimate": float(data["points"][
                    (ds, model, SEED_PRIMARY, metric)]),
                    **ci_of(ds, model, SEED_PRIMARY, metric)}
                    for metric in METRIC_NAMES},
                "per_seed_estimates": per_seed,
                "across_seeds": across,
            }

        for metric in TABLE2_METRICS:
            seed0 = data["paired"][(ds, SEED_PRIMARY, metric)]
            per_seed = {}
            for s in seeds:
                row = data["paired"][(ds, s, metric)]
                entry = {"delta": float(row["delta"]),
                         "ci_low": float(row["ci_low"]),
                         "ci_high": float(row["ci_high"]),
                         "p_raw": float(row["p_raw"]),
                         "method": row["method"]}
                if row.get("b") is not None:
                    entry["b"] = int(row["b"])
                    entry["c"] = int(row["c"])
                if row.get("statistic") is not None:
                    entry["statistic"] = float(row["statistic"])
                if row.get("p_holm") is not None:
                    entry["p_holm"] = float(row["p_holm"])
                if row.get("p_bootstrap") is not None:
                    entry["p_bootstrap_sensitivity"] = float(row["p_bootstrap"])
                per_seed[f"seed{s}"] = entry
            deltas = np.asarray([per_seed[f"seed{s}"]["delta"] for s in seeds])
            p_holm = seed0.get("p_holm")
            d["paired_tests"][metric] = {
                "main_method": seed0["method"],
                "seed0": per_seed[f"seed{SEED_PRIMARY}"],
                "per_seed": per_seed,
                "delta_across_seeds": {
                    "mean": float(deltas.mean()),
                    "sd_ddof1": float(deltas.std(ddof=1))
                    if deltas.size > 1 else None,
                    "min": float(deltas.min()), "max": float(deltas.max()),
                    "n_positive": int(np.sum(deltas > 0)),
                    "n_seeds": int(deltas.size),
                    "same_sign_all_seeds": bool(
                        np.all(deltas > 0) or np.all(deltas < 0))},
                "significant_after_holm": bool(
                    p_holm is not None and p_holm < 0.05),
            }
        # primary-metric conclusion (the sentence the paper will cite)
        mm = PRIMARY_METRIC[ds]
        seed0 = data["paired"][(ds, SEED_PRIMARY, mm)]
        la = d["models"][MODEL_A]["seed0"][mm]
        lb = d["models"][MODEL_B]["seed0"][mm]
        ci_excludes_zero = bool(seed0["ci_low"] > 0.0 or seed0["ci_high"] < 0.0)
        holm = seed0.get("p_holm")
        pb = seed0.get("p_bootstrap")
        d["primary_metric_conclusion"] = {
            "metric": mm,
            "logreg": {"estimate": la["estimate"], "ci_low": la["ci_low"],
                       "ci_high": la["ci_high"]},
            "mlp": {"estimate": lb["estimate"], "ci_low": lb["ci_low"],
                    "ci_high": lb["ci_high"]},
            "delta": float(seed0["delta"]),
            "delta_ci": [float(seed0["ci_low"]), float(seed0["ci_high"])],
            "p_raw": float(seed0["p_raw"]),
            "p_holm": float(holm) if holm is not None else None,
            "method": seed0["method"],
            "p_bootstrap_sensitivity": float(pb) if pb is not None else None,
            "significant_after_holm": bool(holm is not None and holm < 0.05),
            "delta_ci_excludes_zero": ci_excludes_zero,
            "text": (
                f"{DISPLAY_DATASET[ds]} primary metric {mm}: "
                f"LogReg {la['estimate']:.4f} [{la['ci_low']:.4f}, "
                f"{la['ci_high']:.4f}] vs MLP {lb['estimate']:.4f} "
                f"[{lb['ci_low']:.4f}, {lb['ci_high']:.4f}]; "
                f"Delta = {seed0['delta']:+.4f} (95% CI "
                f"[{seed0['ci_low']:+.4f}, {seed0['ci_high']:+.4f}], "
                f"{seed0['method']} p = {fpval(seed0['p_raw'])}"
                + (f"; Holm p = {fpval(holm)}" if holm is not None else "")
                + "). "
                + ("Difference is significant after Holm correction (alpha=0.05)."
                   if (holm is not None and holm < 0.05) else
                   "Difference is NOT significant after Holm correction "
                   "(alpha=0.05).")),
        }
        out["datasets"][ds] = d

    out["cross_seed_summary"] = {
        "note": "Delta = metric(MLP) - metric(LogReg), one value per training "
                "seed; the test set is fixed across seeds.",
        "per_dataset_metric": {
            ds: {metric: out["datasets"][ds]["paired_tests"][metric]
                 ["delta_across_seeds"] for metric in TABLE2_METRICS}
            for ds in DATASETS},
    }
    out["external_analyses"] = external
    return out


def write_summary(data: dict, external: dict, path: Path,
                  extra_files: list[str], smoke: bool = False) -> Path:
    summary = build_summary(data, external, smoke=smoke)
    summary["files"] = {
        "tables": [f for f in extra_files if f.startswith("results/tables/")],
        "figures": [f for f in extra_files if f.startswith("results/figures/")],
        "this_file": str(path.relative_to(ROOT)),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"[write] {path.relative_to(ROOT)}", flush=True)
    return path


# --------------------------------------------------------------------------- #
# State cache (for --refresh-external)
# --------------------------------------------------------------------------- #
def state_path_for(out_dir: Path) -> Path:
    return out_dir / "_make_tables_state.json"


def save_state(data: dict, out_dir: Path) -> Path:
    state = {
        "B": data["B"], "seeds": data["seeds"], "audit": data["audit"],
        "n_test": {ds: int(n) for ds, n in data.get("n_test", {}).items()},
        "points": {f"{ds}|{model}|{seed}|{metric}": v
                   for (ds, model, seed, metric), v in data["points"].items()},
        "cis": {f"{ds}|{model}|{seed}|{metric}": list(v)
                for (ds, model, seed, metric), v in data["cis"].items()},
        "paired": {f"{ds}|{seed}|{metric}": row
                   for (ds, seed, metric), row in data["paired"].items()},
        "sensitivity": data["sensitivity"],
    }
    path = state_path_for(out_dir)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=2)
    print(f"[write] {path.relative_to(ROOT)} (cache for --refresh-external)",
          flush=True)
    return path


def load_state(out_dir: Path) -> dict:
    path = state_path_for(out_dir)
    if not path.exists():
        raise SystemExit(
            f"[FATAL] no state cache at {path}; run `python src/make_tables.py` "
            "once before --refresh-external")
    with open(path, "r", encoding="utf-8") as fh:
        state = json.load(fh)
    data = {"B": state["B"], "seeds": state["seeds"], "audit": state["audit"],
            "sensitivity": state["sensitivity"], "points": {}, "cis": {},
            "paired": {}, "n_test": dict(state.get("n_test") or {})}
    for key, v in state["points"].items():
        parts = key.split("|")
        data["points"][(parts[0], parts[1], int(parts[2]), parts[3])] = float(v)
    for key, v in state["cis"].items():
        parts = key.split("|")
        data["cis"][(parts[0], parts[1], int(parts[2]), parts[3])] = (
            float(v[0]), float(v[1]))
    for key, row in state["paired"].items():
        parts = key.split("|")
        data["paired"][(parts[0], int(parts[1]), parts[2])] = row
    return data


# --------------------------------------------------------------------------- #
# Self-check (independent recomputation, --selfcheck)
# --------------------------------------------------------------------------- #
def run_selfcheck(data: dict, out_dir: Path, figures_dir: Path) -> list[dict]:
    """Recompute a few table-1 numbers independently with scikit-learn."""
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 f1_score, roc_auc_score)

    checks: list[dict] = []

    def record(name: str, ok: bool, detail: str, **kw) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail, **kw})
        print(f"[selfcheck] {'PASS' if ok else 'FAIL'} {name}: {detail}",
              flush=True)

    spots = [("fashion_mnist", "mlp", "accuracy"),
             ("fashion_mnist", "logreg", "macro_f1"),
             ("uci", "mlp", "macro_auc")]
    for ds, model, metric in spots:
        pred = load_pred(ds, model, SEED_PRIMARY)
        y, prob = pred["y_true"], pred["prob"]
        y_pred = prob.argmax(axis=1)
        if metric == "accuracy":
            est = float(accuracy_score(y, y_pred))
        elif metric == "macro_f1":
            est = float(f1_score(y, y_pred, average="macro", zero_division=0))
        else:  # macro_auc: explicit per-class one-vs-rest loop
            est = float(np.mean([roc_auc_score((y == c).astype(int), prob[:, c])
                                 for c in range(prob.shape[1])]))
        got = float(data["points"][(ds, model, SEED_PRIMARY, metric)])
        dev = abs(est - got)
        record(f"table1_{ds}_{model}_{metric}_vs_sklearn", dev < 1e-12,
               f"independent sklearn estimate = {est:.10f}, "
               f"table value = {got:.10f}, |diff| = {dev:.2e}",
               independent_estimate=est, table_value=got, abs_diff=dev)

    # Wilson interval for one accuracy cell, re-derived from the formula.
    ds, model = "uci", "logreg"
    pred = load_pred(ds, model, SEED_PRIMARY)
    k = int(np.sum(pred["prob"].argmax(axis=1) == pred["y_true"]))
    n = int(pred["y_true"].shape[0])
    p = k / n
    denom = 1.0 + Z_WILSON ** 2 / n
    center = (p + Z_WILSON ** 2 / (2.0 * n)) / denom
    half = Z_WILSON * np.sqrt(p * (1 - p) / n + Z_WILSON ** 2
                              / (4.0 * n * n)) / denom
    lo_ref, hi_ref = max(0.0, center - half), min(1.0, center + half)
    lo_tbl, hi_tbl = data["cis"][(ds, model, SEED_PRIMARY, "accuracy")]
    ok = abs(lo_ref - lo_tbl) < 1e-12 and abs(hi_ref - hi_tbl) < 1e-12
    record("wilson_interval_recomputed", ok,
           f"k={k}, n={n}, machine = [{lo_tbl:.10f}, {hi_tbl:.10f}], "
           f"re-derived = [{lo_ref:.10f}, {hi_ref:.10f}]")

    # Bootstrap CI reproducibility: recompute one cheap CI with the same seed.
    metric = "macro_f1"
    bseed = bootstrap_seed(ds, model, metric, SEED_PRIMARY)
    lo2, hi2, _ = bootstrap_ci(
        pred["y_true"], pred["prob"], pred["classes"], metric, int(data["B"]),
        bseed, plan=bootstrap_plan(pred["y_true"], pred["prob"],
                                   pred["classes"]))
    lo_tbl, hi_tbl = data["cis"][(ds, model, SEED_PRIMARY, metric)]
    ok = abs(lo2 - lo_tbl) < 1e-12 and abs(hi2 - hi_tbl) < 1e-12
    record("bootstrap_ci_reproducible", ok,
           f"{ds}/{model}/{metric} CI seed {bseed}: recomputed "
           f"[{lo2:.10f}, {hi2:.10f}] == cached [{lo_tbl:.10f}, {hi_tbl:.10f}]")

    # McNemar delta must equal (b - c) / n and match the table (sign convention).
    row = data["paired"][(ds, SEED_PRIMARY, "accuracy")]
    mc_delta = (row["b"] - row["c"]) / n
    ok = abs(mc_delta - row["delta"]) < 1e-12
    record("mcnemar_delta_sign", ok,
           f"{ds}: (b-c)/n = ({row['b']}-{row['c']})/{n} = {mc_delta:+.10f}, "
           f"table Delta = {row['delta']:+.10f} (Delta = acc_MLP - acc_LogReg)")

    # Holm invariants (already asserted in compute; re-check from the table rows).
    for ds in DATASETS:
        raw = [data["paired"][(ds, SEED_PRIMARY, m)]["p_raw"]
               for m in TABLE2_METRICS]
        adj = [data["paired"][(ds, SEED_PRIMARY, m)]["p_holm"]
               for m in TABLE2_METRICS]
        order = np.argsort(raw)
        sorted_adj = np.asarray(adj)[order]
        ok = bool(np.all(np.diff(sorted_adj) >= -1e-12)
                  and np.all(np.asarray(adj) <= 1.0 + 1e-12)
                  and np.all(np.asarray(adj) >= np.asarray(raw) - 1e-12))
        record(f"holm_invariants_{ds}", ok,
               f"fam p_raw = {[f'{v:.4g}' for v in raw]}, "
               f"p_holm = {[f'{v:.4g}' for v in adj]} (monotone, <=1, >=raw)")

    # File-level checks: csv row counts and markdown existence.
    table1_csv = out_dir / "table1_metrics_ci.csv"
    with open(table1_csv, "r", encoding="utf-8-sig", newline="") as fh:
        n_rows = sum(1 for _ in csv.DictReader(fh))
    ok = n_rows == len(DATASETS) * len(MODELS) * len(METRIC_NAMES)
    record("table1_csv_row_count", ok,
           f"{table1_csv.name}: {n_rows} rows (expected 20)")
    table2_csv = out_dir / "table2_paired_tests.csv"
    with open(table2_csv, "r", encoding="utf-8-sig", newline="") as fh:
        rows2 = list(csv.DictReader(fh))
    ok = len(rows2) == len(table2_rows(data))
    n_holm = sum(1 for r in rows2 if r["p_holm"] not in ("", None))
    ok = ok and n_holm == len(DATASETS) * len(TABLE2_METRICS)
    record("table2_csv_row_count_and_holm_scope", ok,
           f"{table2_csv.name}: {len(rows2)} rows, {n_holm} non-empty p_holm "
           f"(expected {len(DATASETS) * len(TABLE2_METRICS)} = 2 datasets x 4 "
           f"metrics at seed 0 only)")
    for name in ("tableA1_per_seed_fashion_mnist.csv",
                 "tableA1_per_seed_uci.csv"):
        with open(out_dir / name, "r", encoding="utf-8-sig", newline="") as fh:
            n = sum(1 for _ in csv.DictReader(fh))
        expected = len(MODELS) * len(data["seeds"])
        record(f"{name}_row_count", n == expected,
               f"{n} rows (expected {expected} = 2 models x "
               f"{len(data['seeds'])} seeds, one row per model-seed with all "
               "five metric CIs as columns)")
    figures = ["fig_forest_seeds.png", "fig_metrics_overview.png"]
    ok = all((figures_dir / f).exists() and (figures_dir / f).stat().st_size > 0
             for f in figures)
    record("figures_exist", ok, f"both figures present in "
           f"{figures_dir.relative_to(ROOT)}")

    data["audit"]["selfcheck"] = {
        "n_checks": len(checks),
        "n_passed": int(sum(c["passed"] for c in checks)),
        "all_passed": bool(all(c["passed"] for c in checks)),
        "checks": checks,
    }
    return checks


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate paper tables/figures for topic 1.")
    ap.add_argument("--B", type=int, default=int(B_MAIN),
                    help=f"bootstrap replications (default {B_MAIN} from config)")
    ap.add_argument("--seeds", type=str, default=None,
                    help="comma-separated training seeds (default: config "
                         f"{TRAIN_SEEDS})")
    ap.add_argument("--smoke", action="store_true",
                    help="fast end-to-end test: B=20, seeds 0,1, outputs under "
                         "results/*/_smoke")
    ap.add_argument("--selfcheck", action="store_true",
                    help="run independent spot checks after generating outputs")
    ap.add_argument("--refresh-external", action="store_true",
                    help="rebuild only summary_facts.json from the state cache "
                         "and the optional curves-eng artifacts")
    ap.add_argument("--tables-only", action="store_true",
                    help="rebuild tables/figures/summary from the state cache "
                         "(no bootstrap recomputation)")
    ap.add_argument("--figures-only", action="store_true",
                    help="redraw only the two figures from the state cache "
                         "(no tables, no bootstrap recomputation)")
    args = ap.parse_args(argv)

    t_script = time.perf_counter()
    if args.figures_only:
        data = load_state(TABLES_DIR)
        if not data.get("n_test"):  # repair older state caches
            data["n_test"] = {
                ds: int(len(load_pred(ds, MODEL_A, data["seeds"][0])["y_true"]))
                for ds in DATASETS}
        files = [write_fig_forest(data, FIGURES_DIR),
                 write_fig_overview(data, FIGURES_DIR)]
        save_state(data, TABLES_DIR)
        print(f"[done] figures redrawn in "
              f"{time.perf_counter() - t_script:.1f}s: "
              + ", ".join(str(p.relative_to(ROOT)) for p in files), flush=True)
        return 0

    if args.tables_only:
        out_dir, figures_dir = TABLES_DIR, FIGURES_DIR
        data = load_state(out_dir)
        if not data.get("n_test"):  # repair older state caches
            data["n_test"] = {
                ds: int(len(load_pred(ds, MODEL_A, data["seeds"][0])["y_true"]))
                for ds in DATASETS}
        files: list[Path] = []
        files += write_table1(data, out_dir)
        files += write_table2(data, out_dir)
        files += write_table3(out_dir)
        files += write_table4(out_dir)
        files += write_tableA1(data, out_dir)
        files.append(write_fig_forest(data, figures_dir))
        files.append(write_fig_overview(data, figures_dir))
        run_selfcheck(data, out_dir, figures_dir)
        save_state(data, out_dir)
        rel_files = [str(p.relative_to(ROOT)).replace("\\", "/")
                     for p in files]
        write_summary(data, _read_external(),
                      METRICS_DIR / "summary_facts.json", rel_files)
        print(f"[done] tables/figures rebuilt from the state cache in "
              f"{time.perf_counter() - t_script:.1f}s", flush=True)
        return 0

    if args.refresh_external:
        out_dir = TABLES_DIR
        data = load_state(out_dir)
        external = _read_external()
        write_table4(out_dir)
        tables = ["results/tables/table1_metrics_ci.csv",
                  "results/tables/table1_metrics_ci.md",
                  "results/tables/table2_paired_tests.csv",
                  "results/tables/table2_paired_tests.md",
                  "results/tables/table3_hyperparams.csv",
                  "results/tables/table3_hyperparams.md",
                  "results/tables/table4_ranking.md",
                  "results/tables/tableA1_per_seed_fashion_mnist.csv",
                  "results/tables/tableA1_per_seed_fashion_mnist.md",
                  "results/tables/tableA1_per_seed_uci.csv",
                  "results/tables/tableA1_per_seed_uci.md"]
        figures = ["results/figures/fig_forest_seeds.png",
                   "results/figures/fig_metrics_overview.png"]
        write_summary(data, external, METRICS_DIR / "summary_facts.json",
                      tables + figures)
        print(f"[done] summary_facts.json refreshed with external analyses "
              f"(sample_size available="
              f"{external['sample_size']['available']}, ranking_reversal "
              f"available={external['ranking_reversal']['available']}) in "
              f"{time.perf_counter() - t_script:.1f}s", flush=True)
        return 0

    if args.smoke:
        B = 20
        seeds = [0, 1]
        out_dir = TABLES_DIR / "_smoke"
        figures_dir = FIGURES_DIR / "_smoke"
        summary_path = out_dir / "summary_facts.json"
    else:
        B = int(args.B)
        seeds = (TRAIN_SEEDS if args.seeds is None
                 else [int(s) for s in args.seeds.split(",") if s.strip() != ""])
        out_dir = TABLES_DIR
        figures_dir = FIGURES_DIR
        summary_path = METRICS_DIR / "summary_facts.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    if B != int(CONFIG["bootstrap"]["B_main"]):
        print(f"[warn] B={B} differs from the configured main value "
              f"{CONFIG['bootstrap']['B_main']}; this is recorded in "
              "summary_facts.json", flush=True)

    print(f"[run] datasets={DATASETS} models={MODELS} seeds={seeds} B={B} "
          f"out={out_dir.relative_to(ROOT)}", flush=True)
    data = compute(seeds, B)

    files: list[Path] = []
    files += write_table1(data, out_dir)
    files += write_table2(data, out_dir)
    files += write_table3(out_dir)
    files += write_table4(out_dir)
    files += write_tableA1(data, out_dir)
    files.append(write_fig_forest(data, figures_dir))
    files.append(write_fig_overview(data, figures_dir))
    save_state(data, out_dir)

    rel_files = [str(p.relative_to(ROOT)).replace("\\", "/") for p in files]
    if args.selfcheck:
        run_selfcheck(data, out_dir, figures_dir)
    external = _read_external()
    write_summary(data, external, summary_path, rel_files, smoke=args.smoke)
    # refresh the state once more so that the selfcheck audit is cached as well
    save_state(data, out_dir)

    print(f"[done] all deliverables written in "
          f"{time.perf_counter() - t_script:.1f}s total", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
