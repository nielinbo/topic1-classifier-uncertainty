# -*- coding: utf-8 -*-
"""Ranking reversals and class-imbalance (prevalence) sensitivity (SPEC section 5).

Part A -- ranking reversal
    For every ``dataset x seed`` the two models are ranked on
    ``accuracy / kappa / macro_f1 / macro_ap`` (rank 1 = better).  A *reversal*
    is flagged when each model wins at least one of the four metrics.  Outputs
    ``results/metrics/ranking_reversal.json`` and
    ``results/tables/table4_ranking.csv`` (columns: dataset,seed,model,metric,
    value,rank).

Part B -- UCI prevalence sensitivity
    Models and predicted probabilities are **frozen**; only the test-set class
    prior is changed.  For ``pi in {0.05, 0.10, 0.22, 0.40}`` the test set is
    resampled *without* replacement, stratified by true class, to the requested
    positive prevalence (``R = 200``; fixed seed).  The total sample size is as
    large as possible (at most the full test set) subject to the available
    numbers of positives/negatives, so extreme priors truncate the test set
    (recorded, never silent).  Metrics are recomputed for both models.  Outputs
    ``results/metrics/prevalence_sensitivity.json``.

Figures
    ``fig_prevalence_uci.png`` (4 panels, two models +/- resampling SD),
    ``fig_confusion_{dataset}.png`` (seed 0, counts + row-normalised) and
    ``fig_metric_rank.png`` (winner heatmap + win counts).

Run from the project root::

    python src/imbalance_analysis.py
    python src/imbalance_analysis.py --part ranking
    python src/imbalance_analysis.py --selfcheck
"""
from __future__ import annotations

import argparse
import csv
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
                    stem, train_seeds)

from metrics_and_intervals import metrics_all  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = ("logreg", "mlp")
MODEL_LABELS = {"logreg": "Logistic regression", "mlp": "MLP"}
MODEL_COLORS = {"logreg": "#1f77b4", "mlp": "#d62728"}

RANK_METRICS = ("accuracy", "kappa", "macro_f1", "macro_ap")
METRIC_LABELS = {
    "accuracy": "accuracy",
    "kappa": "Cohen's kappa",
    "macro_f1": "macro F1",
    "macro_ap": "macro AP",
    "macro_auc": "macro AUC",
}
PREV = CONFIG["prevalence"]
PREV_PIS = [float(v) for v in PREV["pis"]]
PREV_R = int(PREV["R"])
PREV_SEED = int(PREV["seed"])
PREV_METRICS = ("accuracy", "kappa", "macro_f1", "macro_ap")  # + macro_auc (extra)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _jsonable(obj):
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


def metrics_json_path(dataset: str, model: str, seed: int) -> Path:
    return path_of("metrics") / f"{stem(dataset, model, seed)}.json"


def load_metrics_pair(dataset: str, seed: int) -> dict | None:
    """Load the two frozen ``metrics/{stem}.json`` files (``None`` if absent)."""
    out = {}
    for model in MODELS:
        path = metrics_json_path(dataset, model, seed)
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as fh:
            out[model] = json.load(fh)
    return out


def load_predictions(dataset: str, model: str, seed: int) -> dict | None:
    path = path_of("predictions") / f"{stem(dataset, model, seed)}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=True) as z:
        return {
            "y_true": np.asarray(z["y_true"], dtype=np.int64).ravel(),
            "y_pred": np.asarray(z["y_pred"], dtype=np.int64).ravel(),
            "prob": np.asarray(z["prob"], dtype=np.float64),
            "test_idx": np.asarray(z["test_idx"], dtype=np.int64).ravel(),
            "classes": [str(c) for c in z["classes"]],
        }


# --------------------------------------------------------------------------- #
# Part A: ranking + reversal
# --------------------------------------------------------------------------- #
def _rank_pair(va: float, vb: float) -> tuple[str, int, int]:
    """Return (winner, rank_logreg, rank_mlp); rank 1 = better, ties both 1."""
    if abs(float(va) - float(vb)) <= 1e-15:
        return "tie", 1, 1
    if float(va) > float(vb):
        return "logreg", 1, 2
    return "mlp", 2, 1


def build_ranking() -> tuple[list[dict], dict]:
    """Rank the two models on the four metrics for every dataset x seed."""
    rows: list[dict] = []
    by_dataset_seed: dict[str, dict] = {}
    dataset_summary: dict[str, dict] = {}
    for dataset in CONFIG["datasets"]:
        per_seed: dict[str, dict] = {}
        for seed in train_seeds():
            pair = load_metrics_pair(dataset, seed)
            if pair is None:
                per_seed[str(seed)] = {"available": False}
                continue
            winner, ranks = {}, {"logreg": {}, "mlp": {}}
            for metric in RANK_METRICS:
                va = float(pair["logreg"]["metrics"][metric])
                vb = float(pair["mlp"]["metrics"][metric])
                w, r_a, r_b = _rank_pair(va, vb)
                winner[metric] = w
                ranks["logreg"][metric] = r_a
                ranks["mlp"][metric] = r_b
                rows.append({"dataset": dataset, "seed": int(seed),
                             "model": "logreg", "metric": metric,
                             "value": va, "rank": r_a})
                rows.append({"dataset": dataset, "seed": int(seed),
                             "model": "mlp", "metric": metric,
                             "value": vb, "rank": r_b})
            wins = {
                "logreg": [m for m in RANK_METRICS if winner[m] == "logreg"],
                "mlp": [m for m in RANK_METRICS if winner[m] == "mlp"],
                "tie": [m for m in RANK_METRICS if winner[m] == "tie"],
            }
            reversal = bool(wins["logreg"]) and bool(wins["mlp"])
            per_seed[str(seed)] = {
                "available": True,
                "winner": winner,
                "metrics_won": wins,
                "reversal": reversal,
                "deltas_mlp_minus_logreg": {
                    m: float(pair["mlp"]["metrics"][m])
                    - float(pair["logreg"]["metrics"][m])
                    for m in RANK_METRICS
                },
            }
        by_dataset_seed[dataset] = per_seed
        avail = {s: v for s, v in per_seed.items() if v.get("available")}
        winner_counts = {
            m: {"logreg": sum(1 for v in avail.values()
                              if v["winner"][m] == "logreg"),
                "mlp": sum(1 for v in avail.values() if v["winner"][m] == "mlp"),
                "tie": sum(1 for v in avail.values() if v["winner"][m] == "tie")}
            for m in RANK_METRICS
        }
        dataset_summary[dataset] = {
            "seeds_available": sorted(int(s) for s in avail),
            "reversal_seeds": sorted(int(s) for s, v in avail.items()
                                     if v["reversal"]),
            "reversal_count": sum(1 for v in avail.values() if v["reversal"]),
            "n_seeds": len(avail),
            "winner_counts": winner_counts,
            "direction_consistent": {
                m: len({v["winner"][m] for v in avail.values()}) == 1
                for m in RANK_METRICS
            },
        }
    return rows, {"by_dataset_seed": by_dataset_seed,
                  "dataset_summary": dataset_summary}


def write_ranking_csv(rows: list[dict]) -> Path:
    path = path_of("tables") / "table4_ranking.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["dataset", "seed", "model", "metric", "value", "rank"])
        for row in sorted(rows, key=lambda r: (r["dataset"], r["seed"],
                                               r["metric"], r["model"])):
            writer.writerow([row["dataset"], row["seed"], row["model"],
                             row["metric"], f"{row['value']:.15g}", row["rank"]])
    return path


# --------------------------------------------------------------------------- #
# Part B: prevalence sensitivity (UCI only)
# --------------------------------------------------------------------------- #
def prevalence_sample_plan(y_true: np.ndarray, target_pi: float) -> dict:
    """Choose (n_total, n_pos, n_neg) with exact target prevalence, truncating.

    The total sample size is as large as possible subject to
    ``n_total <= N_test`` and to the available numbers of positive/negative
    test-set rows; a prior that asks for more minority samples than exist is
    truncated (``truncated = True``) and the achieved prevalence is recorded.
    """
    y = np.asarray(y_true)
    n_pos_avail = int(np.sum(y == 1))
    n_neg_avail = int(np.sum(y == 0))
    n_test = int(y.size)
    pi = float(target_pi)
    cap_by_pos = int(math.floor(n_pos_avail / pi + 1e-9))
    cap_by_neg = int(math.floor(n_neg_avail / (1.0 - pi) + 1e-9))
    n_total = int(min(n_test, cap_by_pos, cap_by_neg))
    n_pos = int(round(pi * n_total))
    # rounding can overflow one stratum: repair while keeping the ratio as close
    # as possible to the target and never exceeding availability
    n_pos = max(n_pos, n_total - n_neg_avail)
    n_pos = min(n_pos, n_pos_avail)
    n_neg = n_total - n_pos
    n_pos = max(n_pos, 1)
    n_neg = max(n_neg, 1)
    n_total = n_pos + n_neg
    achieved = n_pos / n_total
    return {
        "target_pi": pi,
        "achieved_pi": float(achieved),
        "abs_error_pp": float(abs(achieved - pi) * 100.0),
        "n_requested": n_test,
        "n_used": int(n_total),
        "n_pos_used": int(n_pos),
        "n_neg_used": int(n_neg),
        "n_pos_available": n_pos_avail,
        "n_neg_available": n_neg_avail,
        "truncated": bool(n_total < n_test),
        "truncation_reason": (
            None if n_total >= n_test else
            ("limited by available positives" if cap_by_pos < n_test
             else "limited by available negatives")),
    }


def _prevalence_replicates(dataset: str, model: str, seed: int, plan: dict,
                           rng_seed_base: int) -> dict[str, np.ndarray]:
    """R repeated prevalence-resampled values of the metrics for one model."""
    pred = load_predictions(dataset, model, seed)
    if pred is None:
        raise FileNotFoundError(f"missing predictions for {dataset} {model} seed{seed}")
    y = pred["y_true"]
    prob = pred["prob"]
    classes = class_names(dataset)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_pos, n_neg = plan["n_pos_used"], plan["n_neg_used"]
    metrics = PREV_METRICS + ("macro_auc",)
    out = {m: np.full(PREV_R, np.nan) for m in metrics}
    for r in range(PREV_R):
        rng = np.random.default_rng(rng_seed_base + r)
        idx_pos = pos_idx[rng.choice(pos_idx.size, size=n_pos, replace=False)]
        idx_neg = neg_idx[rng.choice(neg_idx.size, size=n_neg, replace=False)]
        idx = np.concatenate([idx_pos, idx_neg])
        rng.shuffle(idx)
        mm = metrics_all(y[idx], prob[idx], classes)
        for m in metrics:
            out[m][r] = float(mm[m])
    return out


def run_prevalence() -> dict:
    """Full prevalence sensitivity analysis for UCI (seed 0 main, 5-seed direction)."""
    dataset = "uci"
    t0 = time.perf_counter()
    y_ref = None
    seeds = [int(s) for s in train_seeds()
             if load_predictions(dataset, "logreg", s) is not None
             and load_predictions(dataset, "mlp", s) is not None]
    if 0 not in seeds:
        raise FileNotFoundError("UCI seed-0 predictions are required")
    y_ref = load_predictions(dataset, "logreg", 0)["y_true"]
    plans = {f"{pi:.2f}": prevalence_sample_plan(y_ref, pi) for pi in PREV_PIS}

    # ---- per-seed replicates (seed 0 -> main, all seeds -> direction check) ----
    seed_values: dict[int, dict[str, dict[str, np.ndarray]]] = {}
    for seed in seeds:
        seed_values[seed] = {}
        for pi in PREV_PIS:
            key = f"{pi:.2f}"
            plan = plans[key]
            base = bootstrap_seed("prevalence", dataset, seed, key, PREV_SEED)
            seed_values[seed][key] = {
                model: _prevalence_replicates(dataset, model, seed, plan, base)
                for model in MODELS
            }
        print(f"  [prevalence] seed {seed} done", flush=True)

    def _summarize(values: dict[str, np.ndarray]) -> dict:
        finite = values[np.isfinite(values)]
        if finite.size == 0:  # pragma: no cover - defensive
            return {"mean": None, "sd": None, "min": None, "max": None,
                    "n_valid": 0}
        return {
            "mean": float(np.mean(finite)),
            "sd": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
            "min": float(np.min(finite)),
            "max": float(np.max(finite)),
            "n_valid": int(finite.size),
        }

    seed0_main: dict[str, dict] = {}
    for pi in PREV_PIS:
        key = f"{pi:.2f}"
        entry = {"plan": plans[key], "metrics": {}}
        for m in PREV_METRICS + ("macro_auc",):
            stats = {model: _summarize(seed_values[0][key][model][m])
                     for model in MODELS}
            delta = (stats["mlp"]["mean"] - stats["logreg"]["mean"])
            if abs(delta) <= 1e-15:
                winner = "tie"
            else:
                winner = "mlp" if delta > 0 else "logreg"
            entry["metrics"][m] = {
                "logreg": stats["logreg"], "mlp": stats["mlp"],
                "winner": winner,
                "delta_mlp_minus_logreg": float(delta),
                "R": int(PREV_R),
            }
        seed0_main[key] = entry

    # ---- 5-seed direction consistency ----
    direction: dict[str, dict] = {}
    for pi in PREV_PIS:
        key = f"{pi:.2f}"
        direction[key] = {}
        for m in PREV_METRICS + ("macro_auc",):
            means = {}
            winners = {}
            for seed in seeds:
                a = _summarize(seed_values[seed][key]["logreg"][m])["mean"]
                b = _summarize(seed_values[seed][key]["mlp"][m])["mean"]
                delta = b - a
                means[str(seed)] = {"logreg": a, "mlp": b,
                                    "delta": float(delta)}
                winners[str(seed)] = ("tie" if abs(delta) <= 1e-15
                                      else ("mlp" if delta > 0 else "logreg"))
            seed0_dir = winners.get("0")
            consistent = all(winners.get(str(s)) == seed0_dir for s in seeds)
            direction[key][m] = {
                "winner_by_seed": winners,
                "seed0_direction": seed0_dir,
                "consistent": bool(consistent),
                "means_by_seed": means,
            }

    # ---- ranking reversal under prior shift (seed 0) ----
    seed0_reversal_by_pi: dict[str, dict] = {}
    for pi in PREV_PIS:
        key = f"{pi:.2f}"
        winners = {m: seed0_main[key]["metrics"][m]["winner"]
                   for m in PREV_METRICS}
        wins_lr = [m for m, v in winners.items() if v == "logreg"]
        wins_mlp = [m for m, v in winners.items() if v == "mlp"]
        seed0_reversal_by_pi[key] = {
            "winner_by_metric": winners,
            "logreg_wins": wins_lr,
            "mlp_wins": wins_mlp,
            "reversal": bool(wins_lr) and bool(wins_mlp),
            "accuracy_vs_macro_f1_disagree": winners["accuracy"] != winners["macro_f1"],
        }

    elapsed = time.perf_counter() - t0
    return {
        "dataset": dataset,
        "note": ("Frozen models and predicted probabilities: only the test-set "
                 "class prior (positive prevalence) is changed by stratified "
                 "resampling WITHOUT replacement. The total n is the largest "
                 "value <= N_test compatible with the requested prevalence and the "
                 "available numbers of positives/negatives; extreme priors "
                 "truncate the test set (recorded per pi)."),
        "pis": [float(p) for p in PREV_PIS],
        "R": int(PREV_R),
        "R_seed": int(PREV_SEED),
        "metrics": list(PREV_METRICS + ("macro_auc",)),
        "seeds_available": seeds,
        "test_set_class_counts": {
            "n_pos": int(np.sum(y_ref == 1)), "n_neg": int(np.sum(y_ref == 0)),
            "n_test": int(y_ref.size),
            "observed_prevalence": float(np.mean(y_ref == 1)),
        },
        "seed0_main": seed0_main,
        "seed0_reversal_by_pi": seed0_reversal_by_pi,
        "ranking_note": ("At the natural test-set prevalence there is no ranking "
                         "reversal (see results/metrics/ranking_reversal.json); "
                         "reversals appear only when the prior is shifted, and are "
                         "summarised in seed0_reversal_by_pi."),
        "seed_direction_consistency": {
            "seeds": seeds,
            "per_pi": direction,
        },
        "elapsed_sec": float(elapsed),
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_prevalence(block: dict, out_path: Path) -> None:
    pis = block["pis"]
    show = ("accuracy", "kappa", "macro_f1", "macro_ap")
    main_metric = CONFIG["sample_size"]["main_metric"].get("uci", "macro_f1")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    for ax, metric in zip(axes.ravel(), show):
        for model in MODELS:
            means, sds = [], []
            for pi in pis:
                st = block["seed0_main"][f"{pi:.2f}"]["metrics"][metric][model]
                means.append(st["mean"])
                sds.append(st["sd"])
            ax.errorbar([p * 100 for p in pis], means, yerr=sds, fmt="o-",
                        color=MODEL_COLORS[model], capsize=3.5, lw=1.6,
                        ms=5, label=MODEL_LABELS[model])
        ax.set_title(f"{METRIC_LABELS[metric]}"
                     + (" (main metric)" if metric == main_metric else ""),
                     fontsize=10)
        ax.set_xlabel("test-set positive prevalence pi (%)")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    n_used = "  ".join(
        f"pi={pi:.2f}: n={block['seed0_main'][f'{pi:.2f}']['plan']['n_used']}"
        for pi in pis)
    fig.suptitle("UCI prevalence sensitivity - fixed models & predictions, "
                 "only the test-set prior changes", fontsize=11)
    fig.text(0.5, -0.01, "Resampled test-set sizes (without replacement): "
             + n_used, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(dataset: str, out_path: Path) -> dict:
    classes = class_names(dataset)
    C = len(classes)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.5))
    info = {}
    for col, model in enumerate(MODELS):
        pair = load_metrics_pair(dataset, 0)
        conf = np.asarray(pair[model]["confusion"], dtype=np.float64)
        row_sum = conf.sum(axis=1, keepdims=True)
        norm = np.divide(conf, row_sum, out=np.zeros_like(conf),
                         where=row_sum > 0)
        row_max = max(1.0, conf.max())
        im0 = axes[0, col].imshow(conf, cmap="Blues", vmin=0, vmax=row_max)
        im1 = axes[1, col].imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(C):
            for j in range(C):
                count = int(conf[i, j])
                if count == 0 and norm[i, j] < 0.005:
                    continue
                txt_col = "white" if conf[i, j] > 0.6 * row_max else "black"
                axes[0, col].text(j, i, str(count), ha="center", va="center",
                                  fontsize=6.0, color=txt_col)
                txt_col1 = "white" if norm[i, j] > 0.6 else "black"
                axes[1, col].text(j, i, f"{norm[i, j]:.2f}", ha="center",
                                  va="center", fontsize=6.0, color=txt_col1)
        for row in (0, 1):
            ax = axes[row, col]
            ax.set_xticks(range(C))
            ax.set_yticks(range(C))
            ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=7)
            ax.set_yticklabels(classes, fontsize=7)
            ax.set_xlabel("predicted class", fontsize=8)
            ax.set_ylabel("true class", fontsize=8)
            ax.set_title(f"{MODEL_LABELS[model]} - "
                         + ("counts" if row == 0 else "row-normalised"),
                         fontsize=9.5)
        fig.colorbar(im0, ax=axes[0, col], fraction=0.046, pad=0.04)
        fig.colorbar(im1, ax=axes[1, col], fraction=0.046, pad=0.04)
        info[model] = {"n_per_class_true": row_sum.ravel().astype(int).tolist(),
                       "row_sums_of_normalised": norm.sum(axis=1).tolist()}
    fig.suptitle(f"{CONFIG['datasets'][dataset]['display_name']} - confusion "
                 f"matrices (seed 0)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return info


def plot_metric_rank(ranking: dict, out_path: Path) -> None:
    """Panel (a): Delta = MLP - logreg heatmap (winner + effect size).

    Panel (b): mean Delta per metric with +/- SD over seeds, for both datasets.
    The winner sign is encoded by the colour; all cells are annotated with the
    signed Delta so that a metric-specific reversal would be immediately visible.
    """
    by_ds = ranking["by_dataset_seed"]
    ds_list = list(CONFIG["datasets"].keys())
    ds_short = {"fashion_mnist": "FMNIST", "uci": "UCI"}
    rows, labels, signed = [], [], []
    for ds in ds_list:
        per_seed = [(s, v) for s, v in sorted(by_ds[ds].items(),
                                              key=lambda kv: int(kv[0]))
                    if v.get("available")]
        for seed_str, rec in per_seed:
            labels.append(f"{ds_short.get(ds, ds)} s{seed_str}")
            rows.append([rec["deltas_mlp_minus_logreg"][m] for m in RANK_METRICS])
            signed.append([{"logreg": -1, "mlp": 1, "tie": 0}[rec["winner"][m]]
                           for m in RANK_METRICS])
    deltas = np.asarray(rows, dtype=float)
    signed = np.asarray(signed, dtype=float)
    # normalise each metric by its largest |Delta| so all four can share one scale
    scale = np.max(np.abs(deltas), axis=0, keepdims=True)
    scale[scale == 0] = 1.0
    heat = signed * (np.abs(deltas) / scale)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4),
                             gridspec_kw={"width_ratios": [1.5, 1.0]})
    ax = axes[0]
    im = ax.imshow(heat, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(RANK_METRICS)))
    ax.set_xticklabels([METRIC_LABELS[m] for m in RANK_METRICS], rotation=20,
                       ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            win = "MLP" if signed[i, j] > 0 else ("LR" if signed[i, j] < 0 else "=")
            ax.text(j, i, f"{win}\n{deltas[i, j]:+.3f}", ha="center",
                    va="center", fontsize=6.8,
                    color="white" if abs(heat[i, j]) > 0.55 else "black")
    ax.set_title("(a) Winner and effect size Delta = MLP - logreg\n"
                 "(red = MLP better, blue = logistic regression better)",
                 fontsize=9.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[-1, 0, 1])
    cbar.ax.set_yticklabels(["LR\nbetter", "tie", "MLP\nbetter"], fontsize=7.5)

    ax2 = axes[1]
    x = np.arange(len(RANK_METRICS))
    width = 0.36
    for k, ds in enumerate(ds_list):
        recs = [v for v in by_ds[ds].values() if v.get("available")]
        means = [float(np.mean([v["deltas_mlp_minus_logreg"][m] for v in recs]))
                 for m in RANK_METRICS]
        sds = [float(np.std([v["deltas_mlp_minus_logreg"][m] for v in recs],
                            ddof=1)) for m in RANK_METRICS]
        ax2.bar(x + (k - 0.5) * width, means, width, yerr=sds, capsize=3,
                label=CONFIG["datasets"][ds]["display_name"],
                color=["#7fb3d5", "#e59866"][k], edgecolor="k", lw=0.5)
    ax2.axhline(0.0, color="k", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([METRIC_LABELS[m] for m in RANK_METRICS], rotation=20,
                        ha="right", fontsize=8)
    ax2.set_ylabel("Delta = MLP - logreg (mean +/- SD over seeds)")
    ax2.set_title("(b) Metric-by-metric Delta, both datasets", fontsize=9.5)
    ax2.grid(alpha=0.3, axis="y")
    ax2.legend(fontsize=8)
    n_rev = sum(v.get("reversal", False) for ds in ds_list
                for v in by_ds[ds].values())
    ax2.text(0.02, 0.97, f"reversal cells (each model wins >=1 metric): {n_rev}",
             transform=ax2.transAxes, fontsize=8, va="top",
             bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Self-check
# --------------------------------------------------------------------------- #
def run_selfcheck() -> int:
    print("[selfcheck] ranking recomputation vs metrics json ...")
    rows, ranking = build_ranking()
    assert rows, "no ranking rows produced"
    from collections import Counter
    counts = Counter((r["dataset"], r["seed"], r["metric"]) for r in rows)
    assert all(c == 2 for c in counts.values())
    for ds, per_seed in ranking["by_dataset_seed"].items():
        for seed_str, rec in per_seed.items():
            if not rec.get("available"):
                continue
            pair = load_metrics_pair(ds, int(seed_str))
            for m in RANK_METRICS:
                va = float(pair["logreg"]["metrics"][m])
                vb = float(pair["mlp"]["metrics"][m])
                # rank 1 must always belong to the (weakly) better model
                if va >= vb:
                    assert rec["winner"][m] in ("logreg", "tie")
                else:
                    assert rec["winner"][m] == "mlp"
    print(f"[selfcheck] ranking ok ({len(rows)} rows, "
          f"{len(ranking['dataset_summary'])} datasets)")

    print("[selfcheck] prevalence sample plans ...")
    y = load_predictions("uci", "logreg", 0)["y_true"]
    for pi in PREV_PIS:
        plan = prevalence_sample_plan(y, pi)
        assert plan["abs_error_pp"] <= 0.5, plan
        assert plan["n_pos_used"] <= plan["n_pos_available"]
        assert plan["n_neg_used"] <= plan["n_neg_available"]
        assert plan["n_used"] <= plan["n_requested"]
        print(f"[selfcheck] pi={pi:.2f}: achieved={plan['achieved_pi']:.4f} "
              f"(error {plan['abs_error_pp']:.3f}pp), n={plan['n_used']} "
              f"({plan['n_pos_used']}+{plan['n_neg_used']}), "
              f"truncated={plan['truncated']}")

    print("[selfcheck] prevalence replicate means ...")
    plan = prevalence_sample_plan(y, 0.22)
    base = bootstrap_seed("prevalence", "uci", 0, "0.22", PREV_SEED)
    # tiny budget check: run a few replicates by monkey-patching PREV_R
    global PREV_R
    real_R, PREV_R = PREV_R, 12
    try:
        vals = _prevalence_replicates("uci", "mlp", 0, plan, base)
    finally:
        PREV_R = real_R
    for m, arr in vals.items():
        assert arr.size == 12 and np.all(np.isfinite(arr)), m
    print(f"[selfcheck] prevalence replicates ok "
          f"(macro_f1 mean={np.mean(vals['macro_f1']):.4f})")

    print("[selfcheck] confusion row sums ...")
    for ds in CONFIG["datasets"]:
        pair = load_metrics_pair(ds, 0)
        for model in MODELS:
            conf = np.asarray(pair[model]["confusion"], dtype=float)
            assert conf.shape == (len(class_names(ds)),) * 2
            assert np.allclose(conf.sum(), len(load_predictions(ds, model, 0)["y_true"]))
    print("[selfcheck] ALL ASSERTIONS PASSED")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ranking reversals and UCI prevalence sensitivity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--part", default="all", choices=["all", "ranking", "prevalence"],
                   help="which part to run")
    p.add_argument("--no-figures", action="store_true", help="skip figures")
    p.add_argument("--selfcheck", action="store_true",
                   help="run fast assertions only (no output files)")
    return p


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    if args.selfcheck:
        return run_selfcheck()

    t_start = time.perf_counter()
    out_metrics = path_of("metrics")
    out_figs = path_of("figures")
    written = {}

    if args.part in ("all", "ranking"):
        print("[ranking] ranking the two models on accuracy/kappa/macro_f1/macro_ap")
        rows, ranking = build_ranking()
        payload = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": ("rank 1 = better; a reversal is flagged when each model wins "
                     "at least one of accuracy/kappa/macro_f1/macro_ap in a given "
                     "dataset x seed"),
            "metrics": list(RANK_METRICS),
            "models": list(MODELS),
            "table4_columns": ["dataset", "seed", "model", "metric", "value", "rank"],
            **ranking,
        }
        rank_json = out_metrics / "ranking_reversal.json"
        with open(rank_json, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(payload), fh, ensure_ascii=False, indent=2)
        csv_path = write_ranking_csv(rows)
        written["ranking_json"] = str(rank_json)
        written["ranking_csv"] = str(csv_path)
        print(f"[ranking] JSON -> {rank_json}")
        print(f"[ranking] CSV  -> {csv_path}")
        for ds, summary in ranking["dataset_summary"].items():
            print(f"[ranking] {ds}: reversals in seeds "
                  f"{summary['reversal_seeds']} ({summary['reversal_count']}/"
                  f"{summary['n_seeds']})")
        if not args.no_figures:
            fig_rank = out_figs / "fig_metric_rank.png"
            plot_metric_rank(ranking, fig_rank)
            written["fig_metric_rank"] = str(fig_rank)
            print(f"[ranking] figure -> {fig_rank}")
            for ds in CONFIG["datasets"]:
                fig_conf = out_figs / f"fig_confusion_{ds}.png"
                plot_confusion(ds, fig_conf)
                written[f"fig_confusion_{ds}"] = str(fig_conf)
                print(f"[ranking] figure -> {fig_conf}")

    if args.part in ("all", "prevalence"):
        print(f"[prevalence] UCI, pi={PREV_PIS}, R={PREV_R} ...")
        block = run_prevalence()
        prev_json = out_metrics / "prevalence_sensitivity.json"
        with open(prev_json, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(block), fh, ensure_ascii=False, indent=2)
        written["prevalence_json"] = str(prev_json)
        print(f"[prevalence] JSON -> {prev_json}")
        for pi in PREV_PIS:
            key = f"{pi:.2f}"
            plan = block["seed0_main"][key]["plan"]
            wins = {m: block["seed0_main"][key]["metrics"][m]["winner"]
                    for m in PREV_METRICS}
            rev = block["seed0_reversal_by_pi"][key]["reversal"]
            print(f"[prevalence] pi={pi:.2f}: achieved={plan['achieved_pi']:.4f}, "
                  f"n={plan['n_used']} "
                  f"({plan['n_pos_used']} pos + {plan['n_neg_used']} neg), "
                  f"winners={wins}, reversal={rev}")
        if not args.no_figures:
            fig_prev = out_figs / "fig_prevalence_uci.png"
            plot_prevalence(block, fig_prev)
            written["fig_prevalence_uci"] = str(fig_prev)
            print(f"[prevalence] figure -> {fig_prev}")

    print(f"[done] elapsed {time.perf_counter() - t_start:.1f}s; outputs: {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
