# -*- coding: utf-8 -*-
"""Point metrics, confidence intervals and (paired) stratified bootstrap.

Implements section 3 of ``docs/PROJECT_SPEC.md``:

* :func:`metrics_all`            -- accuracy / macro_f1 / macro_auc / macro_ap / kappa
                                   plus per-class table and confusion matrix;
* :func:`wilson_interval`        -- Wilson score interval (no continuity correction);
* :func:`stratified_bootstrap_metric`
                                 -- B replicate values of one metric under stratified
                                    resampling of the *true* classes (with replacement);
* :func:`bootstrap_ci`           -- percentile [2.5, 97.5] interval;
* :func:`paired_bootstrap_delta` -- paired delta ``metric(B) - metric(A)`` between
                                    two models sharing the *same* resampling indices
                                    for every replicate (sign convention: ``B`` is
                                    the second model, ``A`` the first, so the delta
                                    is "B minus A"; this matches the McNemar
                                    ``delta_acc = acc_B - acc_A`` convention).

Conventions
-----------
* ``y_true`` contains integer class indices ``0..C-1`` (that is what
  ``results/predictions/*.npz`` stores); ``prob`` has shape ``(N, C)`` and column
  ``c`` corresponds to ``classes[c]``.  A 1-D ``prob`` is accepted only for
  ``C == 2`` and is interpreted as the score of class 1.
* Tie handling: AUC is the Mann-Whitney statistic (mid-ranks, i.e. the same value
  ``sklearn.metrics.roc_auc_score`` returns); AP follows
  ``sklearn.metrics.average_precision_score`` (ties are grouped by distinct score
  value) -- the trapezoidal PR-AUC is never used.
* A class that contains a single label (only positives or only negatives) is
  skipped for macro_auc/macro_ap; if that happens for every class the replicate
  is ``NaN``.  ``bootstrap_ci`` drops ``NaN`` replicates from the percentiles;
  the full (``NaN``-containing) replicate vector is returned so the caller can
  report ``np.isnan(values).sum()``.
* All randomness comes from ``numpy.random.default_rng(seed)``.  Seeds are meant
  to be produced by ``config.bootstrap_seed(...)`` (SHA-256 derived); Python's
  ``hash()`` is never used.

The replicate metrics are computed with O(N) weighted formulas instead of calling
scikit-learn ``B`` times: a stratified bootstrap replicate only re-weights the
original samples, so e.g. accuracy is ``sum_i m_i * correct_i / N``.  The formulas
agree with scikit-learn to floating point accuracy (checked in
``tests/test_selfchecks.py``).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score,
                             cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:  # allow "import config" both as script and package
    sys.path.insert(0, str(_SRC_DIR))

from config import CONFIG, ROOT, bootstrap_seed, class_names  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants (single source of truth: configs/config.json)
# --------------------------------------------------------------------------- #
_BOOT = CONFIG.get("bootstrap", {})
SEED_BOOT: int = int(_BOOT.get("seed", 20250101))
B_MAIN: int = int(_BOOT.get("B_main", 5000))
PERCENTILES: tuple[float, float] = tuple(
    float(p) for p in _BOOT.get("percentiles", [2.5, 97.5])
)
Z_WILSON: float = float(_BOOT.get("z_wilson", 1.959963984540054))

METRIC_NAMES: tuple[str, ...] = ("accuracy", "macro_f1", "macro_auc",
                                 "macro_ap", "kappa")

__all__ = [
    "SEED_BOOT", "B_MAIN", "PERCENTILES", "Z_WILSON", "METRIC_NAMES",
    "metrics_all", "wilson_interval", "stratified_bootstrap_metric",
    "bootstrap_ci", "paired_bootstrap_delta", "BootstrapPlan",
    "bootstrap_plan",
]


# --------------------------------------------------------------------------- #
# Input preparation / point estimates
# --------------------------------------------------------------------------- #
def _prepare(y_true, prob, classes):
    """Validate inputs and return ``(y_idx, prob, classes, N, C)``."""
    classes = list(classes)
    C = len(classes)
    y = np.asarray(y_true)
    y = y.ravel()
    N = int(y.shape[0])

    p = np.asarray(prob, dtype=np.float64)
    if p.ndim == 1:
        if C != 2:
            raise ValueError(
                f"1-D prob is only interpreted for binary tasks (C=2), got C={C}")
        p = np.column_stack([1.0 - p, p])
    if p.ndim != 2 or p.shape != (N, C):
        raise ValueError(f"prob must have shape ({N}, {C}), got {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError("prob contains NaN or inf")

    # Numerical hygiene for probabilities: clip tiny overshoot and repair rows
    # whose sum is grossly wrong (float32 round-off is left untouched so that the
    # rankings, and therefore AUC/AP, are never perturbed).
    p = np.clip(p, 0.0, 1.0)
    row_sum = p.sum(axis=1)
    bad = np.abs(row_sum - 1.0) > 1e-3
    if np.any(bad):
        p[bad] = p[bad] / row_sum[bad, None]

    # y_true -> column index
    if np.issubdtype(y.dtype, np.integer):
        y_idx = y.astype(np.int64)
    elif np.issubdtype(y.dtype, np.floating):
        if not np.all(y == np.round(y)):
            raise ValueError("floating y_true must contain integer class indices")
        y_idx = y.astype(np.int64)
    else:  # strings / objects: map through the class names
        lookup = {str(c): i for i, c in enumerate(classes)}
        try:
            y_idx = np.asarray([lookup[str(v)] for v in y], dtype=np.int64)
        except KeyError as exc:  # pragma: no cover - defensive
            raise ValueError(f"unknown class label {exc} in y_true") from exc
    if y_idx.size and (y_idx.min() < 0 or y_idx.max() >= C):
        raise ValueError(f"y_true values must lie in [0, {C - 1}]")
    return y_idx, p, classes, N, C


def _macro_auc(y_idx: np.ndarray, p: np.ndarray, C: int) -> float:
    """Unweighted mean of one-vs-rest AUCs; classes with a single label are skipped."""
    N = y_idx.shape[0]
    vals = []
    for c in range(C):
        pos = y_idx == c
        n_pos = int(pos.sum())
        if n_pos == 0 or n_pos == N:
            continue
        vals.append(float(roc_auc_score(pos, p[:, c])))
    return float(np.mean(vals)) if vals else float("nan")


def _macro_ap(y_idx: np.ndarray, p: np.ndarray, C: int) -> float:
    """Unweighted mean of one-vs-rest average precision (no trapezoid PR-AUC)."""
    N = y_idx.shape[0]
    vals = []
    for c in range(C):
        pos = y_idx == c
        n_pos = int(pos.sum())
        if n_pos == 0 or n_pos == N:
            continue
        vals.append(float(average_precision_score(pos, p[:, c])))
    return float(np.mean(vals)) if vals else float("nan")


def _per_class(y_idx, y_pred, labels) -> dict:
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_idx, y_pred, labels=labels, zero_division=0)
    return prec, rec, f1, sup


def metrics_all(y_true, prob, classes) -> dict:
    """All five point metrics plus per-class table and confusion matrix.

    Parameters
    ----------
    y_true : array-like of int, shape (N,)
        Integer class indices ``0..C-1`` (as stored in the prediction ``.npz``).
    prob : array-like, shape (N, C)
        Predicted class probabilities (rows should sum to 1; float32 round-off is
        tolerated).
    classes : sequence[str] of length C
        Class names; ``classes[c]`` is the label of column ``c``.

    Returns
    -------
    dict with exactly the keys ``accuracy``, ``macro_f1``, ``macro_auc``,
    ``macro_ap``, ``kappa`` (floats), ``per_class`` (dict keyed by class name with
    ``precision``/``recall``/``f1``/``support``) and ``confusion`` (C x C nested
    list, rows = true class, columns = predicted class).
    """
    y_idx, p, classes, N, C = _prepare(y_true, prob, classes)
    if N == 0:
        raise ValueError("empty test set")
    y_pred = p.argmax(axis=1)
    labels = np.arange(C)

    acc = float(accuracy_score(y_idx, y_pred))
    macro_f1 = float(f1_score(y_idx, y_pred, average="macro", zero_division=0))
    macro_auc = _macro_auc(y_idx, p, C)
    macro_ap = _macro_ap(y_idx, p, C)
    kappa = float(cohen_kappa_score(y_idx, y_pred))

    prec, rec, f1, sup = _per_class(y_idx, y_pred, labels)
    per_class = {
        str(classes[c]): {
            "precision": float(prec[c]),
            "recall": float(rec[c]),
            "f1": float(f1[c]),
            "support": int(sup[c]),
        }
        for c in range(C)
    }
    conf = confusion_matrix(y_idx, y_pred, labels=labels).tolist()
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_auc": macro_auc,
        "macro_ap": macro_ap,
        "kappa": kappa,
        "per_class": per_class,
        "confusion": conf,
    }


# --------------------------------------------------------------------------- #
# Wilson interval
# --------------------------------------------------------------------------- #
def wilson_interval(k, n) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (no continuity correction).

    ``center = (p + z^2/2n) / (1 + z^2/n)``,
    ``half = z * sqrt(p(1-p)/n + z^2/(4n^2)) / (1 + z^2/n)``,
    clipped to [0, 1].  ``n <= 0`` returns the trivial interval ``(0, 1)``.
    """
    k = float(k)
    n = float(n)
    if n <= 0:
        return (0.0, 1.0)
    if k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    z = Z_WILSON
    z2 = z * z
    p = k / n
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (float(lo), float(hi))


# --------------------------------------------------------------------------- #
# Fast weighted replicate metrics
# --------------------------------------------------------------------------- #
def _macro_f1_from_confusion(conf: np.ndarray) -> float:
    tp = np.diag(conf).astype(np.float64)
    fp = conf.sum(axis=0) - tp
    fn = conf.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())


def _kappa_from_confusion(conf: np.ndarray) -> float:
    n = float(conf.sum())
    tp = float(np.trace(conf))
    po = tp / n
    pe = float(np.dot(conf.sum(axis=0), conf.sum(axis=1))) / (n * n)
    if 1.0 - pe <= 1e-15:
        return float("nan")  # degenerate: matches sklearn (0/0)
    return float((po - pe) / (1.0 - pe))


def _build_auc_ap_structure(y_idx: np.ndarray, p: np.ndarray, C: int):
    """Per-class sorted order/tie structure used by the weighted AUC/AP formulas."""
    N = y_idx.shape[0]
    structs = []
    for c in range(C):
        pos = y_idx == c
        n_pos = int(pos.sum())
        if n_pos == 0 or n_pos == N:
            structs.append(None)
            continue
        order = np.argsort(p[:, c], kind="mergesort")
        scores_sorted = p[order, c]
        poss = pos[order]
        entry = {
            "order": order,
            "poss": poss,
            "pos_scores": scores_sorted[poss],  # sorted positive scores (for speed)
            "starts": None,
        }
        if np.any(scores_sorted[1:] == scores_sorted[:-1]):
            starts = np.concatenate(([0], np.flatnonzero(
                scores_sorted[1:] != scores_sorted[:-1]) + 1))
            entry["starts"] = starts
        structs.append(entry)
    return structs


def _weighted_auc(entry: dict, m: np.ndarray) -> float:
    """Weighted Mann-Whitney AUC for one OvR class; ``m`` = sample multiplicities."""
    order = entry["order"]
    poss = entry["poss"]
    ms = m[order]
    neg_mask = ~poss
    starts = entry["starts"]
    if starts is None:  # all scores distinct within this class
        neg_w = ms * neg_mask
        cum_neg = np.cumsum(neg_w)
        num = float(np.dot(ms * poss, cum_neg))
        pos_w = float(np.dot(ms, poss))
        neg_tot = float(np.dot(ms, neg_mask))
    else:
        pos_g = np.add.reduceat(ms * poss, starts)
        neg_g = np.add.reduceat(ms * neg_mask, starts)
        cum_neg = np.concatenate(([0.0], np.cumsum(neg_g)))
        num = float(np.dot(pos_g, cum_neg[:-1] + 0.5 * neg_g))
        pos_w = float(pos_g.sum())
        neg_tot = float(neg_g.sum())
    if pos_w <= 0.0 or neg_tot <= 0.0:
        return float("nan")
    return num / (pos_w * neg_tot)


def _weighted_ap(entry: dict, m: np.ndarray) -> float:
    """Weighted average precision (sklearn's tie-grouped definition)."""
    order = entry["order"]
    poss = entry["poss"]
    ms = m[order]
    starts = entry["starts"]
    pos_mask = poss
    if starts is None:
        tot = ms
        posw = ms * pos_mask
        rev_tot = np.cumsum(tot[::-1])[::-1]
        rev_pos = np.cumsum(posw[::-1])[::-1]
        prec = np.divide(rev_pos, rev_tot, out=np.zeros_like(rev_pos),
                         where=rev_tot > 0)
        P = float(posw.sum())
        if P <= 0.0:
            return float("nan")
        return float(np.dot(posw, prec) / P)

    pos_g = np.add.reduceat(ms * pos_mask, starts)
    neg_g = np.add.reduceat(ms * (~pos_mask), starts)
    P = float(pos_g.sum())
    if P <= 0.0:
        return float("nan")
    rev_pos = np.cumsum(pos_g[::-1])[::-1]
    rev_tot = np.cumsum((pos_g + neg_g)[::-1])[::-1]
    prec = np.divide(rev_pos, rev_tot, out=np.zeros_like(rev_pos),
                     where=rev_tot > 0)
    return float(np.dot(pos_g, prec) / P)


class BootstrapPlan:
    """Pre-computed structures for repeated bootstrap of one model's predictions.

    Building a plan sorts the scores once per class; it is cheap relative to
    thousands of replicates.  ``stratified_bootstrap_metric``,
    ``bootstrap_ci`` and ``paired_bootstrap_delta`` accept an optional ``plan``
    keyword so that the same model can be bootstrapped many times (e.g. in the
    sample-size curves) without re-sorting.
    """

    def __init__(self, y_true, prob, classes):
        self.y_idx, self.prob, self.classes, self.N, self.C = _prepare(
            y_true, prob, classes)
        self.y_pred = self.prob.argmax(axis=1)
        self.correct = self.y_pred == self.y_idx
        self.class_idx = [np.flatnonzero(self.y_idx == c) for c in range(self.C)]
        self.class_idx = [ci for ci in self.class_idx if ci.size > 0]
        self._auc_ap = None

    # -- resampling -------------------------------------------------------- #
    def draw(self, rng) -> np.ndarray:
        """Stratified with-replacement draw: ``n_c`` indices from every true class."""
        parts = [ci[rng.integers(0, ci.size, size=ci.size)] for ci in self.class_idx]
        return np.concatenate(parts)

    # -- metrics ----------------------------------------------------------- #
    def value_from_index(self, idx: np.ndarray, metric_name: str) -> float:
        """Metric of the bootstrap sample ``idx`` (indices into the original rows)."""
        if metric_name not in METRIC_NAMES:
            raise ValueError(f"unknown metric {metric_name!r}; "
                             f"expected one of {METRIC_NAMES}")
        y_idx, y_pred, N, C = self.y_idx, self.y_pred, self.N, self.C
        if metric_name == "accuracy":
            return float(self.correct[idx].mean())
        if metric_name in ("macro_f1", "kappa"):
            conf = np.bincount(y_idx[idx] * C + y_pred[idx],
                               minlength=C * C).reshape(C, C)
            if metric_name == "macro_f1":
                return _macro_f1_from_confusion(conf)
            return _kappa_from_confusion(conf)
        # AUC / AP: weighted formulas on the sample multiplicities
        m = np.bincount(idx, minlength=N).astype(np.float64)
        if self._auc_ap is None:
            self._auc_ap = _build_auc_ap_structure(y_idx, self.prob, C)
        vals = []
        for entry in self._auc_ap:
            if entry is None:
                continue
            v = (_weighted_auc(entry, m) if metric_name == "macro_auc"
                 else _weighted_ap(entry, m))
            if np.isfinite(v):
                vals.append(v)
        return float(np.mean(vals)) if vals else float("nan")

    def point(self, metric_name: str) -> float:
        """Point estimate on the full sample, computed exactly as scikit-learn does."""
        if metric_name not in METRIC_NAMES:
            raise ValueError(f"unknown metric {metric_name!r}")
        y_idx, p, C = self.y_idx, self.prob, self.C
        y_pred = self.y_pred
        if metric_name == "accuracy":
            return float(accuracy_score(y_idx, y_pred))
        if metric_name == "macro_f1":
            return float(f1_score(y_idx, y_pred, average="macro", zero_division=0))
        if metric_name == "kappa":
            return float(cohen_kappa_score(y_idx, y_pred))
        if metric_name == "macro_auc":
            return _macro_auc(y_idx, p, C)
        return _macro_ap(y_idx, p, C)


def bootstrap_plan(y_true, prob, classes) -> BootstrapPlan:
    """Convenience constructor; kept public so callers can reuse sorted structures."""
    return BootstrapPlan(y_true, prob, classes)


def _get_plan(y_true, prob, classes, plan: BootstrapPlan | None) -> BootstrapPlan:
    if plan is not None:
        return plan
    return BootstrapPlan(y_true, prob, classes)


# --------------------------------------------------------------------------- #
# Bootstrap API
# --------------------------------------------------------------------------- #
def stratified_bootstrap_metric(y_true, prob, classes, metric_name, B, seed,
                                plan: BootstrapPlan | None = None) -> np.ndarray:
    """``B`` replicate values of ``metric_name`` under stratified bootstrap.

    Each replicate re-samples ``n_c`` rows (with replacement) from every class
    present in ``y_true`` (strata = true class), so the class support and the
    per-class counts of the resampled data equal those of the original data.
    All randomness is drawn from ``np.random.default_rng(seed)``.

    Returns
    -------
    np.ndarray, shape (B,)
        Replicate metric values; ``NaN`` marks replicates where the metric is
        undefined (e.g. a single-label AUC/AP; impossible for full data with
        stratified draws, kept for robustness).
    """
    if metric_name not in METRIC_NAMES:
        raise ValueError(f"unknown metric {metric_name!r}; expected {METRIC_NAMES}")
    B = int(B)
    if B <= 0:
        raise ValueError("B must be a positive integer")
    plan = _get_plan(y_true, prob, classes, plan)
    rng = np.random.default_rng(SEED_BOOT if seed is None else int(seed))
    out = np.empty(B, dtype=np.float64)
    for b in range(B):
        out[b] = plan.value_from_index(plan.draw(rng), metric_name)
    return out


def bootstrap_ci(y_true, prob, classes, metric_name, B, seed,
                 plan: BootstrapPlan | None = None):
    """Stratified bootstrap percentile CI ``(lo, hi, values)``.

    Percentiles are ``PERCENTILES`` = [2.5, 97.5] from ``configs/config.json``.
    ``NaN`` replicates are dropped before computing the percentiles (and are
    still present in the returned ``values`` array, so the caller can report
    how many were discarded).
    """
    values = stratified_bootstrap_metric(y_true, prob, classes, metric_name,
                                         B, seed, plan=plan)
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return (float("nan"), float("nan"), values)
    lo, hi = np.percentile(valid, list(PERCENTILES))
    return (float(lo), float(hi), values)


def paired_bootstrap_delta(y_true, prob_a, prob_b, classes, metric_name, B, seed,
                           plan_a: BootstrapPlan | None = None,
                           plan_b: BootstrapPlan | None = None) -> dict:
    """Paired stratified bootstrap of ``metric(B) - metric(A)``.

    ``prob_a`` is model A (the first/reference model) and ``prob_b`` is model B;
    the returned delta and CI always follow the project convention
    ``Delta = metric(B) - metric(A)`` (B = MLP, A = logistic regression in the
    paper; identical to the McNemar ``delta_acc = (b - c) / n = acc_B - acc_A``).

    For every replicate the *same* index vector is used for model A and model B
    (this is what makes the delta distribution paired).  The two-sided p-value is
    ``p = 2 * min(mean(delta* <= 0), mean(delta* >= 0))`` clipped to ``(0, 1]``
    (a Monte-Carlo floor of ``1 / (n_valid + 1)`` is used when no replicate falls
    on the other side of zero); it is unchanged by swapping A and B.

    Returns
    -------
    dict with keys ``delta`` (point estimate ``metric_B - metric_A``), ``ci``
    (percentile tuple of the B - A replicates), ``p`` and ``n_valid`` (non-NaN
    replicates).
    """
    if metric_name not in METRIC_NAMES:
        raise ValueError(f"unknown metric {metric_name!r}; expected {METRIC_NAMES}")
    B = int(B)
    if B <= 0:
        raise ValueError("B must be a positive integer")
    plan_a = _get_plan(y_true, prob_a, classes, plan_a)
    plan_b = _get_plan(y_true, prob_b, classes, plan_b)
    if plan_a.N != plan_b.N or plan_a.C != plan_b.C:
        raise ValueError("prob_a and prob_b must describe the same test set")
    if not np.array_equal(plan_a.y_idx, plan_b.y_idx):
        raise ValueError("prob_a and prob_b must share the same y_true")

    delta_obs = plan_b.point(metric_name) - plan_a.point(metric_name)
    rng = np.random.default_rng(SEED_BOOT if seed is None else int(seed))
    deltas = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = plan_a.draw(rng)
        deltas[b] = (plan_b.value_from_index(idx, metric_name)
                     - plan_a.value_from_index(idx, metric_name))
    valid = deltas[np.isfinite(deltas)]
    n_valid = int(valid.size)
    if n_valid == 0:
        return {"delta": float(delta_obs), "ci": (float("nan"), float("nan")),
                "p": 1.0, "n_valid": 0}
    lo, hi = np.percentile(valid, list(PERCENTILES))
    p = 2.0 * min(float(np.mean(valid <= 0.0)), float(np.mean(valid >= 0.0)))
    p = min(1.0, max(p, 1.0 / (n_valid + 1.0)))
    return {
        "delta": float(delta_obs),
        "ci": (float(lo), float(hi)),
        "p": float(p),
        "n_valid": n_valid,
    }
