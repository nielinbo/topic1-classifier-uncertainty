# -*- coding: utf-8 -*-
"""Paired statistical tests (section 3.3 of ``docs/PROJECT_SPEC.md``).

* :func:`mcnemar_exact`  -- exact two-sided McNemar (binomial) test of accuracy,
  plus the continuity-corrected McNemar chi-square statistic;
* :func:`delong_auc_test` -- fast DeLong test for two correlated AUCs on the same
  test set (structural-components algorithm of Sun & Xu, 2014);
* :func:`holm_adjust`    -- Holm step-down family-wise error correction;
* :func:`paired_bootstrap_delta_ci` -- thin convenience wrapper around
  :func:`metrics_and_intervals.paired_bootstrap_delta`.

Sign conventions (important for the tables)
-------------------------------------------
The unified project convention is ``Delta = metric(B) - metric(A)`` with model A
the first/reference model and model B the second model (paper: A = logistic
regression, B = MLP; matches ``大数据实验.md``'s
``Delta_m = metric_m(B) - metric_m(A)``).

``mcnemar_exact``: ``b`` = # samples where model B is correct and A is wrong,
``c`` = # samples where A is correct and B is wrong, so
``delta_acc = (b - c) / n = acc_B - acc_A`` -- already in the unified direction.

``paired_bootstrap_delta`` (and its wrapper below) returns
``delta = metric_B - metric_A`` with the CI of that same quantity, so the two
deltas are directly comparable (both are B - A).

``delong_auc_test`` returns ``z`` and ``p`` for ``auc_a - auc_b``; report the
DeLong effect size as ``auc_b - auc_a`` (or negate ``z``) to stay in the unified
B - A direction.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, norm

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:  # allow "import config" both as script and package
    sys.path.insert(0, str(_SRC_DIR))

from config import CONFIG  # noqa: E402

SEED_BOOT: int = int(CONFIG.get("bootstrap", {}).get("seed", 20250101))

__all__ = ["SEED_BOOT", "mcnemar_exact", "delong_auc_test", "holm_adjust",
           "paired_bootstrap_delta_ci"]


# --------------------------------------------------------------------------- #
# McNemar
# --------------------------------------------------------------------------- #
def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact two-sided McNemar test for two classifiers on the same test set.

    ``b`` = #(B correct, A wrong), ``c`` = #(A correct, B wrong).
    ``delta_acc = (b - c) / n = acc_B - acc_A``.
    ``p`` is the exact two-sided binomial p-value
    ``scipy.stats.binomtest(b, b + c, 0.5).pvalue`` (``1.0`` if ``b + c == 0``).
    ``statistic`` is the continuity-corrected McNemar chi-square
    ``(|b - c| - 1)^2 / (b + c)`` (``0.0`` if ``b + c == 0``); it is reported for
    reference only -- inference uses the exact p-value.
    """
    y = np.asarray(y_true).ravel()
    a = np.asarray(pred_a).ravel()
    bpred = np.asarray(pred_b).ravel()
    if not (y.shape == a.shape == bpred.shape):
        raise ValueError("y_true, pred_a and pred_b must have the same length")
    n = int(y.shape[0])
    if n == 0:
        raise ValueError("empty test set")
    ok_a = a == y
    ok_b = bpred == y
    b = int(np.sum(~ok_a & ok_b))   # B correct, A wrong
    c = int(np.sum(ok_a & ~ok_b))   # A correct, B wrong
    bc = b + c
    delta_acc = (b - c) / n
    statistic = ((abs(b - c) - 1.0) ** 2) / bc if bc > 0 else 0.0
    p = 1.0 if bc == 0 else float(binomtest(b, bc, 0.5,
                                            alternative="two-sided").pvalue)
    return {
        "b": b,
        "c": c,
        "delta_acc": float(delta_acc),
        "statistic": float(statistic),
        "p": float(p),
    }


# --------------------------------------------------------------------------- #
# Fast DeLong (Sun & Xu 2014)
# --------------------------------------------------------------------------- #
def _midrank(x: np.ndarray) -> np.ndarray:
    """1-based mid-ranks (average rank within ties); vectorized."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    starts = np.concatenate(([0], np.flatnonzero(xs[1:] != xs[:-1]) + 1))
    ends = np.concatenate((starts[1:], [n]))
    group_rank = 0.5 * (starts + ends - 1) + 1.0  # 1-based mid-rank of each tie group
    out = np.empty(n, dtype=np.float64)
    out[order] = np.repeat(group_rank, ends - starts)
    return out


def _fast_delong(scores_sorted: np.ndarray, n_pos: int):
    """Sun & Xu (2014) fast DeLong for k models; rows sorted positives first."""
    n = scores_sorted.shape[0]
    n_neg = n - n_pos
    k = scores_sorted.shape[1]
    pos = scores_sorted[:n_pos, :]
    neg = scores_sorted[n_pos:, :]
    all_ranks = np.empty((n, k), dtype=np.float64)
    pos_ranks = np.empty((n_pos, k), dtype=np.float64)
    neg_ranks = np.empty((n_neg, k), dtype=np.float64)
    for r in range(k):
        all_ranks[:, r] = _midrank(scores_sorted[:, r])
        pos_ranks[:, r] = _midrank(pos[:, r])
        neg_ranks[:, r] = _midrank(neg[:, r])
    aucs = all_ranks[:n_pos, :].sum(axis=0) / n_pos / n_neg \
        - (n_pos + 1.0) / 2.0 / n_neg
    v01 = (all_ranks[:n_pos, :] - pos_ranks) / n_neg
    v10 = 1.0 - (all_ranks[n_pos:, :] - neg_ranks) / n_pos
    sx = np.atleast_2d(np.cov(v01, rowvar=False))
    sy = np.atleast_2d(np.cov(v10, rowvar=False))
    covariance = sx / n_pos + sy / n_neg
    return aucs, covariance


def _binarize(y: np.ndarray) -> np.ndarray:
    """Map two-class labels to {0, 1}; the larger label is the positive class."""
    y = np.asarray(y).ravel()
    uniq = np.unique(y)
    if uniq.size != 2:
        raise ValueError(
            f"delong_auc_test needs a binary y_true, got {uniq.size} distinct values")
    if np.array_equal(uniq, np.array([0, 1])):
        return y.astype(np.float64)
    return (y == uniq[1]).astype(np.float64)


def delong_auc_test(y_true, score_a, score_b) -> dict:
    """Fast DeLong test comparing two correlated AUCs on the same test set.

    Parameters
    ----------
    y_true : array-like, shape (N,)
        Binary labels ``{0, 1}`` (the larger of the two unique values is treated
        as the positive class for any other encoding).
    score_a, score_b : array-like, shape (N,)
        Continuous scores for the positive class (predicted probability of the
        positive class for the UCI model); higher score = more likely positive.

    Returns
    -------
    dict with ``auc_a``, ``auc_b`` (DeLong AUCs, identical to
    ``sklearn.metrics.roc_auc_score``), ``z`` for ``auc_a - auc_b`` and the
    two-sided normal p-value ``p``.  A degenerate test set (only one class) or a
    zero variance difference returns ``NaN`` for z/p (or ``p = 1`` when the two
    AUCs are exactly equal, e.g. the same model twice).
    """
    y = np.asarray(y_true).ravel()
    sa = np.asarray(score_a, dtype=np.float64).ravel()
    sb = np.asarray(score_b, dtype=np.float64).ravel()
    if not (y.shape == sa.shape == sb.shape):
        raise ValueError("y_true, score_a and score_b must have the same length")
    if not (np.all(np.isfinite(sa)) and np.all(np.isfinite(sb))):
        raise ValueError("scores contain NaN or inf")
    yb = _binarize(y)
    n_pos = int(yb.sum())
    n = yb.shape[0]
    if n_pos == 0 or n_pos == n:
        return {"auc_a": float("nan"), "auc_b": float("nan"),
                "z": float("nan"), "p": float("nan")}
    order = np.argsort(-yb, kind="mergesort")  # positives first
    scores_sorted = np.column_stack([sa[order], sb[order]])
    aucs, covariance = _fast_delong(scores_sorted, n_pos)
    auc_a, auc_b = float(aucs[0]), float(aucs[1])
    diff = auc_a - auc_b
    var = float(covariance[0, 0] + covariance[1, 1]
                - 2.0 * covariance[0, 1])
    if not np.isfinite(var) or var <= 0.0:
        if abs(diff) <= 1e-15:
            return {"auc_a": auc_a, "auc_b": auc_b, "z": 0.0, "p": 1.0}
        return {"auc_a": auc_a, "auc_b": auc_b, "z": float("nan"),
                "p": float("nan")}
    z = diff / np.sqrt(var)
    p = float(2.0 * norm.sf(abs(z)))
    return {"auc_a": auc_a, "auc_b": auc_b, "z": float(z), "p": float(p)}


# --------------------------------------------------------------------------- #
# Holm correction
# --------------------------------------------------------------------------- #
def holm_adjust(pvals) -> list[float]:
    """Holm step-down FWER adjustment (Holm, 1979).

    Adjusted p-values are ``min(1, max_{j <= i} (m - j + 1) * p_(j))`` for the
    ordered p-values, mapped back to the input order.  ``NaN`` inputs stay
    ``NaN``; negative p-values are clipped to 0 (they are a caller bug, but the
    adjustment stays monotone).
    """
    p = np.asarray(pvals, dtype=np.float64).ravel()
    m = p.shape[0]
    out = np.full(m, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(p)
    n_finite = int(finite_mask.sum())
    if n_finite == 0:
        return out.tolist()
    idx = np.flatnonzero(finite_mask)
    p_f = np.clip(p[idx], 0.0, 1.0)
    order = np.argsort(p_f, kind="mergesort")
    adjusted = np.empty(n_finite, dtype=np.float64)
    running = 0.0
    for rank, pos in enumerate(order):
        val = (n_finite - rank) * p_f[pos]
        running = max(running, val)
        adjusted[pos] = min(1.0, running)
    out[idx] = adjusted
    return out.tolist()


# --------------------------------------------------------------------------- #
# Convenience wrapper
# --------------------------------------------------------------------------- #
def paired_bootstrap_delta_ci(y_true, prob_a, prob_b, classes, metric_name,
                              B, seed) -> dict:
    """Convenience wrapper around :func:`metrics_and_intervals.paired_bootstrap_delta`.

    Same convention: ``prob_a`` = model A, ``prob_b`` = model B, and the returned
    ``delta`` / ``ci`` are for ``metric(B) - metric(A)``.
    """
    from metrics_and_intervals import paired_bootstrap_delta

    return paired_bootstrap_delta(y_true, prob_a, prob_b, classes,
                                  metric_name, B, seed)
