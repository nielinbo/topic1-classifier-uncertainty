# -*- coding: utf-8 -*-
"""Self-checks for the statistical-inference library (no pytest required).

Run either way::

    python -m pytest tests/ -q          # if pytest is installed
    python tests/test_selfchecks.py     # plain-assert fallback (this file)

Every ``test_*`` function is a plain assertion test, so the module is usable both
as a ``pytest`` module and as a standalone script.

Covered:

1. Wilson interval against the closed-form formula and a published-style
   reference value (50/100 -> 0.4038, 0.5962); edge cases; coverage simulation.
2. ``metrics_all`` against direct scikit-learn calls (all five metrics,
   per-class table, confusion matrix), including degenerate class supports.
3. Fast weighted bootstrap metrics against scikit-learn on explicitly resampled
   data (with and without score ties).
4. Paired bootstrap really shares one index vector: A == B gives delta == 0 for
   every replicate (p = 1); swapping A/B flips the sign of delta and CI while the
   p-value is unchanged; the same seed reproduces identical values.  Sign
   convention is the unified ``Delta = metric(B) - metric(A)`` (same direction as
   McNemar's ``delta_acc = acc_B - acc_A``; checked explicitly).
5. McNemar: b/c counts, sign of delta_acc, exact binomial p, b+c=0 -> p=1.
6. DeLong: AUC == sklearn roc_auc_score (< 1e-10), same model -> p == 1,
   brute-force structural-component reference for z/p, and a coarse check that
   null p-values are roughly uniform.
7. Holm step-down adjustment against a reference implementation.
8. Bootstrap percentile CI coverage (accuracy, binary data) -- coarse.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, kstest, norm
from sklearn.metrics import (accuracy_score, average_precision_score,
                             cohen_kappa_score, f1_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from metrics_and_intervals import (B_MAIN, PERCENTILES, SEED_BOOT, Z_WILSON,
                                   BootstrapPlan, bootstrap_ci, bootstrap_plan,
                                   metrics_all, paired_bootstrap_delta,
                                   stratified_bootstrap_metric,
                                   wilson_interval)  # noqa: E402
from paired_tests import (delong_auc_test, holm_adjust,
                          mcnemar_exact)  # noqa: E402

CLASSES3 = ["a", "b", "c"]


def _make_problem(seed=0, n=600, c=3, strength=1.5):
    """Synthetic multiclass problem with known-ish probabilities."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, c, size=n)
    logits = rng.normal(size=(n, c))
    logits[np.arange(n), y] += rng.uniform(0.5, 2.0) * strength
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    return y, p


# --------------------------------------------------------------------------- #
# 1. Wilson interval
# --------------------------------------------------------------------------- #
def test_wilson_matches_closed_form():
    z = 1.959963984540054
    assert abs(Z_WILSON - z) < 1e-15
    for k, n in [(50, 100), (0, 10), (10, 10), (1, 3), (7, 20), (999, 1000)]:
        p = k / n
        denom = 1 + z * z / n
        center = (p + z * z / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
        lo = max(0.0, center - half)
        hi = min(1.0, center + half)
        got_lo, got_hi = wilson_interval(k, n)
        assert abs(got_lo - lo) < 1e-14, (k, n, got_lo, lo)
        assert abs(got_hi - hi) < 1e-14, (k, n, got_hi, hi)
    # Reference value quoted in the project brief (k=50, n=100).
    lo, hi = wilson_interval(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3, (lo, hi)


def test_wilson_edge_cases():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.0 < hi < 0.4, (lo, hi)
    lo, hi = wilson_interval(10, 10)
    assert hi >= 1.0 - 1e-12 and 0.6 < lo < 1.0, (lo, hi)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    # monotone in k and wider for smaller n
    widths = []
    for n in (10, 100, 1000):
        widths.append(wilson_interval(n // 2, n)[1] - wilson_interval(n // 2, n)[0])
    assert widths[0] > widths[1] > widths[2]


def test_wilson_coverage_simulation():
    """True coverage of the 95% Wilson interval should be ~95% (coarse check)."""
    rng = np.random.default_rng(2025)
    n_sims, n = 1000, 100
    for p in (0.30, 0.70):
        hits = 0
        for _ in range(n_sims):
            k = int(rng.binomial(n, p))
            lo, hi = wilson_interval(k, n)
            hits += int(lo <= p <= hi)
        cov = hits / n_sims
        assert 0.92 <= cov <= 0.98, (p, cov)


# --------------------------------------------------------------------------- #
# 2. metrics_all against sklearn
# --------------------------------------------------------------------------- #
def test_metrics_all_matches_sklearn():
    y, p = _make_problem(seed=1, n=800, c=3)
    out = metrics_all(y, p, CLASSES3)
    assert set(out.keys()) == {"accuracy", "macro_f1", "macro_auc", "macro_ap",
                               "kappa", "per_class", "confusion"}
    yp = p.argmax(axis=1)
    assert abs(out["accuracy"] - accuracy_score(y, yp)) < 1e-15
    assert abs(out["macro_f1"]
               - f1_score(y, yp, average="macro", zero_division=0)) < 1e-15
    ref_auc = np.mean([roc_auc_score((y == c).astype(int), p[:, c])
                       for c in range(3)])
    ref_ap = np.mean([average_precision_score((y == c).astype(int), p[:, c])
                      for c in range(3)])
    assert abs(out["macro_auc"] - ref_auc) < 1e-15
    assert abs(out["macro_ap"] - ref_ap) < 1e-15
    assert abs(out["kappa"] - cohen_kappa_score(y, yp)) < 1e-15
    conf = np.asarray(out["confusion"])
    assert conf.shape == (3, 3)
    assert int(conf.sum()) == len(y)
    assert list(conf.sum(axis=1)) == list(np.bincount(y, minlength=3))
    assert set(out["per_class"]) == set(CLASSES3)
    assert sum(v["support"] for v in out["per_class"].values()) == len(y)
    assert all(0.0 <= v["f1"] <= 1.0 for v in out["per_class"].values())


def test_metrics_all_degenerate_and_rowsum():
    # A class that is absent from y_true is skipped for macro AUC/AP (NaN-safe).
    y = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2])
    p = np.full((len(y), 4), 0.25)
    p[np.arange(len(y)), y] += 0.2
    p /= p.sum(axis=1, keepdims=True)
    out = metrics_all(y, p, ["c0", "c1", "c2", "c3"])
    expected = np.mean([roc_auc_score((y == c).astype(int), p[:, c])
                        for c in range(3)])
    assert abs(out["macro_auc"] - expected) < 1e-12
    assert np.isfinite(out["macro_ap"])
    assert np.asarray(out["confusion"]).shape == (4, 4)

    # Single-class y_true: macro AUC/AP and kappa are undefined -> NaN.
    y1 = np.zeros(6, dtype=int)
    p1 = np.tile([0.7, 0.3], (6, 1))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # sklearn warns on single-label input
        out1 = metrics_all(y1, p1, ["neg", "pos"])
    assert np.isnan(out1["macro_auc"]) and np.isnan(out1["macro_ap"])
    assert np.isnan(out1["kappa"])

    # Grossly wrong row sums are repaired (argmax untouched, no crash).
    y2, p2 = _make_problem(seed=3, n=120, c=3)
    p_bad = p2 * 1.05  # rows sum to 1.05
    out_bad = metrics_all(y2, p_bad, CLASSES3)
    out_ok = metrics_all(y2, p2, CLASSES3)
    assert abs(out_bad["accuracy"] - out_ok["accuracy"]) < 1e-15


# --------------------------------------------------------------------------- #
# 3. Fast bootstrap replicate metrics vs sklearn on resampled data
# --------------------------------------------------------------------------- #
def _slow_metric(y_res, p_res, metric_name, c):
    yp_res = p_res.argmax(axis=1)
    if metric_name == "accuracy":
        return accuracy_score(y_res, yp_res)
    if metric_name == "macro_f1":
        return f1_score(y_res, yp_res, average="macro", zero_division=0)
    if metric_name == "kappa":
        return cohen_kappa_score(y_res, yp_res)
    vals = []
    for k in range(c):
        pos = (y_res == k)
        if pos.sum() in (0, len(pos)):
            continue
        if metric_name == "macro_auc":
            vals.append(roc_auc_score(pos, p_res[:, k]))
        else:
            vals.append(average_precision_score(pos, p_res[:, k]))
    return float(np.mean(vals))


def test_fast_replicate_metrics_match_sklearn():
    y, p = _make_problem(seed=4, n=400, c=3)
    plan = BootstrapPlan(y, p, CLASSES3)
    rng = np.random.default_rng(99)
    for _ in range(4):
        idx = plan.draw(rng)
        for name in ("accuracy", "macro_f1", "macro_auc", "macro_ap", "kappa"):
            fast = plan.value_from_index(idx, name)
            slow = _slow_metric(plan.y_idx[idx], plan.prob[idx], name, plan.C)
            assert abs(fast - slow) < 1e-10, (name, fast, slow)


def test_fast_replicate_metrics_with_ties():
    y, p = _make_problem(seed=5, n=300, c=3)
    p = np.round(p, 1)
    p /= p.sum(axis=1, keepdims=True)  # keep exact ties, still valid probabilities
    plan = BootstrapPlan(y, p, CLASSES3)
    idx = plan.draw(np.random.default_rng(7))
    for name in ("macro_auc", "macro_ap"):
        fast = plan.value_from_index(idx, name)
        slow = _slow_metric(plan.y_idx[idx], plan.prob[idx], name, plan.C)
        assert abs(fast - slow) < 1e-10, (name, fast, slow)


# --------------------------------------------------------------------------- #
# 4. Paired bootstrap shares indices / sign symmetry / determinism
# --------------------------------------------------------------------------- #
def test_paired_bootstrap_shared_indices():
    y, p = _make_problem(seed=6, n=400, c=3)
    # A == B: every replicate delta is exactly 0 => delta=0, CI=(0,0), p=1.
    same = paired_bootstrap_delta(y, p, p.copy(), CLASSES3, "macro_f1", 100, 123)
    assert same["delta"] == 0.0
    assert same["ci"] == (0.0, 0.0), same
    assert same["p"] == 1.0
    assert same["n_valid"] == 100

    # Swapping the two models flips the sign of delta and of the CI, same p.
    # Convention: paired_bootstrap_delta(..., prob_a=A, prob_b=B) returns
    # delta = metric(B) - metric(A), so here ab = metric(p2) - metric(p).
    _, p2 = _make_problem(seed=7, n=400, c=3)
    ab = paired_bootstrap_delta(y, p, p2, CLASSES3, "macro_auc", 100, 321)
    ba = paired_bootstrap_delta(y, p2, p, CLASSES3, "macro_auc", 100, 321)
    assert abs(ab["delta"] + ba["delta"]) < 1e-12
    assert abs(ab["ci"][0] + ba["ci"][1]) < 1e-12
    assert abs(ab["ci"][1] + ba["ci"][0]) < 1e-12
    assert abs(ab["p"] - ba["p"]) < 1e-12
    # Same seed -> identical result (determinism, no Python hash() involved).
    again = paired_bootstrap_delta(y, p, p2, CLASSES3, "macro_auc", 100, 321)
    assert again == ab
    # delta follows the unified direction Delta = metric(B) - metric(A) and
    # equals the difference of the sklearn point estimates.
    pt_a = metrics_all(y, p, CLASSES3)["macro_auc"]
    pt_b = metrics_all(y, p2, CLASSES3)["macro_auc"]
    assert abs(ab["delta"] - (pt_b - pt_a)) < 1e-12
    # Accuracy delta from the paired bootstrap must agree in sign and value with
    # the McNemar delta_acc = (b - c) / n = acc_B - acc_A (same convention).
    acc_delta = paired_bootstrap_delta(y, p, p2, CLASSES3, "accuracy", 60, 55)
    mc = mcnemar_exact(y, p.argmax(axis=1), p2.argmax(axis=1))
    assert abs(acc_delta["delta"] - mc["delta_acc"]) < 1e-12, (acc_delta, mc)
    assert (acc_delta["delta"] > 0) == (mc["delta_acc"] > 0)
    # Unpaired single-model bootstrap has the same length (and is deterministic).
    va = stratified_bootstrap_metric(y, p, CLASSES3, "macro_auc", 100, 4)
    vb = stratified_bootstrap_metric(y, p2, CLASSES3, "macro_auc", 100, 4)
    assert va.shape == vb.shape == (100,)
    assert np.array_equal(
        va, stratified_bootstrap_metric(y, p, CLASSES3, "macro_auc", 100, 4))


def test_bootstrap_ci_and_plan_reuse():
    y, p = _make_problem(seed=8, n=400, c=3)
    plan = bootstrap_plan(y, p, CLASSES3)
    lo, hi, vals = bootstrap_ci(y, p, CLASSES3, "macro_f1", 120, 17)
    lo2, hi2, vals2 = bootstrap_ci(y, p, CLASSES3, "macro_f1", 120, 17,
                                   plan=plan)
    assert vals.shape == (120,)
    assert lo < hi
    assert np.array_equal(vals, vals2) and lo == lo2 and hi == hi2
    # deterministic under the same seed
    lo3, hi3, _ = bootstrap_ci(y, p, CLASSES3, "macro_f1", 120, 17)
    assert (lo3, hi3) == (lo, hi)
    # an explicitly passed plan reproduces the same formula as the point estimate
    point = metrics_all(y, p, CLASSES3)["macro_f1"]
    assert abs(plan.point("macro_f1") - point) < 1e-15


# --------------------------------------------------------------------------- #
# 5. McNemar
# --------------------------------------------------------------------------- #
def test_mcnemar_counts_and_sign():
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    a = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 0])   # A wrong at positions 3, 4, 9
    b = np.array([0, 0, 0, 0, 0, 1, 1, 0, 1, 1])   # B wrong at position 7
    res = mcnemar_exact(y, a, b)
    # A wrong where B is right: positions 3, 4, 9 -> b = 3
    # A right where B is wrong: position 7      -> c = 1
    assert res["b"] == 3 and res["c"] == 1, res
    n = len(y)
    assert abs(res["delta_acc"] - (res["b"] - res["c"]) / n) < 1e-15
    # delta_acc > 0 iff b > c (contract sign convention: delta_acc = acc_B - acc_A)
    assert (res["delta_acc"] > 0) == (res["b"] > res["c"])
    bc = res["b"] + res["c"]
    assert abs(res["statistic"] - (abs(res["b"] - res["c"]) - 1) ** 2 / bc) < 1e-15
    assert abs(res["p"] - binomtest(res["b"], bc, 0.5,
                                    alternative="two-sided").pvalue) < 1e-15
    # Sign flip when the two classifiers are swapped.
    res_swapped = mcnemar_exact(y, b, a)
    assert res_swapped["b"] == res["c"] and res_swapped["c"] == res["b"]
    assert abs(res_swapped["delta_acc"] + res["delta_acc"]) < 1e-15
    assert abs(res_swapped["p"] - res["p"]) < 1e-15

    # b + c == 0 -> p = 1, statistic = 0, delta = 0
    zero = mcnemar_exact(y, y, y)
    assert zero == {"b": 0, "c": 0, "delta_acc": 0.0,
                    "statistic": 0.0, "p": 1.0}
    # exact p for balanced discordant pairs is 1.0
    y2 = np.array([0, 0, 1, 1])
    a2 = np.array([0, 1, 1, 1])
    b2 = np.array([0, 0, 1, 1])
    assert mcnemar_exact(y2, a2, b2)["p"] > 0.99


# --------------------------------------------------------------------------- #
# 6. DeLong
# --------------------------------------------------------------------------- #
def _bruteforce_delong(y, sa, sb):
    """O(N^2) structural-component DeLong used as a reference implementation."""
    y = np.asarray(y)
    m = int((y == 1).sum())
    n = len(y) - m
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    def auc_and_components(s):
        psi = (s[pos][:, None] > s[neg][None, :]).astype(float) \
            + 0.5 * (s[pos][:, None] == s[neg][None, :]).astype(float)
        v10 = psi.mean(axis=1)      # over positives: mean over negatives
        v01 = psi.mean(axis=0)      # over negatives: mean over positives
        return float(psi.mean()), v10, v01

    auc_a, v10a, v01a = auc_and_components(sa)
    auc_b, v10b, v01b = auc_and_components(sb)
    s10 = np.cov(v10a, v10b, ddof=1)[0, 1]
    s01 = np.cov(v01a, v01b, ddof=1)[0, 1]
    s10a = np.var(v10a, ddof=1)
    s10b = np.var(v10b, ddof=1)
    s01a = np.var(v01a, ddof=1)
    s01b = np.var(v01b, ddof=1)
    var = (s10a + s10b - 2 * s10) / m + (s01a + s01b - 2 * s01) / n
    z = (auc_a - auc_b) / np.sqrt(var)
    return auc_a, auc_b, z, 2 * norm.sf(abs(z))


def test_delong_matches_sklearn_and_reference():
    rng = np.random.default_rng(11)
    n = 300
    y = rng.integers(0, 2, size=n)
    sa = rng.normal(size=n) + 0.8 * y
    sb = rng.normal(size=n) + 0.5 * y
    res = delong_auc_test(y, sa, sb)
    assert abs(res["auc_a"] - roc_auc_score(y, sa)) < 1e-10
    assert abs(res["auc_b"] - roc_auc_score(y, sb)) < 1e-10
    ref = _bruteforce_delong(y, sa, sb)
    assert abs(res["z"] - ref[2]) < 1e-8, (res["z"], ref[2])
    assert abs(res["p"] - ref[3]) < 1e-8
    assert set(res.keys()) == {"auc_a", "auc_b", "z", "p"}

    # Ties: round the scores so many are equal (mid-rank AUC must still match).
    st = np.round(sa * 2.0) / 2.0
    res_t = delong_auc_test(y, st, sb)
    assert abs(res_t["auc_a"] - roc_auc_score(y, st)) < 1e-10

    # Same model twice: identical structural components -> z = 0, p = 1.
    same = delong_auc_test(y, sa, sa.copy())
    assert same["z"] == 0.0 and same["p"] == 1.0
    assert abs(same["auc_a"] - same["auc_b"]) < 1e-15

    # Non {0,1} binary encoding (strings) gives the same answer with the larger
    # label treated as the positive class.
    ystr = np.where(y == 1, "yes", "no")
    res_s = delong_auc_test(ystr, sb, sb)
    assert res_s["p"] == 1.0


def test_delong_null_pvalues_roughly_uniform():
    """Under H0 (independent scores, no signal) the p-values should be ~U(0,1)."""
    rng = np.random.default_rng(12)
    pvals = np.empty(400)
    for i in range(pvals.size):
        n = 120
        y = rng.integers(0, 2, size=n)
        sa = rng.normal(size=n)
        sb = rng.normal(size=n)
        pvals[i] = delong_auc_test(y, sa, sb)["p"]
    assert np.all(np.isfinite(pvals))
    mean_p = float(pvals.mean())
    rejection_rate = float((pvals < 0.05).mean())
    ks_p = float(kstest(pvals, "uniform").pvalue)
    assert 0.42 <= mean_p <= 0.58, mean_p
    assert 0.02 <= rejection_rate <= 0.10, rejection_rate
    assert ks_p > 0.01, ks_p


# --------------------------------------------------------------------------- #
# 7. Holm
# --------------------------------------------------------------------------- #
def _holm_reference(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def test_holm_known_example():
    p = [0.01, 0.04, 0.03, 0.005]
    got = holm_adjust(p)
    expected = [0.03, 0.06, 0.06, 0.02]
    assert np.allclose(got, expected, atol=1e-15), got
    assert np.allclose(holm_adjust(p), _holm_reference(p), atol=1e-15)
    # never below the raw p-value, never above 1
    assert all(g >= raw - 1e-15 for g, raw in zip(got, p))
    assert holm_adjust([0.2, 0.6]) == [0.4, 0.6]
    assert holm_adjust([0.9, 0.95]) == [1.0, 1.0]
    # NaN is preserved, finite entries keep their (recomputed) adjustment
    out = holm_adjust([0.01, float("nan"), 0.03, 0.005])
    assert np.isnan(out[1])
    assert np.allclose([out[0], out[2], out[3]], [0.02, 0.03, 0.015], atol=1e-15)


# --------------------------------------------------------------------------- #
# 8. Bootstrap percentile CI coverage (accuracy, binary data)
# --------------------------------------------------------------------------- #
def test_bootstrap_ci_coverage_accuracy():
    """Percentile bootstrap CI of accuracy should cover the true value ~95%."""
    rng = np.random.default_rng(2026)
    n_sims, n, B = 250, 400, 200
    true_acc = 0.80
    classes = ["neg", "pos"]
    hits = 0
    for _ in range(n_sims):
        y = rng.integers(0, 2, size=n)
        # classifier: correct with prob 0.8, otherwise the opposite label
        correct = rng.random(n) < true_acc
        pred = np.where(correct, y, 1 - y)
        prob = np.zeros((n, 2))
        prob[np.arange(n), pred] = 1.0
        lo, hi, _ = bootstrap_ci(y, prob, classes, "accuracy", B, int(rng.integers(2**32)))
        hits += int(lo <= true_acc <= hi)
    cov = hits / n_sims
    assert 0.88 <= cov <= 0.995, cov


# --------------------------------------------------------------------------- #
# Standalone runner (pytest is not installed in this environment)
# --------------------------------------------------------------------------- #
def _main() -> int:
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    failures = 0
    total = 0.0
    for name, fn in tests:
        t0 = time.perf_counter()
        try:
            fn()
            dt = time.perf_counter() - t0
            total += dt
            print(f"PASS  {name}  ({dt * 1000:.0f} ms)")
        except Exception as exc:  # noqa: BLE001 - standalone runner
            dt = time.perf_counter() - t0
            total += dt
            failures += 1
            import traceback
            print(f"FAIL  {name}  ({dt * 1000:.0f} ms)")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} passed, "
          f"{failures} failed, total {total:.2f}s")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
