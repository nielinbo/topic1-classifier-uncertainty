# -*- coding: utf-8 -*-
"""Synthetic-data smoke report for the statistical-inference library.

Run from the project root::

    python tests/smoke_report.py

It exercises every public entry point on synthetic data (no trained checkpoints
needed) and prints a review-friendly report:

* multiclass setting (FashionMNIST-like, C = 3 vs C = 10 classes):
  all point metrics + 95% CIs (Wilson for accuracy, stratified bootstrap for the
  rest) and the paired model comparison (exact McNemar for accuracy, paired
  bootstrap for macro_f1 / macro_auc / macro_ap);
* binary setting (UCI-like): exact McNemar, fast DeLong AUC test and the Holm
  adjustment over the four-metric family.

Sign convention (unified with McNemar and the paper):
``Delta = metric(B) - metric(A)``, i.e. model B minus model A
(A = logistic regression, B = MLP; matches ``大数据实验.md``).

Numbers are synthetic -- this is a smoke test, not a result.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from metrics_and_intervals import (B_MAIN, SEED_BOOT, bootstrap_ci,
                                   metrics_all, paired_bootstrap_delta,
                                   wilson_interval)  # noqa: E402
from paired_tests import (delong_auc_test, holm_adjust,
                          mcnemar_exact)  # noqa: E402


def _synthetic_multiclass(seed=2026, n=1500, c=3):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, c, size=n)

    def model(signal, seed_):
        r = np.random.default_rng(seed_)
        logits = r.normal(size=(n, c))
        logits[np.arange(n), y] += signal
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    prob_a = model(2.2, seed + 1)   # stronger synthetic model
    prob_b = model(1.3, seed + 2)   # weaker synthetic model
    classes = [f"class{i}" for i in range(c)]
    return y, prob_a, prob_b, classes


def _synthetic_binary(seed=7, n=3000):
    y, prob_a, prob_b, classes = _synthetic_multiclass(seed=seed, n=n, c=2)
    return y, prob_a, prob_b, classes


def _fmt(x, nd=4):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def report_multiclass():
    y, pa, pb, classes = _synthetic_multiclass()
    n = len(y)
    print("=" * 78)
    print(f"[1] Multiclass synthetic data: N={n}, C={len(classes)}")
    print("=" * 78)
    res_a = metrics_all(y, pa, classes)
    res_b = metrics_all(y, pb, classes)
    print(f"{'metric':<12}{'model A':>10}{'model B':>10}{'delta(B-A)':>12}")
    for name in ("accuracy", "macro_f1", "macro_auc", "macro_ap", "kappa"):
        print(f"{name:<12}{_fmt(res_a[name]):>10}{_fmt(res_b[name]):>10}"
              f"{_fmt(res_b[name] - res_a[name]):>12}")

    print("\nPer-class table (model A):")
    print(f"{'class':<10}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for cls, row in res_a["per_class"].items():
        print(f"{cls:<10}{row['precision']:>10.4f}{row['recall']:>10.4f}"
              f"{row['f1']:>10.4f}{row['support']:>10d}")

    print("\n95% CIs (seed integer passed explicitly; production uses "
          "config.bootstrap_seed):")
    k = int(round(res_a["accuracy"] * n))
    lo, hi = wilson_interval(k, n)
    print(f"  accuracy (Wilson, A)          {_fmt(res_a['accuracy'])}  "
          f"[{_fmt(lo)}, {_fmt(hi)}]")
    print(f"  accuracy point count k/n      {k}/{n} = {k / n:.4f}")

    b_small = 300  # keep the smoke report fast
    for m in ("macro_f1", "macro_auc", "macro_ap", "kappa"):
        lo, hi, vals = bootstrap_ci(y, pa, classes, m, b_small,
                                    SEED_BOOT + 11)
        n_drop = int(np.isnan(vals).sum())
        print(f"  {m:<12} bootstrap B={b_small}  {_fmt(res_a[m])}  "
              f"[{_fmt(lo)}, {_fmt(hi)}]  dropped={n_drop}")

    print("\nPaired comparison (A vs B, same resampling indices; "
          "all deltas are Delta = metric(B) - metric(A)):")
    mc = mcnemar_exact(y, pa.argmax(axis=1), pb.argmax(axis=1))
    print(f"  accuracy   McNemar exact: b={mc['b']}, c={mc['c']}, "
          f"delta_acc(B-A)={_fmt(mc['delta_acc'])}, "
          f"chi2={_fmt(mc['statistic'])}, p={_fmt(mc['p'])}")
    for m in ("macro_f1", "macro_auc", "macro_ap"):
        out = paired_bootstrap_delta(y, pa, pb, classes, m, b_small,
                                     SEED_BOOT + 21)
        print(f"  {m:<12} paired bootstrap: delta(B-A)={_fmt(out['delta'])}, "
              f"95%CI=[{_fmt(out['ci'][0])}, {_fmt(out['ci'][1])}], "
              f"p={_fmt(out['p'])}, n_valid={out['n_valid']}")


def report_binary():
    y, pa, pb, classes = _synthetic_binary()
    n = len(y)
    print("\n" + "=" * 78)
    print(f"[2] Binary synthetic data (UCI-like): N={n}, "
          f"pos rate={y.mean():.3f}, classes={classes}")
    print("=" * 78)
    res_a = metrics_all(y, pa, classes)
    res_b = metrics_all(y, pb, classes)
    for tag, res in (("A", res_a), ("B", res_b)):
        print(f"  model {tag}: accuracy={_fmt(res['accuracy'])}, "
              f"macro_f1={_fmt(res['macro_f1'])}, "
              f"macro_auc={_fmt(res['macro_auc'])}, "
              f"macro_ap={_fmt(res['macro_ap'])}, "
              f"kappa={_fmt(res['kappa'])}")

    mc = mcnemar_exact(y, pa.argmax(axis=1), pb.argmax(axis=1))
    print(f"\n  McNemar (accuracy): b={mc['b']}, c={mc['c']}, "
          f"delta_acc(B-A)={_fmt(mc['delta_acc'])}, "
          f"chi2={_fmt(mc['statistic'])}, p={_fmt(mc['p'])}")

    dl = delong_auc_test(y, pa[:, 1], pb[:, 1])
    print(f"  DeLong (AUC): auc_a={_fmt(dl['auc_a'])}, "
          f"auc_b={_fmt(dl['auc_b'])}, "
          f"delta_auc(B-A)={_fmt(dl['auc_b'] - dl['auc_a'])}, "
          f"z(a-b)={_fmt(dl['z'])}, p={_fmt(dl['p'])}")

    b_small = 300
    raw = []
    for m in ("accuracy", "macro_f1", "macro_auc", "macro_ap"):
        if m == "accuracy":
            raw.append(mc["p"])
        elif m == "macro_auc":
            raw.append(dl["p"])
        else:
            raw.append(paired_bootstrap_delta(y, pa, pb, classes, m, b_small,
                                              SEED_BOOT + 31)["p"])
    adjusted = holm_adjust(raw)
    print("\n  Holm correction (family = accuracy, macro_f1, macro_auc, "
          "macro_ap; primary methods):")
    for m, p_raw, p_adj in zip(("accuracy", "macro_f1", "macro_auc",
                                "macro_ap"), raw, adjusted):
        print(f"    {m:<12} p_raw={_fmt(p_raw)}  p_holm={_fmt(p_adj)}")
    print("\nSmoke report finished OK.")


def main() -> int:
    report_multiclass()
    report_binary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
