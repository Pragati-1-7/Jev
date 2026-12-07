"""
jev_cot.lab.stats
=================
Statistics: paired bootstrap confidence intervals, Wilcoxon signed-rank tests,
calibration (ECE, Brier, reliability bins) and classification metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def paired_test(
    a: np.ndarray,
    b: np.ndarray,
    *,
    alternative: str = "two-sided",
    n_boot: int = 4000,
    seed: int = 7,
) -> dict[str, Any]:
    """
    Compare paired samples (same tasks). Reports mean(b - a), a 95% bootstrap
    CI of that difference, the relative change, and a Wilcoxon signed-rank p.
    ``alternative`` follows scipy: 'less' tests b < a.
    """
    from scipy.stats import wilcoxon

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        p = float(wilcoxon(b, a, alternative=alternative, zero_method="zsplit").pvalue)
    except ValueError:
        p = 1.0
    base = float(np.mean(a))
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    return {
        "mean_a": base,
        "mean_b": float(np.mean(b)),
        "diff": float(np.mean(d)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "rel_change": float(np.mean(d) / base) if base else 0.0,
        "p_value": p,
        "cohens_dz": float(np.mean(d) / sd) if sd > 0 else 0.0,
        "n": len(d),
    }


def mean_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 11) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def calibration_report(proba: np.ndarray, y_idx: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Top-label ECE/MCE, multiclass Brier, NLL and reliability-diagram bins."""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_idx).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    ece = 0.0
    mce = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i else (conf >= lo) & (conf <= hi)
        n = int(mask.sum())
        if n == 0:
            bins.append({"lo": lo, "hi": hi, "n": 0, "confidence": None, "accuracy": None})
            continue
        acc = float(correct[mask].mean())
        c = float(conf[mask].mean())
        gap = abs(acc - c)
        ece += gap * n / len(conf)
        mce = max(mce, gap)
        bins.append({"lo": float(lo), "hi": float(hi), "n": n, "confidence": c, "accuracy": acc})
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y_idx)), y_idx] = 1
    brier = float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))
    nll = float(-np.mean(np.log(np.clip(proba[np.arange(len(y_idx)), y_idx], 1e-9, 1))))
    hist, _ = np.histogram(conf, bins=20, range=(0, 1))
    return {
        "ece": float(ece),
        "mce": float(mce),
        "brier": brier,
        "nll": nll,
        "accuracy": float(correct.mean()),
        "mean_confidence": float(conf.mean()),
        "bins": bins,
        "confidence_hist": hist.tolist(),
    }


def classification_report(
    y_true: list[str], y_pred: list[str], classes: tuple[str, ...]
) -> dict[str, Any]:
    k = len(classes)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        if t in classes and p in classes:
            cm[classes.index(t), classes.index(p)] += 1
    per = {}
    f1s = []
    for i, c in enumerate(classes):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "support": int(cm[i, :].sum()),
        }
        if cm[i, :].sum():
            f1s.append(f1)
    acc = float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0
    return {
        "classes": list(classes),
        "confusion": cm.tolist(),
        "per_class": per,
        "accuracy": acc,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
    }
