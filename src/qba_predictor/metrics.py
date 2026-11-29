"""Positive class = long. Undefined rates are null, never silently zero."""

from __future__ import annotations

import numpy as np


def validate_scores(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Expected equal, nonempty one-dimensional labels/scores")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Labels must be 0/1 and scores finite in [0,1]")
    return y.astype(int), p


def divide(a, b):
    return float(a / b) if b else None


def confusion_metrics(y, pred):
    y, pred = validate_scores(y, pred)
    if not np.isin(pred, [0, 1]).all():
        raise ValueError("Predictions must be binary")
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    esl, els = divide(fp, tn + fp), divide(fn, tp + fn)
    return {
        "n": len(y),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tp + tn) / len(y),
        "epsilon_sl": esl,
        "epsilon_ls": els,
        "balanced_accuracy": None if esl is None or els is None else 1 - (esl + els) / 2,
        "precision_long": divide(tp, tp + fp),
        "recall_long": divide(tp, tp + fn),
        "f1_long": divide(2 * tp, 2 * tp + fp + fn),
        "true_long_ratio": float(y.mean()),
        "pred_long_ratio": float(pred.mean()),
    }


def evaluate(y, p, threshold, lengths=None, quota_k=5):
    from sklearn.metrics import average_precision_score, roc_auc_score

    y, p = validate_scores(y, p)
    if not np.isfinite(threshold) or quota_k <= 0:
        raise ValueError("Threshold must be finite; quota_k must be positive")
    pred = (p >= threshold).astype(int)
    m = confusion_metrics(y, pred)
    m.update(
        {
            "threshold": float(threshold),
            "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            "average_precision_long": float(average_precision_score(y, p))
            if len(np.unique(y)) == 2
            else None,
            "brier_score": float(np.mean((p - y) ** 2)),
            "negative_log_likelihood": float(
                -np.mean(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
            ),
            "always_short_accuracy": float(np.mean(y == 0)),
            "quota_k": quota_k,
            "chi_pred_count_ratio": divide(np.sum(pred == 0), quota_k * np.sum(pred == 1)),
        }
    )
    # Long-probability reliability bins. These diagnose calibration; they do not calibrate scores.
    bins = np.minimum((p * 10).astype(int), 9)
    reliability, ece = [], 0.0
    for b in range(10):
        selected = bins == b
        if selected.any():
            confidence, frequency = float(p[selected].mean()), float(y[selected].mean())
            ece += selected.mean() * abs(confidence - frequency)
            reliability.append(
                {
                    "lower": b / 10,
                    "upper": (b + 1) / 10,
                    "n": int(selected.sum()),
                    "mean_score": confidence,
                    "long_fraction": frequency,
                }
            )
    m["ece_10_equal_width"] = float(ece)
    m["reliability"] = reliability
    if lengths is not None:
        lengths = np.asarray(lengths, dtype=float)
        if lengths.shape != y.shape or not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError("Invalid output lengths")
        m["long_token_miss_fraction"] = divide(lengths[(y == 1) & (pred == 0)].sum(), lengths[y == 1].sum())
        m["pred_short_long_token_fraction"] = divide(
            lengths[(y == 1) & (pred == 0)].sum(), lengths[pred == 0].sum()
        )
        m["length_by_confusion"] = {}
        for label, mask in {
            "tn": (y == 0) & (pred == 0),
            "fp": (y == 0) & (pred == 1),
            "fn": (y == 1) & (pred == 0),
            "tp": (y == 1) & (pred == 1),
        }.items():
            m["length_by_confusion"][label] = {
                "n": int(mask.sum()),
                "mean": float(lengths[mask].mean()) if mask.any() else None,
                "p95": float(np.quantile(lengths[mask], 0.95)) if mask.any() else None,
            }
    return m


def bootstrap_intervals(y, p, threshold, groups=None, repeats=300, seed=42):
    y, p = validate_scores(y, p)
    pred = (p >= threshold).astype(int)
    groups = np.asarray(groups) if groups is not None else np.arange(len(y))
    if len(groups) != len(y):
        raise ValueError("Group count mismatch")
    # Resample whole prompt/conversation clusters, preserving duplicate dependence.
    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    units = [np.asarray(ids) for ids in members.values()]
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in ["accuracy", "epsilon_sl", "epsilon_ls", "f1_long", "balanced_accuracy"]}
    for _ in range(repeats):
        ids = np.concatenate([units[i] for i in rng.integers(0, len(units), len(units))])
        metrics = confusion_metrics(y[ids], pred[ids])
        for k in samples:
            if metrics[k] is not None:
                samples[k].append(metrics[k])
    return {
        "method": "group_percentile_bootstrap",
        "level": 0.95,
        "repeats": repeats,
        "seed": seed,
        "intervals": {
            k: {
                "lower": float(np.quantile(v, 0.025)),
                "upper": float(np.quantile(v, 0.975)),
                "valid_repeats": len(v),
            }
            for k, v in samples.items()
            if v
        },
    }
