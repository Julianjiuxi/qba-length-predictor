"""Exact tied-score operating points in O(n log n), selected on validation only."""

import numpy as np
import pandas as pd

from .metrics import validate_scores


def operating_curve(y, p):
    y, p = validate_scores(y, p)
    n_long, n_short = int(y.sum()), int((1 - y).sum())
    if not n_long or not n_short:
        raise ValueError("Threshold selection requires both classes")
    order = np.argsort(p, kind="stable")
    sorted_p, sorted_y = p[order], y[order]
    thresholds = np.unique(np.r_[0.0, 0.5, sorted_p, np.nextafter(sorted_p[-1], np.inf)])
    below = np.searchsorted(sorted_p, thresholds, side="left")
    cumulative = np.r_[0, sorted_y.cumsum()]
    fn = cumulative[below]
    tp = n_long - fn
    tn = below - fn
    fp = n_short - tn
    denom = 2 * tp + fp + fn
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "accuracy": (tp + tn) / len(y),
            "epsilon_sl": fp / n_short,
            "epsilon_ls": fn / n_long,
            "balanced_accuracy": (tn / n_short + tp / n_long) / 2,
            "f1_long": np.divide(2 * tp, denom, out=np.zeros(len(tp)), where=denom != 0),
            "pred_long_ratio": (tp + fp) / len(y),
        }
    )


def choose_threshold(curve, decision, train_long_ratio):
    policy = decision["policy"]
    for key in ["max_epsilon_ls", "max_epsilon_sl"]:
        if decision[key] is not None and not 0 <= decision[key] <= 1:
            raise ValueError(f"{key} must be null or in [0,1]")
    if decision["cost_sl"] < 0 or decision["cost_ls"] < 0:
        raise ValueError("Error costs must be nonnegative")
    candidates = curve.copy()
    if policy == "default":
        chosen = candidates[candidates.threshold.eq(0.5)].iloc[0]
    elif policy in {"accuracy", "f1_long", "balanced_accuracy"}:
        chosen = candidates.sort_values(
            [policy, "epsilon_ls", "threshold"], ascending=[False, True, False]
        ).iloc[0]
    elif policy == "prior_match":
        candidates["distance"] = abs(candidates.pred_long_ratio - train_long_ratio)
        chosen = candidates.sort_values(["distance", "threshold"], ascending=[True, False]).iloc[0]
    elif policy in {"long_miss_cap", "conditional_cost"}:
        if policy == "long_miss_cap" and decision["max_epsilon_ls"] is None:
            raise ValueError("long_miss_cap requires max_epsilon_ls")
        for cap, rate in [("max_epsilon_ls", "epsilon_ls"), ("max_epsilon_sl", "epsilon_sl")]:
            if decision[cap] is not None:
                candidates = candidates[candidates[rate] <= decision[cap] + 1e-12]
        if candidates.empty:
            return {
                "policy": policy,
                "feasible": False,
                "threshold": None,
                "reason": "No validation operating point satisfies the declared constraints",
            }
        if policy == "long_miss_cap":
            chosen = candidates.sort_values(
                ["epsilon_sl", "epsilon_ls", "threshold"], ascending=[True, True, False]
            ).iloc[0]
        else:
            candidates["risk"] = (
                decision["cost_sl"] * candidates.epsilon_sl + decision["cost_ls"] * candidates.epsilon_ls
            )
            chosen = candidates.sort_values(["risk", "threshold"], ascending=[True, False]).iloc[0]
    else:
        raise ValueError(f"Unknown threshold policy: {policy}")
    return {
        "policy": policy,
        "feasible": True,
        "threshold": float(chosen.threshold),
        "selection_split": "validation",
        "validation_operating_point": {
            k: float(chosen[k])
            for k in ["accuracy", "epsilon_sl", "epsilon_ls", "f1_long", "pred_long_ratio"]
        },
    }


def all_decisions(y, p, decision, train_long_ratio):
    curve = operating_curve(y, p)
    selections = {}
    for policy in [
        "default",
        "prior_match",
        "accuracy",
        "f1_long",
        "balanced_accuracy",
        "long_miss_cap",
        "conditional_cost",
    ]:
        spec = {**decision, "policy": policy}
        if policy == "long_miss_cap" and spec["max_epsilon_ls"] is None:
            continue
        selections[policy] = choose_threshold(curve, spec, train_long_ratio)
    if decision["policy"] not in selections:
        raise ValueError("Invalid primary decision policy")
    return selections, curve
