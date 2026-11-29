import numpy as np
import pytest

from qba_predictor.config import load_config
from qba_predictor.decisions import choose_threshold, operating_curve
from qba_predictor.metrics import bootstrap_intervals, confusion_metrics, evaluate


def test_error_directions_match_handoff_counts():
    y = np.r_[np.zeros(7025), np.ones(2974)]
    pred = np.r_[np.zeros(6275), np.ones(750), np.zeros(1127), np.ones(1847)]
    metrics = confusion_metrics(y, pred)
    assert metrics["epsilon_sl"] == pytest.approx(750 / 7025)
    assert metrics["epsilon_ls"] == pytest.approx(1127 / 2974)
    assert metrics["accuracy"] == pytest.approx(8122 / 9999)


def test_exact_curve_matches_bruteforce_with_ties_and_endpoints():
    y = np.array([0, 1, 0, 1, 1, 0])
    p = np.array([0.0, 0.0, 0.5, 0.5, 1.0, 1.0])
    curve = operating_curve(y, p)
    for row in curve.to_dict("records"):
        direct = confusion_metrics(y, p >= row["threshold"])
        for key in ["tn", "fp", "fn", "tp", "epsilon_sl", "epsilon_ls", "accuracy"]:
            assert row[key] == pytest.approx(direct[key])
    assert curve.iloc[-1].pred_long_ratio == 0
    assert curve.iloc[0].pred_long_ratio == 1


def test_cap_selection_and_infeasibility():
    decision = load_config()["decision"]
    curve = operating_curve([0, 0, 1, 1], [0.2, 0.4, 0.3, 0.9])
    selected = choose_threshold(curve, decision, 0.5)
    assert selected["feasible"]
    assert selected["validation_operating_point"]["epsilon_ls"] <= 0.4
    strict = {**decision, "max_epsilon_ls": 0.0, "max_epsilon_sl": 0.0}
    assert not choose_threshold(curve, strict, 0.5)["feasible"]


def test_undefined_rates_and_invalid_inputs():
    metrics = evaluate([0, 0], [0.1, 0.2], 0.5)
    assert metrics["epsilon_ls"] is None and metrics["precision_long"] is None
    assert metrics["chi_pred_count_ratio"] is None
    with pytest.raises(ValueError):
        evaluate([0, 1], [0.2, np.nan], 0.5)
    with pytest.raises(ValueError):
        operating_curve([0, 0], [0.2, 0.3])


def test_bootstrap_cluster_sampling_reproducible():
    a = bootstrap_intervals([0, 0, 1, 1], [0.1, 0.1, 0.4, 0.4], 0.5, ["a", "a", "b", "b"], 100, 42)
    b = bootstrap_intervals([0, 0, 1, 1], [0.1, 0.1, 0.4, 0.4], 0.5, ["a", "a", "b", "b"], 100, 42)
    assert a == b
    assert a["intervals"]["epsilon_ls"]["upper"] == 1.0


def test_length_weighted_misses_are_not_count_misses():
    metrics = evaluate([0, 1, 1], [0.1, 0.2, 0.9], 0.5, [10, 100, 1000])
    assert metrics["epsilon_ls"] == 0.5
    assert metrics["long_token_miss_fraction"] == pytest.approx(100 / 1100)
