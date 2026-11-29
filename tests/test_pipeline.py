import numpy as np
import pandas as pd
import pytest

from qba_predictor.artifacts import load_prepared, read_json, write_json
from qba_predictor.baselines import train_baseline
from qba_predictor.export import export_scheduler
from qba_predictor.inference import Predictor, benchmark, predict_file


@pytest.mark.parametrize("kind", ["length", "tfidf"])
def test_baseline_save_reload_predict_export(prepared_data, tmp_path, kind):
    prepared, config, _ = prepared_data
    run = tmp_path / kind
    train_baseline(prepared, run, config, kind)
    test = pd.read_csv(run / "test_predictions.csv")
    predictor = Predictor(run)
    assert np.allclose(predictor.probabilities(test), test.long_probability, atol=1e-12)
    # Response/output length and gold labels never enter prediction features.
    modified = test.copy()
    modified["output_len"] = 999999
    modified["L_star"] = 1 - modified.L_star
    modified["response"] = "secret answer"
    assert np.allclose(predictor.probabilities(modified), test.long_probability, atol=1e-12)
    output = tmp_path / f"{kind}_scheduler.csv"
    export_scheduler(run, output)
    exported = pd.read_csv(output)
    assert len(exported) == len(test)
    assert exported.true_label.isin(["short", "long"]).all()
    assert np.array_equal(exported.L_hat, test[f"L_hat_{config['decision']['policy']}"])
    assert read_json(output.with_suffix(".meta.json"))["predictor_runtime_cost_included"] is False
    assert "query" not in exported
    predict_file(run, prepared / "test.csv", tmp_path / f"{kind}_new_predictions.csv")


def test_tampered_predictions_rejected(prepared_data, tmp_path):
    prepared, config, _ = prepared_data
    run = tmp_path / "run"
    train_baseline(prepared, run, config)
    with (run / "test_predictions.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="changed after evaluation"):
        export_scheduler(run, tmp_path / "bad.csv")


def test_baseline_latency_scope(prepared_data, tmp_path):
    prepared, config, _ = prepared_data
    run = tmp_path / "run"
    train_baseline(prepared, run, config)
    result = benchmark(run, prepared / "test.csv", tmp_path / "latency.json", [1, 8], 1, 3)
    assert all(r["requests_per_second"] > 0 for r in result["results"])
    assert "queueing" in result["scope"]


def test_model_tampering_rejected(prepared_data, tmp_path):
    prepared, config, _ = prepared_data
    run = tmp_path / "run"
    train_baseline(prepared, run, config)
    (run / "model" / "unexpected.txt").write_text("changed")
    with pytest.raises(ValueError, match="Model artifact hash mismatch"):
        Predictor(run)


def test_changing_test_labels_cannot_change_decision(prepared_data, tmp_path):
    from qba_predictor.evaluation import finish_run

    path, config, _ = prepared_data
    dataset, frames = load_prepared(path)
    probabilities = {s: 0.1 + 0.8 * frames[s].L_star.to_numpy() for s in ["validation", "test"]}
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    meta = {"run_id": "controlled_test"}
    finish_run(first, frames, probabilities, dataset, config, meta.copy())
    altered = {k: v.copy() for k, v in frames.items()}
    altered["test"]["L_star"] = 1 - altered["test"].L_star
    finish_run(second, altered, probabilities, dataset, config, meta.copy())
    assert read_json(first / "decision.json") == read_json(second / "decision.json")
    assert read_json(first / "test_metrics.json") != read_json(second / "test_metrics.json")


def test_threshold_cannot_change_after_validation(prepared_data, tmp_path):
    prepared, config, _ = prepared_data
    run = tmp_path / "run"
    train_baseline(prepared, run, config)
    decision = read_json(run / "decision.json")
    decision["selections"][decision["primary_policy"]]["threshold"] = 0.1234567
    write_json(run / "decision.json", decision)
    with pytest.raises(ValueError, match="Decision changed"):
        Predictor(run)
    with pytest.raises(ValueError, match="Decision changed"):
        export_scheduler(run, tmp_path / "altered.csv")


def test_q70_data_cannot_train_as_q85(prepared_data, tmp_path):
    prepared, config, _ = prepared_data
    config["data"]["quantile"] = 0.7
    with pytest.raises(ValueError, match="quantile differs"):
        train_baseline(prepared, tmp_path / "mismatch", config)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_csv_preserves_ties_and_nextafter_decisions(prepared_data, tmp_path, dtype):
    from qba_predictor.evaluation import finish_run

    prepared, config, _ = prepared_data
    dataset, frames = load_prepared(prepared)
    score = float(np.float32(0.5013629))
    probabilities = {
        split: np.full(len(frames[split]), score, dtype=dtype)
        for split in ["validation", "test"]
    }
    run = tmp_path / "tied_scores"
    run.mkdir()
    finish_run(run, frames, probabilities, dataset, config, {
        "run_id": "tied_scores", "dataset_id": dataset["dataset_id"], "config": config,
    })
    decision = read_json(run / "decision.json")
    frame = pd.read_csv(run / "test_predictions.csv", float_precision="round_trip")
    assert np.array_equal(frame.long_probability, probabilities["test"].astype(np.float64))
    # The miss cap includes the tie; accuracy selects the all-short point just above it.
    for policy, expected_label in [("long_miss_cap", 1), ("accuracy", 0)]:
        threshold = decision["selections"][policy]["threshold"]
        assert threshold == (score if expected_label else np.nextafter(score, np.inf))
        assert frame[f"L_hat_{policy}"].eq(expected_label).all()
        output = tmp_path / f"{policy}.csv"
        export_scheduler(run, output, policy)
        exported = pd.read_csv(output, float_precision="round_trip")
        assert exported.L_hat.eq(expected_label).all()
        assert np.array_equal(exported.long_probability, frame.long_probability)


@pytest.mark.parametrize("above_tie", [False, True])
def test_predict_file_preserves_frozen_threshold_boundary(tmp_path, monkeypatch, above_tie):
    from qba_predictor import inference

    score = float(np.float32(0.5013629))

    class FixedPredictor:
        threshold = np.nextafter(score, np.inf) if above_tie else score
        meta = {"run_id": "boundary", "dataset_id": "synthetic"}
        decision = {"label_definition": {"length_threshold": 85}}
        policy = "accuracy"

        def __init__(self, *args):
            pass

        def synchronize(self):
            pass

        def probabilities(self, frame, batch_size):
            return np.full(len(frame), score, dtype=np.float32)

    monkeypatch.setattr(inference, "Predictor", FixedPredictor)
    source, output = tmp_path / "input.csv", tmp_path / "prediction.csv"
    pd.DataFrame({"query": ["synthetic prompt"]}).to_csv(source, index=False)
    predict_file("unused", source, output)
    frame = pd.read_csv(output, float_precision="round_trip")
    assert frame.long_probability.eq(score).all()
    assert frame.L_hat.eq(0 if above_tie else 1).all()
    metadata = read_json(output.with_suffix(".meta.json"))
    assert frame.L_hat.eq((frame.long_probability >= metadata["threshold"]).astype(int)).all()
