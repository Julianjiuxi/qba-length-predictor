import importlib.util
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qba_predictor.artifacts import file_sha256, write_json
from qba_predictor.scheduler_bridge import (
    make_request_heap, prepare_replay, read_scheduler_export, run_existing_engine,
)


@pytest.fixture
def export_file(tmp_path):
    path = tmp_path / "scheduler.csv"
    frame = pd.DataFrame({
        "sample_id": ["001", "002", "003", "004"], "group_id": ["a", "b", "c", "d"],
        "input_len": [10, 8, 12, 3], "output_len": [371, 372, 800, 9],
        "long_probability": [0.5, 0.1, 0.9, 0.8], "L_star": [0, 1, 1, 0], "L_hat": [1, 0, 1, 1],
        "true_label": ["short", "long", "long", "short"],
        "predict_label": ["long", "short", "long", "long"],
        "run_id": "test_run", "dataset_id": "test_dataset",
    })
    frame.to_csv(path, index=False, float_format="%.17g")
    meta = {"schema_version": 1, "csv_sha256": file_sha256(path), "run_id": "test_run",
            "dataset_id": "test_dataset", "decision_threshold": 0.5,
            "label_definition": {"comparison": "output_len > length_threshold", "long_label": 1,
                                 "length_threshold": 371, "fit_split": "train"}}
    write_json(path.with_suffix(".meta.json"), meta)
    return path, meta


def test_explicit_arrivals_and_frozen_labels_survive_prefix(export_file):
    path, _ = export_file
    with pytest.raises(ValueError, match="explicit arrival"):
        prepare_replay(path)
    first, protocol = prepare_replay(path, arrival_rate=8, arrival_seed=17, limit=3)
    second, repeated = prepare_replay(path, arrival_rate=8, arrival_seed=17, limit=3)
    assert first.equals(second) and protocol == repeated
    assert first.sample_id.tolist() == ["001", "002", "003"]
    assert first.L_star.tolist() == [0, 1, 1]  # A subset Q85 would incorrectly label 372 short.
    assert first.L_hat.tolist() == [1, 0, 1]  # Score ties at the frozen threshold stay positive.
    one, two = make_request_heap(first, SimpleNamespace), make_request_heap(first, SimpleNamespace)
    one[0][2].prefill_res_token = 0
    assert two[0][2].prefill_res_token == 10
    assert two[1][2].true_label == "long" and two[1][2].predict_label == "short"


def test_hash_and_frozen_labels_are_both_checked(export_file):
    path, meta = export_file
    frame = pd.read_csv(path)
    frame.loc[0, "L_hat"] = 0
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="modified scheduler export"):
        read_scheduler_export(path)
    meta["csv_sha256"] = file_sha256(path)
    write_json(path.with_suffix(".meta.json"), meta)
    with pytest.raises(ValueError, match="frozen training/validation"):
        read_scheduler_export(path)


def test_provided_arrivals_are_preserved(export_file):
    path, meta = export_file
    frame = pd.read_csv(path)
    frame["arrival_time"] = [0.0, 0.0, 2.0, 5.0]
    frame.to_csv(path, index=False)
    meta["csv_sha256"] = file_sha256(path)
    write_json(path.with_suffix(".meta.json"), meta)
    replay, protocol = prepare_replay(path)
    assert replay.arrival_time.tolist() == [0, 0, 2, 5]
    assert protocol["arrival_process"]["kind"] == "provided"


def test_thread_parallel_engine_calls_are_rejected():
    errors = []

    def worker():
        try:
            run_existing_engine(pd.DataFrame(), {})
        except RuntimeError as error:
            errors.append(str(error))

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert errors == ["QBA compatibility bridge requires the process main thread"]


def test_engine_bindings_and_rng_restore_after_failure(export_file, monkeypatch):
    if importlib.util.find_spec("llm_in_queuing") is None:
        pytest.skip("Optional QBA checkout is not installed")
    from llm_in_queuing import engine, simulator

    frame, _ = prepare_replay(export_file[0], arrival_rate=8, arrival_seed=17)
    original, constant = simulator.generate_heapq, engine.BT_BASE_C
    random_state = np.random.get_state()

    def fail(config, return_state):
        assert simulator.generate_heapq is not original
        assert engine.BT_BASE_C == 0.123
        raise RuntimeError("deliberate engine failure")

    monkeypatch.setattr(simulator, "run", fail)
    with pytest.raises(RuntimeError, match="deliberate engine failure"):
        run_existing_engine(frame, {"seed": 12, "BT_BASE_C": 0.123})
    assert simulator.generate_heapq is original and engine.BT_BASE_C == constant
    restored = np.random.get_state()
    assert random_state[0] == restored[0] and np.array_equal(random_state[1], restored[1])
    assert random_state[2:] == restored[2:]
