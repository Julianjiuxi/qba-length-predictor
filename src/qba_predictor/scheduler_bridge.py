"""Verified predictor CSV -> existing QBA Request objects.

The engine is an optional, separate checkout. The compatibility wrapper only
supports serial calls in the process main thread; use processes for parallelism.
No labels, lengths or service-model parameters are fitted by this adapter.
"""

from copy import deepcopy
import heapq
from pathlib import Path
import threading

import numpy as np
import pandas as pd

from .artifacts import digest, file_sha256, read_json


_ENGINE_LOCK = threading.Lock()
_TIME_KEYS = ["BT_BASE_C", "BT_SLOPE_A", "BT_KNEE_B0", "BT_CONC_GAMMA", "BT_JITTER_STD", "BT_MIN"]


def read_scheduler_export(csv_path):
    path = Path(csv_path)
    meta = read_json(path.with_suffix(".meta.json"))
    if meta["schema_version"] != 1 or file_sha256(path) != meta["csv_sha256"]:
        raise ValueError("Unsupported or modified scheduler export")
    frame = pd.read_csv(path, float_precision="round_trip", dtype={"sample_id": str, "group_id": str})
    required = {"sample_id", "group_id", "input_len", "output_len", "L_star", "L_hat",
                "long_probability", "true_label", "predict_label", "run_id", "dataset_id"}
    if not required.issubset(frame.columns) or frame.empty or frame[list(required)].isna().any().any():
        raise ValueError("Missing or empty scheduler fields")
    if frame.sample_id.duplicated().any():
        raise ValueError("Duplicate sample IDs")
    for key in ["run_id", "dataset_id"]:
        if not frame[key].eq(meta[key]).all():
            raise ValueError(f"Export {key} mismatch")
    for key in ["input_len", "output_len"]:
        values = frame[key].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any() or (values != np.floor(values)).any():
            raise ValueError("Lengths must be positive integers; no implicit caps or scaling")
    definition = meta["label_definition"]
    if definition["comparison"] != "output_len > length_threshold" or definition["long_label"] != 1:
        raise ValueError("Unsupported label definition")
    scores = frame.long_probability.to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid predictor scores")
    cutoff, threshold = float(definition["length_threshold"]), float(meta["decision_threshold"])
    if not np.isfinite([cutoff, threshold]).all():
        raise ValueError("Nonfinite frozen threshold")
    expected = (frame.output_len > cutoff).astype(int)
    predicted = (scores >= threshold).astype(int)
    if (not frame.L_star.eq(expected).all() or not frame.L_hat.eq(predicted).all()
            or not frame.true_label.eq(np.where(expected, "long", "short")).all()
            or not frame.predict_label.eq(np.where(predicted, "long", "short")).all()):
        raise ValueError("Labels do not match the frozen training/validation thresholds")
    return frame, meta


def prepare_replay(csv_path, *, arrival_rate=None, arrival_seed=None, limit=None):
    frame, meta = read_scheduler_export(csv_path)
    source_rows = len(frame)
    if limit is not None:
        if not isinstance(limit, int) or limit <= 0 or limit > source_rows:
            raise ValueError("limit must be a positive integer within the export size")
        frame = frame.iloc[:limit].copy()
    if arrival_rate is None:
        if arrival_seed is not None or "arrival_time" not in frame:
            raise ValueError("Provide explicit arrival_rate and arrival_seed, or source arrival_time")
        arrivals = frame.arrival_time.to_numpy(dtype=float)
        arrival = {"kind": "provided", "units": "seconds"}
    else:
        if not np.isfinite(arrival_rate) or arrival_rate <= 0 or arrival_seed is None:
            raise ValueError("Poisson replay requires a positive rate and an explicit seed")
        arrivals = np.cumsum(np.random.default_rng(arrival_seed).exponential(1 / arrival_rate, len(frame)))
        arrival = {"kind": "synthetic_poisson", "rate_per_second": arrival_rate,
                   "seed": arrival_seed, "units": "seconds"}
    if not np.isfinite(arrivals).all() or (arrivals < 0).any() or (np.diff(arrivals) < 0).any():
        raise ValueError("Arrival times must be finite, nonnegative and ordered")
    frame = frame.reset_index(drop=True).copy()
    frame["arrival_time"] = arrivals
    protocol = {
        "schema_version": 1, "run_id": meta["run_id"], "dataset_id": meta["dataset_id"],
        "source_csv_sha256": meta["csv_sha256"], "source_rows": source_rows, "replay_rows": len(frame),
        "selection": "all rows" if limit is None else f"first {limit} rows in exported order",
        "sample_order_sha256": digest(frame.sample_id.tolist()),
        "arrival_sha256": digest(arrivals.tolist()), "arrival_process": arrival,
        "label_definition": meta["label_definition"], "decision_threshold": meta["decision_threshold"],
        "length_transform": "none", "predictor_runtime_cost_included": False,
        "label_source": "frozen per-request export; _assign_labels is bypassed",
    }
    return frame, protocol


def make_request_heap(frame, request_type):
    """Public mapping boundary; always creates fresh mutable engine requests."""
    heap = []
    for idx, row in enumerate(frame.itertuples(index=False)):
        request = request_type(id=idx, arrival_time=float(row.arrival_time),
                               prompt_len=int(row.input_len), answer_len=int(row.output_len),
                               prefill_res_token=int(row.input_len), true_label=row.true_label,
                               predict_label=row.predict_label)
        heap.append((request.arrival_time, idx, request))
    heapq.heapify(heap)
    return heap


def run_existing_engine(frame, config):
    """Run one finite trace through unmodified simulator.run and verify labels.

    Scope: serial finite-trace compatibility, not steady-state or online inference.
    The temporary generator binding, engine time constants and RNG are restored
    even if the engine fails. No thread-parallel engine use is supported.
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("QBA compatibility bridge requires the process main thread")
    if not _ENGINE_LOCK.acquire(blocking=False):
        raise RuntimeError("QBA compatibility bridge cannot run concurrently")
    try:
        from llm_in_queuing import engine, simulator
        from llm_in_queuing.types import Request

        cfg = deepcopy(config)
        if (cfg.get("steady_state") or {}).get("enabled"):
            raise ValueError("This finite-trace adapter does not yet support steady-state trimming")
        if frame.empty:
            raise ValueError("Replay needs at least one request")
        cfg["admission_number"] = len(frame)
        original = simulator.generate_heapq
        timing = {key: getattr(engine, key) for key in _TIME_KEYS}
        random_state = np.random.get_state()
        try:
            simulator.generate_heapq = lambda _: make_request_heap(frame, Request)
            for key in _TIME_KEYS:
                if key in cfg:
                    setattr(engine, key, cfg[key])
            np.random.seed(int(cfg["seed"]))
            metrics, state = simulator.run(cfg, return_state=True)
        finally:
            simulator.generate_heapq = original
            for key, value in timing.items():
                setattr(engine, key, value)
            np.random.set_state(random_state)
        completed = sorted(state.finished_queue, key=lambda request: request.id)
        if [r.id for r in completed] != list(range(len(frame))):
            raise ValueError("Engine did not finish each replay request exactly once")
        for row, request in zip(frame.itertuples(index=False), completed):
            if (request.prompt_len, request.answer_len, request.true_label, request.predict_label,
                request.arrival_time) != (row.input_len, row.output_len, row.true_label, row.predict_label,
                                          row.arrival_time):
                raise ValueError("Engine changed a replay length, label or arrival time")
        return metrics, state
    finally:
        _ENGINE_LOCK.release()
