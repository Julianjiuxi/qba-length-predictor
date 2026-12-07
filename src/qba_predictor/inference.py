"""Load a self-contained run and apply its frozen operating point."""

from __future__ import annotations

import time
from pathlib import Path


from .artifacts import directory_hashes, file_sha256, read_json, verify_run_decision, write_json


class Predictor:
    def __init__(self, run, policy=None, device="auto"):
        self.root = Path(run)
        self.meta = read_json(self.root / "run.json")
        self.config = read_json(self.root / "config.json")
        self.decision = read_json(self.root / "decision.json")
        verify_run_decision(self.root, self.meta, self.decision)
        if self.config != self.meta["config"]:
            raise ValueError("Run preprocessing/configuration changed after training")
        if directory_hashes(self.root / "model") != self.meta["model_files"]:
            raise ValueError("Model artifact hash mismatch")
        self.policy = policy or self.decision["primary_policy"]
        selection = self.decision["selections"][self.policy]
        if not selection["feasible"]:
            raise ValueError(f"Selected policy is infeasible on validation: {self.policy}")
        self.threshold = selection["threshold"]
        self.backend = self.meta["backend"]
        if self.backend == "transformer":
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.device = (
                torch.device("cuda" if torch.cuda.is_available() else "cpu")
                if device == "auto"
                else torch.device(device)
            )
            from .training import runtime_precision

            # Training precision is provenance, not a CPU deployment requirement.
            # Keep the frozen run unchanged and record the effective inference
            # precision in each new prediction/benchmark artifact.
            requested_precision = self.config["training"]["precision"]
            self.precision = runtime_precision(
                "fp32" if self.device.type == "cpu" else requested_precision, self.device
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.root / "model", local_files_only=True, use_fast=self.config["model"]["use_fast"]
            )
            self.model = (
                AutoModelForSequenceClassification.from_pretrained(self.root / "model", local_files_only=True)
                .to(self.device)
                .eval()
            )
        else:
            import joblib

            # Load only your own run artifacts; joblib is not a safe interchange format for untrusted models.
            self.model = joblib.load(self.root / "model" / "baseline.joblib")

    def synchronize(self):
        if self.backend == "transformer" and self.device.type == "cuda":
            import torch

            torch.cuda.synchronize(self.device)

    def probabilities(self, frame, batch_size=32):
        if len(frame) == 0 or batch_size < 1:
            raise ValueError("Nonempty input and positive batch_size required")
        if self.backend != "transformer":
            from .baselines import baseline_inputs

            return self.model.predict_proba(baseline_inputs(frame, self.backend))[:, 1]
        from torch.utils.data import DataLoader
        from .encoding import DynamicCollator, EncodedDataset, encode_prompts
        from .training import forward_probabilities

        mc = self.config["model"]
        encoded, _ = encode_prompts(
            self.tokenizer, frame["query"].astype(str).tolist(), mc["max_length"], mc["truncation"]
        )
        loader = DataLoader(
            EncodedDataset(encoded),
            batch_size=batch_size,
            collate_fn=DynamicCollator(self.tokenizer, 8 if self.device.type == "cuda" else None),
        )
        return forward_probabilities(self.model, loader, self.device, self.precision)


def predict_file(run, csv_path, output, policy=None, device="auto", batch_size=32):
    output = Path(output)
    if output.exists() or output.with_suffix(".meta.json").exists():
        raise ValueError("Prediction output already exists")
    predictor = Predictor(run, policy, device)
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(csv_path)
    if (
        "query" not in frame
        or frame["query"].isna().any()
        or frame["query"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Input must contain nonempty query strings")
    predictor.synchronize()
    start = time.perf_counter()
    p = predictor.probabilities(frame, batch_size)
    predictor.synchronize()
    elapsed = time.perf_counter() - start
    # Preserve float32 scores exactly and compare against float64 thresholds.
    p = np.asarray(p, dtype=np.float64)
    frame["long_probability"] = p
    frame["L_hat"] = (p >= predictor.threshold).astype(int)
    frame["predict_label"] = np.where(frame.L_hat.eq(1), "long", "short")
    frame["run_id"] = predictor.meta["run_id"]
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, float_format="%.17g")
    metadata = {
        "run_id": predictor.meta["run_id"],
        "dataset_id": predictor.meta["dataset_id"],
        "label_definition": predictor.decision["label_definition"],
        "policy": predictor.policy,
        "threshold": predictor.threshold,
        "csv_sha256": file_sha256(output),
        "n": len(frame),
        "batch_size": batch_size,
        "device": str(getattr(predictor, "device", "cpu")),
        "precision": getattr(predictor, "precision", None),
        "tokenize_and_predict_seconds": elapsed,
        "note": "Warm-up excluded: no. Model load excluded: yes. Batch throughput is not online latency.",
    }
    write_json(output.with_suffix(".meta.json"), metadata)
    return metadata


def benchmark(
    run, csv_path, output, batch_sizes=(1, 8, 32), warmup=3, iterations=30, device="auto", policy=None
):
    if Path(output).exists():
        raise ValueError("Benchmark output already exists")
    if warmup < 0 or iterations < 1 or any(b < 1 for b in batch_sizes):
        raise ValueError("Invalid benchmark settings")
    predictor = Predictor(run, policy=policy, device=device)
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(csv_path)
    if len(frame) < max(batch_sizes):
        raise ValueError("Benchmark input must have at least max(batch_sizes) rows")
    results = []
    for size in batch_sizes:
        timings = []
        for i in range(warmup + iterations):
            ids = (np.arange(size) + i * size) % len(frame)
            batch = frame.iloc[ids]
            predictor.synchronize()
            start = time.perf_counter()
            predictor.probabilities(batch, size)
            predictor.synchronize()
            if i >= warmup:
                timings.append(time.perf_counter() - start)
        results.append(
            {
                "batch_size": size,
                "iterations": iterations,
                "batch_latency_ms_mean": 1000 * float(np.mean(timings)),
                "batch_latency_ms_p50": 1000 * float(np.quantile(timings, 0.5)),
                "batch_latency_ms_p95": 1000 * float(np.quantile(timings, 0.95)),
                "batch_latency_ms_p99": 1000 * float(np.quantile(timings, 0.99)),
                "requests_per_second": size / float(np.mean(timings)),
            }
        )
    from .artifacts import environment

    result = {
        "environment": environment(),
        "run_id": predictor.meta["run_id"],
        "warmup_batches": warmup,
        "device": str(getattr(predictor, "device", "cpu")),
        "precision": getattr(predictor, "precision", None),
        "scope": "Tokenization + batching + transfer + forward + softmax; excludes model load, queueing and batch fill.",
        "input_sha256": file_sha256(csv_path),
        "results": results,
    }
    write_json(output, result)
    return result
