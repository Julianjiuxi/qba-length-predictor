"""Export verified test labels; never silently regenerate labels inside the simulator."""

from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import file_sha256, read_json, verify_run_decision, write_json


def export_scheduler(run, output, policy=None):
    root, output = Path(run), Path(output)
    if output.exists() or output.with_suffix(".meta.json").exists():
        raise ValueError("Export already exists")
    meta, decision = read_json(root / "run.json"), read_json(root / "decision.json")
    verify_run_decision(root, meta, decision)
    path = root / "test_predictions.csv"
    if file_sha256(path) != meta["prediction_hashes"]["test"]:
        raise ValueError("Prediction file changed after evaluation")
    policy = policy or decision["primary_policy"]
    selection = decision["selections"][policy]
    if not selection["feasible"]:
        raise ValueError("Cannot export an infeasible operating point")
    frame = pd.read_csv(path, float_precision="round_trip")
    expected = (frame.output_len > decision["label_definition"]["length_threshold"]).astype(int)
    predicted = (frame.long_probability >= selection["threshold"]).astype(int)
    if not expected.eq(frame.L_star).all() or not predicted.eq(frame[f"L_hat_{policy}"]).all():
        raise ValueError("Labels disagree with frozen label/decision thresholds")
    columns = [
        "sample_id",
        "group_id",
        "input_len",
        "output_len",
        "L_star",
        "long_probability",
        "run_id",
        "dataset_id",
    ]
    if "arrival_time" in frame:
        columns.append("arrival_time")
    result = frame[columns].copy()
    result["L_hat"] = predicted
    result["true_label"] = np.where(result.L_star.eq(1), "long", "short")
    result["predict_label"] = np.where(result.L_hat.eq(1), "long", "short")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, float_format="%.17g")
    export_meta = {
        "schema_version": 1,
        "run_id": meta["run_id"],
        "dataset_id": meta["dataset_id"],
        "policy": policy,
        "decision_threshold": selection["threshold"],
        "label_definition": decision["label_definition"],
        "csv_sha256": file_sha256(output),
        "arrival_process": "provided" if "arrival_time" in result else "not provided",
        "predictor_runtime_cost_included": False,
        "integration": "Assign Request.true_label/predict_label directly. Bypass _assign_labels. Do not recompute quantiles.",
    }
    write_json(output.with_suffix(".meta.json"), export_meta)
    return export_meta
