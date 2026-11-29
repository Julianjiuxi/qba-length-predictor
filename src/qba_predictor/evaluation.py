"""Freeze validation decisions before evaluating any test labels."""

from pathlib import Path

import numpy as np

from .artifacts import digest, file_sha256, write_json
from .decisions import all_decisions
from .metrics import bootstrap_intervals, evaluate


def finish_run(run_dir, frames, probabilities, dataset, config, run_metadata):
    root = Path(run_dir)
    val, test = frames["validation"], frames["test"]
    # Compare and serialize in the same precision as frozen decision thresholds.
    # Float32 CSV formatting loses bits; scalar comparisons can also round a
    # nextafter threshold back onto a tied float32 score.
    probabilities = {s: np.asarray(p, dtype=np.float64) for s, p in probabilities.items()}
    val_p, test_p = probabilities["validation"], probabilities["test"]
    selections, curve = all_decisions(
        val.L_star, val_p, config["decision"], dataset["splits"]["train"]["long_ratio"]
    )
    curve.to_csv(root / "validation_operating_points.csv", index=False)
    decision = {
        "schema_version": 1,
        "dataset_id": dataset["dataset_id"],
        "run_id": run_metadata["run_id"],
        "label_definition": dataset["label_definition"],
        "primary_policy": config["decision"]["policy"],
        "specification": config["decision"],
        "selections": selections,
        "probability_calibration": "none",
        "validation_scores_sha256": digest(np.asarray(val_p, dtype=float).tolist()),
    }
    # Written before looking at test metrics; test never participates in selection.
    write_json(root / "decision.json", decision)
    run_metadata["decision_sha256"] = file_sha256(root / "decision.json")
    reports = {}
    for split in ["validation", "test"]:
        frame = frames[split].copy()
        frame["long_probability"] = probabilities[split]
        frame["dataset_id"] = dataset["dataset_id"]
        frame["run_id"] = run_metadata["run_id"]
        for policy, selection in selections.items():
            if selection["feasible"]:
                frame[f"L_hat_{policy}"] = (frame.long_probability >= selection["threshold"]).astype(int)
        frame.to_csv(root / f"{split}_predictions.csv", index=False, float_format="%.17g")
    for policy, selection in selections.items():
        if not selection["feasible"]:
            reports[policy] = selection
            continue
        threshold = selection["threshold"]
        report = evaluate(test.L_star, test_p, threshold, test.output_len, config["evaluation"]["quota_k"])
        report["validation_constraints_met"] = (
            True if policy in {"long_miss_cap", "conditional_cost"} else None
        )
        report["test_constraints_met"] = all(
            config["decision"][cap] is None or report[rate] <= config["decision"][cap]
            for cap, rate in [("max_epsilon_ls", "epsilon_ls"), ("max_epsilon_sl", "epsilon_sl")]
        )
        report["uncertainty"] = bootstrap_intervals(
            test.L_star,
            test_p,
            threshold,
            test.group_id,
            config["evaluation"]["bootstrap_repeats"],
            config["seed"],
        )
        reports[policy] = report
    write_json(
        root / "test_metrics.json",
        {
            "dataset_id": dataset["dataset_id"],
            "run_id": run_metadata["run_id"],
            "primary_policy": decision["primary_policy"],
            "note": "All test policies were fixed on validation. Do not pick a winner from this table.",
            "policies": reports,
        },
    )
    run_metadata["prediction_hashes"] = {
        s: file_sha256(root / f"{s}_predictions.csv") for s in ["validation", "test"]
    }
    run_metadata["primary_feasible"] = selections[decision["primary_policy"]]["feasible"]
    run_metadata["status"] = "complete" if run_metadata["primary_feasible"] else "constraints_infeasible"
    write_json(root / "run.json", run_metadata)
    return reports
