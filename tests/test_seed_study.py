from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qba_predictor.artifacts import file_sha256, read_json, write_json
from qba_predictor.baselines import train_baseline
from qba_predictor.export import export_scheduler


spec = importlib.util.spec_from_file_location(
    "seed_study_script", Path(__file__).parents[1] / "scripts/run_seed_study.py"
)
study_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study_module)


@pytest.fixture
def completed_study(prepared_data, tmp_path):
    prepared, base, manifest = prepared_data
    study = tmp_path / "study"
    study.mkdir()
    plan = {"seeds": [42, 43, 44], "jobs": [], "prepared": str(prepared),
            "dataset_id": manifest["dataset_id"], "repository": str(tmp_path),
            "training_source_hashes": {}}
    for seed in plan["seeds"]:
        job = study / f"seed{seed}"
        job.mkdir()
        config = deepcopy(base)
        config.update(seed=seed, experiment=f"tiny_seed{seed}")
        write_json(job / "runtime_config.json", config)
        write_json(job / "job.json", {
            "dataset_id": plan["dataset_id"], "prepared": str(prepared),
            "repository": str(tmp_path), "source_hashes": {},
            "config_sha256": file_sha256(job / "runtime_config.json"),
        })
        train_baseline(prepared, job / "result", config, "length")
        export_scheduler(job / "result", job / "result/scheduler.csv")
        report = read_json(job / "result/test_metrics.json")
        write_json(study / f"seed{seed}_primary_evaluation.json", report["policies"][config["decision"]["policy"]])
        plan["jobs"].append({"seed": seed, "job": str(job), "reuse_completed": seed == 42})
    plan["reference_job"] = plan["jobs"][0]["job"]
    return plan, study


def test_three_seeds_aggregate_without_selecting_best(completed_study):
    plan, study = completed_study
    study_module.validate_plan(plan)
    study_module.collect_results(plan, study)
    summary = read_json(study / "summary.json")
    assert summary["seeds"] == [42, 43, 44] and summary["n_seeds"] == 3
    table = pd.read_csv(study / "per_seed_metrics.csv")
    assert len(table) == 3
    assert summary["metrics"]["accuracy"]["mean"] == pytest.approx(table.accuracy.mean())
    assert summary["metrics"]["accuracy"]["std"] == pytest.approx(table.accuracy.std(ddof=1))
    with np.load(study / "plot_data.npz", allow_pickle=False) as data:
        assert data["probabilities"].shape[0] == 3
        assert data["sample_ids"].dtype.kind == "U"


def test_changed_hyperparameter_is_rejected(completed_study):
    plan, _ = completed_study
    job = Path(plan["jobs"][1]["job"])
    config = read_json(job / "runtime_config.json")
    config["training"]["learning_rate"] *= 2
    write_json(job / "runtime_config.json", config)
    with pytest.raises(ValueError, match="Only training seed"):
        study_module.validate_plan(plan)


def test_duplicate_seed_or_job_is_rejected(completed_study):
    plan, _ = completed_study
    plan["jobs"][1]["seed"] = 42
    with pytest.raises(ValueError, match="predeclared seed"):
        study_module.validate_plan(plan)


def test_prediction_tampering_blocks_summary(completed_study):
    plan, study = completed_study
    prediction = Path(plan["jobs"][1]["job"]) / "result/test_predictions.csv"
    with prediction.open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="Prediction hash mismatch"):
        study_module.collect_results(plan, study)
