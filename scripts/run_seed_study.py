"""Detached, sequential training of a declared seed list on one frozen dataset.

The JSON plan names existing/new jobs explicitly. Completed jobs are reused;
partial jobs are never overwritten. No test-based selection across seeds.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from qba_predictor.artifacts import (
    digest, directory_hashes, file_sha256, load_prepared, read_json,
    verify_run_decision, write_json,
)


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    write_json(temp, value)
    temp.replace(path)


def scientific_config(config):
    result = deepcopy(config)
    result.pop("seed")
    result.pop("experiment")
    return result


def validate_plan(plan):
    seeds = [item["seed"] for item in plan["jobs"]]
    if seeds != plan["seeds"] or len(set(seeds)) != len(seeds):
        raise ValueError("Jobs must match the unique, predeclared seed list")
    if len({str(Path(item['job']).resolve()) for item in plan["jobs"]}) != len(seeds):
        raise ValueError("Each seed must use a separate job directory")
    base = read_json(Path(plan["reference_job"]) / "runtime_config.json")
    for item in plan["jobs"]:
        job = Path(item["job"])
        config, spec = read_json(job / "runtime_config.json"), read_json(job / "job.json")
        if config["seed"] != item["seed"] or scientific_config(config) != scientific_config(base):
            raise ValueError("Only training seed and experiment name may differ")
        if spec["dataset_id"] != plan["dataset_id"]:
            raise ValueError("Dataset identity differs between jobs")
        if Path(spec["prepared"]).resolve() != Path(plan["prepared"]).resolve():
            raise ValueError("Prepared data path differs between jobs")
        if Path(spec["repository"]).resolve() != Path(plan["repository"]).resolve():
            raise ValueError("Training repository differs between jobs")
        if file_sha256(job / "runtime_config.json") != spec["config_sha256"]:
            raise ValueError("Job config changed after declaration")
        if spec["source_hashes"] != plan["training_source_hashes"]:
            raise ValueError("Training source differs from reference seed")
    return base


def verify_sources(plan):
    source = Path(plan["repository"]) / "src/qba_predictor"
    for name, expected in plan["training_source_hashes"].items():
        if file_sha256(source / name) != expected:
            raise ValueError(f"Training source changed: {name}")


def collect_results(plan, study):
    rows, predictions, reference = [], [], None
    metrics = ["accuracy", "epsilon_sl", "epsilon_ls", "recall_long", "precision_long",
               "f1_long", "balanced_accuracy", "roc_auc", "average_precision_long", "pred_long_ratio"]
    for item in plan["jobs"]:
        job, seed = Path(item["job"]), item["seed"]
        run = job / "result"
        meta, decision = read_json(run / "run.json"), read_json(run / "decision.json")
        if meta["dataset_id"] != plan["dataset_id"] or meta["config"]["seed"] != seed:
            raise ValueError("Completed run identity mismatch")
        if scientific_config(meta["config"]) != scientific_config(read_json(job / "runtime_config.json")):
            raise ValueError("Completed run configuration mismatch")
        verify_run_decision(run, meta, decision)
        if directory_hashes(run / "model") != meta["model_files"]:
            raise ValueError("Model checkpoint hash mismatch")
        for split in ["validation", "test"]:
            if file_sha256(run / f"{split}_predictions.csv") != meta["prediction_hashes"][split]:
                raise ValueError("Prediction hash mismatch")
        export = read_json(run / "scheduler.meta.json")
        if file_sha256(run / "scheduler.csv") != export["csv_sha256"]:
            raise ValueError("Scheduler export hash mismatch")
        policy = decision["primary_policy"]
        report = read_json(study / f"seed{seed}_primary_evaluation.json")
        frame = pd.read_csv(run / "test_predictions.csv", float_precision="round_trip")
        identity = frame[["sample_id", "group_id", "input_len", "output_len", "L_star"]]
        if reference is not None and not identity.equals(reference):
            raise ValueError("Test sample order or labels differ across seeds")
        reference = identity
        rows.append({"seed": seed, "run_id": meta["run_id"], "dataset_id": meta["dataset_id"],
                     "best_epoch": meta.get("best_epoch"), "policy": policy,
                     "threshold": decision["selections"][policy]["threshold"],
                     **{key: report[key] for key in metrics}})
        predictions.append(frame.long_probability.to_numpy())
    table = pd.DataFrame(rows)
    table.to_csv(study / "per_seed_metrics.csv", index=False)
    summary = {
        "seeds": plan["seeds"], "n_seeds": len(rows), "dataset_id": plan["dataset_id"],
        "config_digest_excluding_seed_and_name": digest(scientific_config(read_json(
            Path(plan["reference_job"]) / "runtime_config.json"))),
        "aggregation": "All declared seeds; arithmetic mean and sample standard deviation (ddof=1)",
        "uncertainty_scope": "Across-training-seed SD; per-seed group bootstrap is saved separately",
        "selection": "Per-seed checkpoint and threshold selected on validation only; no best test seed",
        "metrics": {key: {"mean": float(table[key].mean()), "std": float(table[key].std(ddof=1)),
                          "min": float(table[key].min()), "max": float(table[key].max())}
                    for key in metrics},
        "completed_at_utc": now(),
    }
    write_json(study / "summary.json", summary)
    np.savez_compressed(study / "plot_data.npz", seeds=np.asarray(plan["seeds"]),
                        probabilities=np.stack(predictions),
                        thresholds=table.threshold.to_numpy(), y_true=reference.L_star.to_numpy(),
                        sample_ids=reference.sample_id.to_numpy(dtype=str),
                        group_ids=reference.group_id.to_numpy(dtype=str),
                        input_len=reference.input_len.to_numpy(), output_len=reference.output_len.to_numpy())


def run_study(study):
    import fcntl

    plan = read_json(study / "plan.json")
    lock = Path(plan["lock_file"]).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (study / "status.json").exists():
        raise ValueError("Study has already started; inspect it instead of overwriting status")
    state = {"state": "validating", "pid": os.getpid(), "started_at_utc": now(),
             "seeds": plan["seeds"], "completed_seeds": [], "current_seed": None}

    def save(**fields):
        state.update(updated_at_utc=now(), **fields)
        atomic(study / "status.json", state)

    def execute(command, log_path):
        with log_path.open("a", encoding="utf-8") as log:
            child = subprocess.Popen(command, cwd=plan["repository"], stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT)
            save(child_pid=child.pid)
            while child.poll() is None:
                save()
                time.sleep(5)
            if child.returncode:
                raise RuntimeError(f"Child exit {child.returncode}; see {log_path}")
        save(child_pid=None)

    try:
        save()
        validate_plan(plan)
        verify_sources(plan)
        dataset, _ = load_prepared(plan["prepared"])
        if dataset["dataset_id"] != plan["dataset_id"]:
            raise ValueError("Frozen prepared dataset changed")
        for item in plan["jobs"]:
            job, seed = Path(item["job"]), item["seed"]
            save(current_seed=seed, current_job=str(job))
            if item["reuse_completed"]:
                status = read_json(job / "status.json")
                if status["state"] != "complete" or status["training_exit_code"] != 0:
                    raise ValueError("Reference job is not complete")
                print(f"Reusing completed seed {seed}: {job}", flush=True)
            else:
                verify_sources(plan)
                if (job / "result").exists():
                    raise ValueError("Refusing to replace existing or partial training output")
                save(state="training")
                print(f"Starting seed {seed}: {job}", flush=True)
                execute([sys.executable, "-u", plan["single_run_supervisor"], "--job", str(job)],
                        job / "training.log")
            status = read_json(job / "status.json")
            if status["state"] != "complete" or status.get("export_exit_code") != 0:
                raise ValueError("Training or frozen-label export did not complete")
            save(completed_seeds=[*state["completed_seeds"], seed])
        # Keep the GPU training queue uninterrupted; CPU uncertainty analysis follows.
        for item in plan["jobs"]:
            seed, run = item["seed"], Path(item["job"]) / "result"
            save(state="evaluating", current_seed=seed, current_job=item["job"])
            execute([sys.executable, "-u", "-m", "qba_predictor", "evaluate", "--run", str(run),
                     "--output", str(study / f"seed{seed}_primary_evaluation.json"),
                     "--bootstrap", str(plan["bootstrap_repeats"])], study / "evaluation.log")
        save(state="aggregating", current_seed=None, current_job=None)
        collect_results(plan, study)
        save(state="complete", finished_at_utc=now())
        print(f"All declared seeds completed: {study}", flush=True)
    except BaseException as exc:
        save(state="failed", error_type=type(exc).__name__, error=str(exc), finished_at_utc=now())
        raise


def show(study):
    plan = read_json(study / "plan.json")
    state = read_json(study / "status.json") if (study / "status.json").exists() else {}
    print(f"Study: {study}\nState: {state.get('state', 'not started')} | PID {state.get('pid')}")
    for item in plan["jobs"]:
        job = Path(item["job"])
        status = read_json(job / "status.json") if (job / "status.json").exists() else {}
        progress_path = job / "result/progress.json"
        p = read_json(progress_path) if progress_path.exists() else {}
        gpu = status.get("gpu", {})
        print(f"seed {item['seed']}: {status.get('state', 'queued')} | {p.get('phase', '-')} | "
              f"epoch {p.get('epoch', 0)}/{p.get('epochs', 3)} | "
              f"training {p.get('train_progress_percent', 0):.2f}% | "
              f"GPU {gpu.get('utilization_percent', '-')}% | VRAM {gpu.get('used_mib', '-')} MiB")
    if state.get("error"):
        print("ERROR: " + state["error"])
    print("Logs and summary: " + str(study))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--watch", type=float, default=0)
    args = parser.parse_args()
    if args.show or args.watch:
        try:
            while True:
                if args.watch and sys.stdout.isatty():
                    print("\033[2J\033[H", end="")
                show(args.study)
                if not args.watch:
                    break
                time.sleep(max(1, args.watch))
        except KeyboardInterrupt:
            print("Viewer stopped; background training continues.")
    else:
        run_study(args.study.resolve())


if __name__ == "__main__":
    main()
