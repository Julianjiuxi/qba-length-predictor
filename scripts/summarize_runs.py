"""Aggregate declared runs by experiment and dataset; never rank using test scores."""

import argparse
from pathlib import Path

import pandas as pd

from qba_predictor.artifacts import read_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists() or destination.with_suffix(".summary.csv").exists():
        raise ValueError("Summary output already exists")
    rows = []
    for path in sorted(Path(args.root).rglob("test_metrics.json")):
        meta = read_json(path.parent / "run.json")
        report = read_json(path)
        for policy, metric in report["policies"].items():
            if "accuracy" not in metric:
                continue
            rows.append(
                {
                    "experiment": meta["config"]["experiment"],
                    "dataset_id": report["dataset_id"],
                    "backend": meta["backend"],
                    "seed": meta["config"]["seed"],
                    "run_id": meta["run_id"],
                    "policy": policy,
                    **{
                        k: v
                        for k, v in metric.items()
                        if isinstance(v, (float, int)) and not isinstance(v, bool)
                    },
                }
            )
    if not rows:
        raise ValueError("No completed metrics found")
    frame = pd.DataFrame(rows)
    if frame.duplicated(["experiment", "dataset_id", "backend", "seed", "policy"]).any():
        raise ValueError("Duplicate seed/config names; use separate roots or unique experiment names")
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    columns = ["accuracy", "epsilon_sl", "epsilon_ls", "average_precision_long", "f1_long", "pred_long_ratio"]
    frame.groupby(["experiment", "dataset_id", "backend", "policy"])[columns].agg(
        ["mean", "std", "count"]
    ).to_csv(destination.with_suffix(".summary.csv"))


if __name__ == "__main__":
    main()
