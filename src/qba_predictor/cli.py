"""One CLI, separate preparation/training/inference/export stages."""

import argparse
import json
from pathlib import Path

from . import __version__
from .artifacts import file_sha256, read_json, verify_run_decision, write_json
from .config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description="QBA length predictor: positive class = long")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Group split; compute answer quantile from train only")
    prepare.add_argument("--csv", required=True)
    prepare.add_argument("--out", required=True)
    prepare.add_argument("--config")
    for name in ["train", "baseline"]:
        sub = commands.add_parser(name)
        sub.add_argument("--prepared", required=True)
        sub.add_argument("--out", required=True)
        sub.add_argument("--config")
        sub.add_argument("--seed", type=int, help="Training seed only; prepared split remains fixed")
        if name == "baseline":
            sub.add_argument("--kind", choices=["length", "tfidf"], default="length")
        else:
            sub.add_argument("--device", default="auto")
    for name in ["predict", "benchmark"]:
        sub = commands.add_parser(name)
        sub.add_argument("--run", required=True)
        sub.add_argument("--csv", required=True)
        sub.add_argument("--output", required=True)
        sub.add_argument("--device", default="auto")
        sub.add_argument("--policy")
        if name == "predict":
            sub.add_argument("--batch-size", type=int, default=32)
        else:
            sub.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
            sub.add_argument("--iterations", type=int, default=30)
            sub.add_argument("--warmup", type=int, default=3)
    export = commands.add_parser("export-scheduler")
    export.add_argument("--run", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--policy")
    audit = commands.add_parser("audit-legacy")
    audit.add_argument("--zip", required=True)
    audit.add_argument("--output", required=True)
    evaluation = commands.add_parser(
        "evaluate", help="Recompute test metrics using a frozen validation decision"
    )
    evaluation.add_argument("--run", required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.add_argument("--policy")
    evaluation.add_argument("--bootstrap", type=int, default=300)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            from .data import prepare

            result = prepare(args.csv, args.out, load_config(args.config))
        elif args.command in {"train", "baseline"}:
            config = load_config(args.config)
            if args.seed is not None:
                config["seed"] = args.seed
            if args.command == "train":
                from .training import train

                result = train(args.prepared, args.out, config, args.device)
            else:
                from .baselines import train_baseline

                result = train_baseline(args.prepared, args.out, config, args.kind)
            result = {
                "out": args.out,
                "primary_policy": config["decision"]["policy"],
                "primary_test_metrics": result[config["decision"]["policy"]],
            }
        elif args.command == "predict":
            from .inference import predict_file

            result = predict_file(args.run, args.csv, args.output, args.policy, args.device, args.batch_size)
        elif args.command == "benchmark":
            from .inference import benchmark

            result = benchmark(
                args.run,
                args.csv,
                args.output,
                args.batch_sizes,
                args.warmup,
                args.iterations,
                args.device,
                args.policy,
            )
        elif args.command == "export-scheduler":
            from .export import export_scheduler

            result = export_scheduler(args.run, args.output, args.policy)
        elif args.command == "audit-legacy":
            from .legacy import audit_legacy

            result = audit_legacy(args.zip, args.output)
            result = {"output": args.output, "evidence_label": result["evidence_label"], "n": result["n"]}
        elif args.command == "evaluate":
            import pandas as pd
            from .metrics import bootstrap_intervals, evaluate

            root = Path(args.run)
            meta, decision = read_json(root / "run.json"), read_json(root / "decision.json")
            if Path(args.output).exists():
                raise ValueError("Evaluation output already exists")
            verify_run_decision(root, meta, decision)
            if file_sha256(root / "test_predictions.csv") != meta["prediction_hashes"]["test"]:
                raise ValueError("Test prediction hash mismatch")
            selection = decision["selections"][args.policy or decision["primary_policy"]]
            if not selection["feasible"]:
                raise ValueError("Infeasible decision")
            frame = pd.read_csv(root / "test_predictions.csv", float_precision="round_trip")
            result = evaluate(
                frame.L_star,
                frame.long_probability,
                selection["threshold"],
                frame.output_len,
                meta["config"]["evaluation"]["quota_k"],
            )
            result["uncertainty"] = bootstrap_intervals(
                frame.L_star,
                frame.long_probability,
                selection["threshold"],
                frame.group_id,
                args.bootstrap,
                meta["config"]["seed"],
            )
            write_json(args.output, result)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
