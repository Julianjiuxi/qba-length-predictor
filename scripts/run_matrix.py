"""Run declared ablations on one frozen split. No selection from test metrics."""

import argparse
from pathlib import Path

from qba_predictor.config import load_config
from qba_predictor.training import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    for filename in args.configs:
        for seed in args.seeds:
            config = load_config(filename)
            config["seed"] = seed
            destination = Path(args.out) / f"{Path(filename).stem}_seed{seed}"
            print(f"Starting {destination}", flush=True)
            train(args.prepared, destination, config, args.device)


if __name__ == "__main__":
    main()
