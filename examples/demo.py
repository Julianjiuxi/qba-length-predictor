"""Small offline workflow using invented prompts and synthetic token counts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qba_predictor.artifacts import fresh_directory, write_json
from qba_predictor.baselines import train_baseline
from qba_predictor.config import load_config
from qba_predictor.data import prepare
from qba_predictor.export import export_scheduler
from qba_predictor.inference import predict_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/demo"))
    args = parser.parse_args()
    out = fresh_directory(args.out)
    rng = np.random.default_rng(42)
    n = 400
    lengths = rng.integers(1, 800, n)
    frame = pd.DataFrame(
        {
            "query": [
                f"Example {i}: {'explain in detail with examples' if length > 500 else 'give a brief answer'}"
                for i, length in enumerate(lengths)
            ],
            "input_len": rng.integers(8, 40, n),
            "output_len": lengths,
        }
    )
    source = out / "synthetic.csv"
    frame.to_csv(source, index=False)
    config = load_config()
    config["experiment"] = "synthetic_workflow_demo"
    config["data"].update(
        source="Invented demonstration prompts and synthetic integer lengths; seed 42",
        target_model="None; no LLM generated these synthetic lengths",
        length_tokenizer="None; artificial counts for workflow demonstration only",
    )
    config["evaluation"]["bootstrap_repeats"] = 0
    write_json(out / "demo_config.json", config)
    prepared, run = out / "prepared", out / "tfidf_run"
    prepare(source, prepared, config)
    train_baseline(prepared, run, config, kind="tfidf")
    predict_file(run, Path(__file__).with_name("prompts.csv"), out / "new_predictions.csv", device="cpu")
    export_scheduler(run, out / "scheduler.csv")
    write_json(out / "demo.json", {
        "scope": "Synthetic workflow demonstration; not a predictor-quality result",
        "training_rows_before_split": n,
        "new_prompt_predictions": "new_predictions.csv",
        "held_out_scheduler_export": "scheduler.csv",
        "backend": "tfidf",
    })
    print(f"Completed synthetic CPU demo: {out}")
    print("Inspect new_predictions.csv for new prompts and scheduler.csv for held-out labelled requests.")
    print("Use docs/QUICKSTART.md for the real DeBERTa training example.")


if __name__ == "__main__":
    main()
