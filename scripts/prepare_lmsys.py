"""Build a deterministic LMSYS first-turn subset and leakage-checked Q85 splits."""

import argparse
from pathlib import Path

from qba_predictor.artifacts import read_json
from qba_predictor.config import load_config
from qba_predictor.lmsys import build_dataset, verify_download


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, help="Verified LMSYS snapshot with download_manifest.json")
    p.add_argument("--tokenizer", required=True, help="Verified local Qwen tokenizer snapshot")
    p.add_argument("--recipe", default="configs/lmsys_50k_recipe.json")
    p.add_argument("--config", default="configs/cloud_pinned/q85_baseline.json")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    recipe = read_json(args.recipe)
    source = read_json(Path(args.source) / "download_manifest.json")
    tokenizer_source = read_json(Path(args.tokenizer) / "download_manifest.json")
    shards = verify_download(args.source, source, recipe["dataset_repo"], recipe["dataset_revision"], ".parquet")
    verify_download(args.tokenizer, tokenizer_source, recipe["length_tokenizer_repo"],
                    recipe["length_tokenizer_revision"])
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True,
                                              trust_remote_code=False, use_fast=True)
    report = build_dataset(shards, tokenizer, recipe, load_config(args.config), args.out,
                           source_manifest=source, tokenizer_manifest=tokenizer_source)
    print(f"Prepared dataset_id={report['dataset_id']}")
    print(f"Training Q85 length threshold={report['label_definition']['length_threshold']}")
    for split, details in report["splits"].items():
        print(f"{split}: {details['rows']} rows, long_ratio={details['long_ratio']:.6f}")


if __name__ == "__main__":
    main()
