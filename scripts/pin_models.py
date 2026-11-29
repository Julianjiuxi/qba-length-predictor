"""Resolve model branches once, before a multi-run cloud experiment."""

import argparse
from pathlib import Path

from qba_predictor.artifacts import fresh_directory, write_json
from qba_predictor.config import load_config
from qba_predictor.training import resolve_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = fresh_directory(args.out)
    cache, sources = {}, {}
    for filename in args.configs:
        config = load_config(filename)
        key = (config["model"]["name"], config["model"]["revision"])
        if key not in cache:
            cache[key] = resolve_model(*key)
        name, revision, source = cache[key]
        config["model"].update(name=name, revision=revision)
        destination = out / Path(filename).name
        if destination.exists():
            raise ValueError("Configuration basenames must be distinct")
        write_json(destination, config)
        sources[Path(filename).name] = source
    write_json(out / "model_sources.json", sources)


if __name__ == "__main__":
    main()
