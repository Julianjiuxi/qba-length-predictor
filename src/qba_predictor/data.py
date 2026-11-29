"""Train-only quantiles and leakage-resistant grouped splitting."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import digest, environment, file_sha256, fresh_directory, write_json


def normalize_prompt(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip()


def group_ids(frame, extra_column=None):
    """Connected components join equal prompts AND equal conversation IDs."""
    parent = list(range(len(frame)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    for values in [frame["query"].map(normalize_prompt)] + ([frame[extra_column]] if extra_column else []):
        seen = {}
        for i, value in enumerate(values):
            if pd.isna(value) or str(value).strip() == "":
                continue
            value = str(value)
            if value in seen:
                union(i, seen[value])
            else:
                seen[value] = i
    components = {}
    for i in range(len(frame)):
        components.setdefault(root(i), []).append(frame.iloc[i]["sample_id"])
    names = {r: digest(sorted(ids))[:24] for r, ids in components.items()}
    return [names[root(i)] for i in range(len(frame))]


def prepare(csv_path, out, config):
    d = config["data"]
    source = pd.read_csv(csv_path)
    required = [d["prompt_column"], d["input_length_column"], d["output_length_column"]]
    if d["group_column"]:
        required.append(d["group_column"])
    if any(k not in source for k in required):
        raise ValueError(f"Missing columns; required: {required}")
    frame = source.copy()
    frame["source_row"] = np.arange(len(frame))
    frame["query"] = source[d["prompt_column"]]
    frame["input_len"] = pd.to_numeric(source[d["input_length_column"]], errors="coerce")
    frame["output_len"] = pd.to_numeric(source[d["output_length_column"]], errors="coerce")
    valid = (
        frame["query"].notna()
        & frame["query"].astype(str).str.strip().ne("")
        & np.isfinite(frame["input_len"])
        & np.isfinite(frame["output_len"])
        & frame["input_len"].gt(0)
        & frame["output_len"].gt(0)
    )
    frame = frame[valid].copy().reset_index(drop=True)
    if len(frame) < 10:
        raise ValueError("Too few valid rows for a three-way split")
    for col in ["input_len", "output_len"]:
        if not np.equal(frame[col], np.floor(frame[col])).all():
            raise ValueError(f"{col} must be integer token counts; do not pass scaled simulator lengths")
        frame[col] = frame[col].astype("int64")
    source_hash = file_sha256(csv_path)
    frame["sample_id"] = [
        hashlib.sha256(f"{source_hash}:{r}".encode()).hexdigest()[:24] for r in frame["source_row"]
    ]
    frame["group_id"] = group_ids(frame, d["group_column"])
    groups = np.array(sorted(frame["group_id"].unique()))
    rng = np.random.default_rng(config["seed"])
    rng.shuffle(groups)
    n_train = int(len(groups) * d["train_fraction"])
    n_val = int(len(groups) * d["validation_fraction"])
    if min(n_train, n_val, len(groups) - n_train - n_val) < 1:
        raise ValueError("Too few distinct groups for requested fractions")
    split_map = {
        g: name
        for name, gs in [
            ("train", groups[:n_train]),
            ("validation", groups[n_train : n_train + n_val]),
            ("test", groups[n_train + n_val :]),
        ]
        for g in gs
    }
    frame["split"] = frame["group_id"].map(split_map)
    threshold = float(
        frame.loc[frame["split"].eq("train"), "output_len"].quantile(d["quantile"], interpolation="linear")
    )
    frame["L_star"] = (frame["output_len"] > threshold).astype(int)
    # Keep provenance fields, not response text or obsolete collaborator predictions.
    columns = ["sample_id", "group_id", "source_row", "split", "query", "input_len", "output_len", "L_star"]
    for col in [d["group_column"], "model", "language", "arrival_time"]:
        if col and col in frame and col not in columns:
            columns.append(col)
    parts = {
        name: frame[frame["split"].eq(name)][columns].reset_index(drop=True)
        for name in ["train", "validation", "test"]
    }
    for name, part in parts.items():
        if part["L_star"].nunique() != 2:
            raise ValueError(f"{name} has only one class; use more data or another declared split seed")
    out = fresh_directory(out)
    manifest = {
        "artifact_type": "prepared_dataset",
        "schema_version": 1,
        "environment": environment(),
        "source_file": Path(csv_path).name,
        "source_sha256": source_hash,
        "data_config": d,
        "split_seed": config["seed"],
        "label_definition": {
            "quantile": d["quantile"],
            "length_threshold": threshold,
            "comparison": "output_len > length_threshold",
            "long_label": 1,
            "fit_split": "train",
            "quantile_method": "linear",
        },
        "audit": {
            "source_rows": len(source),
            "valid_rows": len(frame),
            "dropped_invalid_rows": int((~valid).sum()),
            "duplicate_prompt_rows": int(frame["query"].map(normalize_prompt).duplicated().sum()),
            "group_count": len(groups),
            "cross_split_group_overlap": 0,
            "note": "Fractions apply to groups; row fractions may differ. No deduplication/reweighting.",
        },
        "splits": {},
    }
    for name, part in parts.items():
        path = out / f"{name}.csv"
        part.to_csv(path, index=False)
        manifest["splits"][name] = {
            "rows": len(part),
            "groups": part["group_id"].nunique(),
            "long_ratio": float(part["L_star"].mean()),
            "sha256": file_sha256(path),
        }
    manifest["dataset_id"] = digest(
        {k: manifest[k] for k in ["source_sha256", "data_config", "split_seed", "label_definition", "splits"]}
    )
    write_json(out / "manifest.json", manifest)
    return manifest
