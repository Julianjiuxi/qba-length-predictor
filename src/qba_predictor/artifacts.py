"""Portable, content-addressed manifests. Never silently replace a run."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import SCHEMA_VERSION, __version__


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fresh_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output directory is not empty; choose a new run: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def environment():
    versions = {}
    for name in ["numpy", "pandas", "scikit-learn", "torch", "transformers", "sentencepiece", "safetensors"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    repo = Path(__file__).resolve().parents[2]

    def git(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL, text=True, timeout=5
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain")
    return {
        "software_version": __version__,
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": versions,
        "installed_distributions": dict(
            sorted(
                (d.metadata["Name"], d.version)
                for d in importlib.metadata.distributions()
                if d.metadata["Name"]
            )
        ),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
    }


def directory_hashes(path):
    root = Path(path)
    return {
        str(p.relative_to(root)).replace("\\", "/"): file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def load_prepared(path):
    """Verify split bytes before training; prevent accidental edits after preparation."""
    import pandas as pd

    path = Path(path)
    manifest = read_json(path / "manifest.json")
    identity = {
        k: manifest[k] for k in ["source_sha256", "data_config", "split_seed", "label_definition", "splits"]
    }
    if digest(identity) != manifest["dataset_id"]:
        raise ValueError("Prepared manifest identity mismatch")
    frames = {}
    for split, details in manifest["splits"].items():
        file = path / f"{split}.csv"
        if file_sha256(file) != details["sha256"]:
            raise ValueError(f"Prepared split hash mismatch: {split}")
        frames[split] = pd.read_csv(file)
    return manifest, frames


def verify_run_decision(root, meta, decision):
    root = Path(root)
    if decision["run_id"] != meta["run_id"] or decision["dataset_id"] != meta["dataset_id"]:
        raise ValueError("Decision and model run do not match")
    if file_sha256(root / "decision.json") != meta["decision_sha256"]:
        raise ValueError("Decision changed after validation selection")
