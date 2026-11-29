"""Cheap controls: input length only, and character TF-IDF + logistic regression."""

import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .artifacts import digest, directory_hashes, environment, fresh_directory, load_prepared, write_json
from .evaluation import finish_run


def baseline_inputs(frame, kind):
    if kind == "length":
        x = frame["input_len"].to_numpy(dtype=float)
        if not np.isfinite(x).all() or np.any(x <= 0):
            raise ValueError("Length baseline needs positive input_len")
        return np.log1p(x).reshape(-1, 1)
    if kind == "tfidf":
        return frame["query"].astype(str).to_numpy()
    raise ValueError(f"Unknown baseline: {kind}")


def train_baseline(prepared, out, config, kind="length"):
    dataset, frames = load_prepared(prepared)
    if dataset["label_definition"]["quantile"] != config["data"]["quantile"]:
        raise ValueError("Prepared quantile differs from configuration")
    out = fresh_directory(out)
    write_json(out / "config.json", config)
    write_json(out / "dataset_manifest.json", dataset)
    y = frames["train"].L_star.to_numpy()
    counts = np.bincount(y, minlength=2)
    weighting = config["training"]["class_weight"]
    weights = len(y) / (2 * counts)
    if weighting == "sqrt_balanced":
        weights = np.sqrt(weights)
    class_weight = None if weighting == "none" else dict(enumerate(weights))
    classifier = LogisticRegression(
        C=1.0, max_iter=2000, class_weight=class_weight, random_state=config["seed"]
    )
    features = (
        StandardScaler()
        if kind == "length"
        else TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=2, max_features=50000, sublinear_tf=True
        )
    )
    pipeline = make_pipeline(features, classifier)
    start = time.perf_counter()
    pipeline.fit(baseline_inputs(frames["train"], kind), y)
    if int(classifier.n_iter_.max()) >= classifier.max_iter:
        raise ValueError("Logistic regression did not converge; do not publish this run")
    model_dir = out / "model"
    model_dir.mkdir()
    joblib.dump(pipeline, model_dir / "baseline.joblib")
    probabilities = {
        s: pipeline.predict_proba(baseline_inputs(frames[s], kind))[:, 1] for s in ["validation", "test"]
    }
    meta = {
        "artifact_type": "predictor_run",
        "backend": kind,
        "environment": environment(),
        "dataset_id": dataset["dataset_id"],
        "config": config,
        "model_files": directory_hashes(model_dir),
        "training_and_scoring_seconds": time.perf_counter() - start,
    }
    meta["run_id"] = digest(
        {
            "config": config,
            "dataset": dataset["dataset_id"],
            "backend": kind,
            "environment": meta["environment"],
        }
    )[:24]
    return finish_run(out, frames, probabilities, dataset, config, meta)
