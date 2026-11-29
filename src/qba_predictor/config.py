"""Strict JSON configurations: unknown keys fail instead of being ignored."""

from copy import deepcopy

from .artifacts import read_json

DEFAULT = {
    "schema_version": 1,
    "experiment": "q85_baseline",
    "seed": 42,
    "data": {
        "quantile": 0.85,
        "train_fraction": 0.7,
        "validation_fraction": 0.1,
        "group_column": None,
        "prompt_column": "query",
        "input_length_column": "input_len",
        "output_length_column": "output_len",
        "response_column": "response",
        "target_model": "unspecified",
        "length_tokenizer": "unspecified",
        "source": "unspecified",
    },
    "model": {
        "name": "microsoft/deberta-v3-base",
        "revision": "main",
        "use_fast": False,
        "max_length": 256,
        "truncation": "head",
    },
    "training": {
        "epochs": 3,
        "batch_size": 16,
        "eval_batch_size": 32,
        "gradient_accumulation": 1,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "max_grad_norm": 1.0,
        "class_weight": "none",
        "precision": "auto",
        "gradient_checkpointing": False,
        "early_stopping_patience": 2,
        "selection_metric": "average_precision_long",
        "deterministic": True,
    },
    "decision": {
        "policy": "long_miss_cap",
        "max_epsilon_ls": 0.4,
        "max_epsilon_sl": None,
        "cost_sl": 1.0,
        "cost_ls": 1.0,
    },
    "evaluation": {"bootstrap_repeats": 300, "quota_k": 5},
}


def merge(base, changes, prefix=""):
    result = deepcopy(base)
    for key, value in changes.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {prefix}{key}")
        result[key] = merge(base[key], value, prefix + key + ".") if isinstance(base[key], dict) else value
    return result


def load_config(path=None):
    c = merge(DEFAULT, read_json(path)) if path else deepcopy(DEFAULT)
    d, m, t = c["data"], c["model"], c["training"]
    if c["schema_version"] != 1 or not 0 < d["quantile"] < 1:
        raise ValueError("Expected schema_version=1 and 0 < quantile < 1")
    if not 0 < d["train_fraction"] < 1 or not 0 < d["validation_fraction"] < 1:
        raise ValueError("Split fractions must be positive")
    if d["train_fraction"] + d["validation_fraction"] >= 1:
        raise ValueError("A nonempty test fraction is required")
    if m["truncation"] not in {"head", "head_tail"} or m["max_length"] < 8:
        raise ValueError("Invalid truncation configuration")
    if t["class_weight"] not in {"none", "balanced", "sqrt_balanced"}:
        raise ValueError("Invalid class_weight")
    if t["precision"] not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError("Invalid precision")
    if t["selection_metric"] not in {"average_precision_long", "f1_long", "balanced_accuracy"}:
        raise ValueError("Invalid checkpoint selection metric")
    for key in (
        "epochs",
        "batch_size",
        "eval_batch_size",
        "gradient_accumulation",
        "early_stopping_patience",
    ):
        if not isinstance(t[key], int) or t[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    if not 0 <= t["warmup_ratio"] < 1 or t["learning_rate"] <= 0 or t["weight_decay"] < 0:
        raise ValueError("Invalid optimizer configuration")
    if c["evaluation"]["bootstrap_repeats"] < 0 or c["evaluation"]["quota_k"] <= 0:
        raise ValueError("Invalid evaluation configuration")
    return c
