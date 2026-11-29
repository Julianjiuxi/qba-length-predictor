"""Single-device fine-tuning with explicit seeding, weighting and checkpoint selection."""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path

import torch  # Load torch before sklearn/OpenMP libraries on Windows.
import numpy as np

from .artifacts import digest, directory_hashes, environment, fresh_directory, load_prepared, write_json
from .encoding import DynamicCollator, EncodedDataset, encode_prompts
from .evaluation import finish_run
from .metrics import evaluate


def seed_everything(seed, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = False


def resolve_model(name, revision):
    if Path(name).is_dir():
        return str(Path(name).resolve()), None, {"kind": "local", "files": directory_hashes(name)}
    from huggingface_hub import HfApi

    resolved = HfApi().model_info(name, revision=revision).sha
    return (
        name,
        resolved,
        {"kind": "huggingface", "name": name, "requested_revision": revision, "resolved_revision": resolved},
    )


def runtime_precision(requested, device):
    if requested == "auto":
        return (
            "bf16"
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else ("fp16" if device.type == "cuda" else "fp32")
        )
    if requested in {"fp16", "bf16"} and device.type != "cuda":
        raise ValueError("Mixed precision is supported on CUDA only; use fp32 on CPU")
    if requested == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support bf16")
    return requested


def forward_probabilities(model, loader, device, precision="fp32"):
    values = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.autocast(
                device.type,
                dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
                enabled=precision != "fp32",
            ):
                logits = model(**inputs).logits
            values.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(values)


def train(prepared, out, config, device_name="auto"):
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    dataset, frames = load_prepared(prepared)
    if dataset["label_definition"]["quantile"] != config["data"]["quantile"]:
        raise ValueError("Prepared data quantile differs from training configuration")
    out = fresh_directory(out)
    write_json(out / "config.json", config)
    write_json(out / "dataset_manifest.json", dataset)
    settings, mc = config["training"], config["model"]
    seed_everything(config["seed"], settings["deterministic"])
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_name == "auto"
        else torch.device(device_name)
    )
    precision = runtime_precision(settings["precision"], device)
    name, revision, model_source = resolve_model(mc["name"], mc["revision"])
    tokenizer = AutoTokenizer.from_pretrained(
        name, revision=revision, use_fast=mc["use_fast"], trust_remote_code=False
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        revision=revision,
        num_labels=2,
        id2label={0: "short", 1: "long"},
        label2id={"short": 0, "long": 1},
        trust_remote_code=False,
    )
    if mc["max_length"] > getattr(model.config, "max_position_embeddings", mc["max_length"]):
        raise ValueError("max_length exceeds encoder position capacity")
    model.to(device)
    if settings["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
    collator = DynamicCollator(tokenizer, 8 if device.type == "cuda" else None)
    encoded, truncation_stats = {}, {}
    # Test prompts are not touched until the checkpoint has been selected.
    for split in ["train", "validation"]:
        encoded[split], truncation_stats[split] = encode_prompts(
            tokenizer, frames[split]["query"].tolist(), mc["max_length"], mc["truncation"]
        )
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(
        EncodedDataset(encoded["train"], frames["train"].L_star.to_numpy()),
        batch_size=settings["batch_size"],
        shuffle=True,
        generator=generator,
        collate_fn=collator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        EncodedDataset(encoded["validation"]),
        batch_size=settings["eval_batch_size"],
        collate_fn=collator,
        num_workers=0,
    )
    counts = np.bincount(frames["train"].L_star.to_numpy(), minlength=2)
    weights = np.ones(2) if settings["class_weight"] == "none" else len(frames["train"]) / (2 * counts)
    if settings["class_weight"] == "sqrt_balanced":
        weights = np.sqrt(weights)
        weights /= (weights * counts).sum() / counts.sum()
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    decay, no_decay = [], []
    for parameter_name, parameter in model.named_parameters():
        (no_decay if parameter.ndim < 2 or parameter_name.endswith("bias") else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": settings["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=settings["learning_rate"],
    )
    accumulation = settings["gradient_accumulation"]
    total_steps = math.ceil(len(train_loader) / accumulation) * settings["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * settings["warmup_ratio"]), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    run_metadata = {
        "artifact_type": "predictor_run",
        "backend": "transformer",
        "environment": environment(),
        "dataset_id": dataset["dataset_id"],
        "model_source": model_source,
        "config": config,
        "device": str(device),
        "precision": precision,
        "class_weights": weights.tolist(),
        "hardware": {
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_cuda": torch.version.cuda,
        },
        "status": "training",
    }
    run_metadata["run_id"] = digest(
        {
            "config": config,
            "dataset": dataset["dataset_id"],
            "model": model_source,
            "environment": run_metadata["environment"],
        }
    )[:24]
    write_json(out / "run.json", run_metadata)
    history, best, stale = [], -math.inf, 0
    start = time.perf_counter()
    for epoch in range(settings["epochs"]):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            window_start = (step // accumulation) * accumulation * settings["batch_size"]
            window_size = min(accumulation * settings["batch_size"], len(frames["train"]) - window_start)
            with torch.autocast(
                device.type,
                dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
                enabled=precision != "fp32",
            ):
                logits = model(**batch).logits
                loss_sum = torch.nn.functional.cross_entropy(
                    logits.float(), labels, weight=class_weights, reduction="sum"
                )
                loss = loss_sum / window_size
            epoch_loss += float(loss_sum.detach())
            scaler.scale(loss).backward()
            if (step + 1) % accumulation == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"])
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        val_p = forward_probabilities(model, val_loader, device, precision)
        metrics = evaluate(frames["validation"].L_star, val_p, 0.5)
        score = metrics[settings["selection_metric"]]
        if score is None or not np.isfinite(score):
            raise ValueError("Invalid checkpoint selection metric")
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": epoch_loss / len(frames["train"]),
                "validation": metrics,
                "elapsed_seconds": time.perf_counter() - start,
            }
        )
        print(f"epoch={epoch + 1} validation_{settings['selection_metric']}={score:.6f}", flush=True)
        write_json(out / "history.json", history)
        if score > best:
            best, stale = score, 0
            model.save_pretrained(out / "model", safe_serialization=True)
            tokenizer.save_pretrained(out / "model")
            run_metadata["best_epoch"] = epoch + 1
        else:
            stale += 1
        if stale >= settings["early_stopping_patience"]:
            break
    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(out / "model", local_files_only=True).to(
        device
    )
    probabilities = {"validation": forward_probabilities(model, val_loader, device, precision)}
    encoded["test"], truncation_stats["test"] = encode_prompts(
        tokenizer, frames["test"]["query"].tolist(), mc["max_length"], mc["truncation"]
    )
    test_loader = DataLoader(
        EncodedDataset(encoded["test"]),
        batch_size=settings["eval_batch_size"],
        collate_fn=collator,
        num_workers=0,
    )
    probabilities["test"] = forward_probabilities(model, test_loader, device, precision)
    run_metadata["training_and_scoring_seconds"] = time.perf_counter() - start
    run_metadata["model_files"] = directory_hashes(out / "model")
    write_json(out / "tokenization_stats.json", truncation_stats)
    return finish_run(out, frames, probabilities, dataset, config, run_metadata)
