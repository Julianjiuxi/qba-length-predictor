"""Offline end-to-end neural test: random tiny BERT, not a quality benchmark."""

import numpy as np
import pandas as pd
import pytest
import os
import subprocess
import sys
from pathlib import Path

from qba_predictor.artifacts import read_json
from qba_predictor.encoding import DynamicCollator, encode_prompts
from qba_predictor.export import export_scheduler
from qba_predictor.inference import Predictor


@pytest.fixture(params=["bert", "deberta_v2"])
def tiny_checkpoint(tmp_path, request):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        BertTokenizer,
        DebertaV2Config,
        DebertaV2ForSequenceClassification,
    )

    torch.set_num_threads(1)
    folder = tmp_path / "tiny_encoder"
    folder.mkdir()
    words = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "request",
        "detailed",
        "explanation",
        "brief",
        "answer",
    ]
    words.extend(str(i) for i in range(400))
    (folder / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    tokenizer = BertTokenizer(vocab_file=str(folder / "vocab.txt"))
    tokenizer.save_pretrained(folder)
    torch.manual_seed(4)
    settings = dict(
        vocab_size=len(words),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    model = (
        BertForSequenceClassification(BertConfig(**settings))
        if request.param == "bert"
        else DebertaV2ForSequenceClassification(
            DebertaV2Config(
                **settings, relative_attention=True, pos_att_type=["p2c", "c2p"], conv_kernel_size=3
            )
        )
    )
    model.save_pretrained(folder)
    return folder, tokenizer


def test_head_tail_preserves_both_ends_and_dynamic_padding(tiny_checkpoint):
    _, tokenizer = tiny_checkpoint
    head, _ = encode_prompts(tokenizer, [" ".join(str(i) for i in range(30)), "brief"], 8, "head")
    both, stats = encode_prompts(tokenizer, [" ".join(str(i) for i in range(30)), "brief"], 8, "head_tail")
    assert both[0]["input_ids"][1:4] == head[0]["input_ids"][1:4]
    assert both[0]["input_ids"][-2] == tokenizer.convert_tokens_to_ids("29")
    assert head[0]["input_ids"][-2] == tokenizer.convert_tokens_to_ids("5")
    assert stats["truncated_fraction"] == 0.5
    assert DynamicCollator(tokenizer)([both[1]])["input_ids"].shape[1] == 3


def test_neural_training_save_reload_export(prepared_data, tiny_checkpoint, tmp_path):
    from qba_predictor.training import train

    prepared, config, _ = prepared_data
    model, _ = tiny_checkpoint
    config["model"].update(name=str(model), max_length=32, truncation="head_tail")
    config["training"].update(
        epochs=2,
        batch_size=13,
        gradient_accumulation=3,
        eval_batch_size=16,
        precision="fp32",
        class_weight="sqrt_balanced",
        gradient_checkpointing=True,
    )
    run = tmp_path / "neural"
    train(prepared, run, config, "cpu")
    frame = pd.read_csv(run / "test_predictions.csv")
    predictor = Predictor(run, device="cpu")
    assert np.allclose(predictor.probabilities(frame, batch_size=16), frame.long_probability, atol=1e-6)
    assert read_json(run / "run.json")["status"] == "complete"
    assert read_json(run / "run.json")["model_source"]["kind"] == "local"
    export_scheduler(run, tmp_path / "neural_scheduler.csv")
    assert (run / "model" / "model.safetensors").exists()
    # A fresh process exercises the public CLI and native library import order.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "qba_predictor",
            "predict",
            "--run",
            str(run),
            "--csv",
            str(prepared / "test.csv"),
            "--output",
            str(tmp_path / "cli_prediction.csv"),
            "--device",
            "cpu",
            "--batch-size",
            "16",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stderr
    cli_frame = pd.read_csv(tmp_path / "cli_prediction.csv")
    assert np.allclose(cli_frame.long_probability, frame.long_probability, atol=1e-6)


@pytest.mark.parametrize("training_precision", ["bf16", "fp16"])
def test_cpu_loads_gpu_precision_artifact_without_rewriting_it(tiny_checkpoint, tmp_path, training_precision):
    """Deployment precision must not require editing frozen training provenance."""
    import shutil

    from qba_predictor.artifacts import directory_hashes, file_sha256, write_json
    from qba_predictor.config import load_config
    from qba_predictor.inference import predict_file

    checkpoint, _ = tiny_checkpoint
    run = tmp_path / "gpu_precision_artifact"
    shutil.copytree(checkpoint, run / "model")
    config = load_config()
    config["model"]["max_length"] = 32
    config["training"]["precision"] = training_precision
    write_json(run / "config.json", config)
    decision = {
        "run_id": "synthetic-deployment-fixture", "dataset_id": "synthetic",
        "primary_policy": "long_miss_cap",
        "label_definition": {"length_threshold": 85, "long_label": 1},
        "selections": {"long_miss_cap": {"feasible": True, "threshold": 0.5}},
    }
    write_json(run / "decision.json", decision)
    write_json(run / "run.json", {
        "run_id": decision["run_id"], "dataset_id": decision["dataset_id"],
        "backend": "transformer", "config": config,
        "model_files": directory_hashes(run / "model"),
        "decision_sha256": file_sha256(run / "decision.json"),
    })
    original_files = directory_hashes(run)
    source, output = tmp_path / "new_prompts.csv", tmp_path / "predictions.csv"
    pd.DataFrame({"query": ["brief answer", "detailed explanation"]}).to_csv(source, index=False)
    metadata = predict_file(run, source, output, device="cpu", batch_size=2)
    predictions = pd.read_csv(output, float_precision="round_trip")
    assert metadata["device"] == "cpu"
    assert metadata["precision"] == "fp32"
    assert predictions.long_probability.between(0, 1).all()
    assert predictions.L_hat.eq((predictions.long_probability >= 0.5).astype(int)).all()
    assert directory_hashes(run) == original_files
