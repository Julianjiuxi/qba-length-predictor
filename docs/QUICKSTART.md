# Quickstart

Run commands from the repository root. Python 3.10 or 3.11 is recommended for the pinned experiment environment. CPU demonstration, real-model training, and scheduler replay are separate steps.

## 1. Install and run the offline CPU demo

```bash
git clone https://github.com/Julianjiuxi/qba-length-predictor.git
cd qba-length-predictor
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
python examples/demo.py --out runs/demo
```

This example creates 400 invented prompts with synthetic integer lengths, prepares a training/validation/test split, trains a small character TF-IDF classifier, reloads it, and exports labels. It uses no external data, pretrained model, or GPU. Synthetic lengths are demonstration inputs, not measured LLM token counts.

Inspect:

- `runs/demo/new_predictions.csv`: predictions for the three invented prompts in `examples/prompts.csv`.
- `runs/demo/new_predictions.meta.json`: frozen decision threshold, run identity, and effective inference device/precision (`null` precision for the scikit-learn baseline).
- `runs/demo/scheduler.csv` and `scheduler.meta.json`: held-out synthetic requests with true/predicted labels and verified provenance.
- `runs/demo/demo.json`: the demonstration's scope.

Use a different output directory for a second run. Existing nonempty outputs are rejected. Demonstration accuracy is not evidence about real response-length prediction.

## 2. Obtain real data and model assets

For the DeBERTa example, install the PyTorch build appropriate for your device using the [official installation instructions](https://pytorch.org/get-started/previous-versions/), then install the pinned remaining dependencies:

```bash
python -m pip install -r requirements-cloud.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
```

The completed example used PyTorch 2.6.0 with CUDA 12.4 on an RTX 4080 SUPER. See the [cloud runbook](CLOUD_RUNBOOK.md) for that installation command. This is a reproduction environment, not a requirement for the lightweight CPU demo.

Download the pinned public model assets:

```bash
python scripts/download_assets.py --kind models --out models
```

Obtain access to [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m) under its own terms. With an authorized Hugging Face account:

```bash
python scripts/download_assets.py --kind dataset --out data/raw/lmsys-chat-1m
```

The downloader uses your existing Hugging Face login. Alternatively, add `--token-file /secure/path/hf_token.txt`; keep the credential outside this repository. Data credentials are sent only to the official Hugging Face endpoint. No dataset or trained weight is bundled with the repository.

Prepare the fixed subset once:

```bash
python scripts/prepare_lmsys.py --source data/raw/lmsys-chat-1m --tokenizer models/qwen3-8b-tokenizer --config configs/q85_reproduction.json --out data/lmsys_50k_q85_v1
```

This selects 50,000 first user/assistant pairs deterministically, counts their lengths with the pinned Qwen tokenizer, groups duplicate prompts/conversations before splitting, and fits the Q85 cutoff on training data only. It does not generate answers with Qwen. The [full protocol](LMSYS_DATA_PREPARATION.md) explains source limitations and hashing.

## 3. Train one DeBERTa predictor

```bash
python -m qba_predictor train --prepared data/lmsys_50k_q85_v1/prepared --config configs/q85_reproduction.json --out runs/lmsys_q85_seed42 --seed 42 --device cuda
```

`q85_reproduction.json` captures the completed example's settings: base model, head truncation at 256 encoder tokens, training batch 32, evaluation batch 128, BF16, three epochs, and validation AP checkpoint selection. The older generic `q85_baseline.json` uses different batch defaults and should not be described as the exact configuration of the completed study.

The model, tokenizer, data identity, best-checkpoint history, validation/test predictions, and frozen threshold are saved in the run directory. The validation rule targets long-to-short errors at most 0.40, then minimizes short-to-long errors. The test result is reported without retuning this threshold.

For devices without BF16 support, use a separate configuration with an appropriate training precision and record that change. CPU inference of the resulting artifact is supported independently of the training device.

## 4. Classify new prompts and export a held-out replay

No true answer or output length is needed to classify a new prompt:

```bash
python -m qba_predictor predict --run runs/lmsys_q85_seed42 --csv examples/prompts.csv --output runs/new_predictions.csv --device cpu --batch-size 3
```

CPU inference uses FP32, including for runs originally trained with BF16/FP16. It preserves the original training configuration, weights, and decision threshold; the prediction sidecar records the effective precision. Cross-device/precision results can differ slightly. Keep the original evaluation files when reporting the completed study's results.

On Windows, the SentencePiece build used in validation could not open an existing vocabulary when passed an absolute path containing Chinese characters. Running from the checkout with an ASCII relative run path, as in the command above, loaded the same model successfully. If a vocabulary error occurs despite `spm.model` being present, use such a relative path or a run directory with an ASCII path. Install the declared `train` dependencies, including SentencePiece, for real DeBERTa inference.

To export held-out test requests whose true lengths are already known:

```bash
python -m qba_predictor export-scheduler --run runs/lmsys_q85_seed42 --output runs/lmsys_q85_seed42/scheduler.csv
python -m qba_predictor evaluate --run runs/lmsys_q85_seed42 --output runs/lmsys_q85_seed42/test_recheck.json --bootstrap 2000
```

The scheduler export is built from the frozen test predictions. It contains lengths and labels but omits prompt/response text. It does not convert new prompt predictions into requests with unknown true response lengths.

## 5. Optional scheduler interface check

Install the separate [QBA serving repository](https://github.com/Julianjiuxi/qba-llm-serving) and its dependencies. Then, using your checkout paths:

```bash
python scripts/smoke_scheduler_bridge.py --csv runs/lmsys_q85_seed42/scheduler.csv --qba-root /path/to/qba-llm-serving --config /path/to/qba-llm-serving/configs/ipccc_base.yaml --requests 32 --arrival-rate 8 --arrival-seed 20261130 --out runs/scheduler_smoke
```

The check creates one explicit Poisson arrival sequence and verifies all 32 requests under FCFS and QBA. It preserves per-request labels instead of replacing them with independent random errors. See the [interface contract](SCHEDULER_CONTRACT.md). This limited check does not measure scheduling gains, steady-state behavior, or prediction-service cost.

## 6. Optional additional training seeds

Reuse the same prepared split and run the remaining seeds through the portable matrix runner:

```bash
python scripts/run_matrix.py --prepared data/lmsys_50k_q85_v1/prepared --out runs/repeated --configs configs/q85_reproduction.json --seeds 43 44 --device cuda
```

This path does not require the original cloud supervisor, `plan.json`, or private job directories. Report all declared seeds, with their separately selected validation thresholds. The historical `run_seed_study.py` orchestrator is documented separately in [SEED_STUDY.md](SEED_STUDY.md).

The [existing results](RESULTS_Q85.md) are sufficient for the illustrative predictor example; new training is optional when reviewing the source and aggregate record.
