# QBA Length Predictor

A reproducible **prompt → short/long** classifier for experiments with [QBA LLM scheduling](https://github.com/Julianjiuxi/qba-llm-serving). The main example fine-tunes DeBERTa-v3-base and exports per-request labels through a separate scheduler interface. Input-length and character TF-IDF logistic-regression baselines are also available.

**Version:** 0.1.1 · **License:** [MIT](LICENSE) · **Citation:** [CITATION.cff](CITATION.cff)

## Authors and contributions

- **Anxuan Che:** predictor method, concept, and original prototype.
- **Hanzhi Zhang:** engineering refactoring into the reproducible software pipeline.

See [NOTICE.md](NOTICE.md) for provenance and third-party attribution. The original prototype is preserved under `legacy/handoff_as_received/`.

## Current status

- Data preparation, training, validation-only threshold selection, offline inference, and scheduler-label export are implemented.
- Three DeBERTa Q85 training runs (seeds 42, 43, 44) were completed on a fixed LMSYS 50k subset on 30 November 2026. The [results and scope](docs/RESULTS_Q85.md) and [aggregate record](reports/q85_three_seed_summary.json) describe those completed runs.
- A 32-request compatibility check passes labels to the existing FCFS and QBA simulator without changing request lengths, labels, or arrivals. This checks the interface; end-to-end scheduling gains and prediction-service costs remain unevaluated.
- Source code, configurations, and aggregate records are provided here. Raw conversations, prepared splits, per-request outputs, and trained weights are not distributed in Git.

The conference/FYP scheduling experiments based on artificial classification errors are a separate experiment series. This repository is an illustrative predictor implementation and a basis for later experiments with actual prediction errors.

## Try the pipeline on a CPU

After cloning the repository and activating a Python 3.10+ virtual environment:

```bash
python -m pip install -e .
python examples/demo.py --out runs/demo
```

The demo generates explicitly synthetic data, trains a small TF-IDF classifier, reloads it to classify the invented prompts in [examples/prompts.csv](examples/prompts.csv), and exports scheduler labels. It needs no GPU, dataset credentials, or downloaded model. Its outputs demonstrate the software workflow and are not predictor-quality measurements.

For the real DeBERTa example, follow the [quickstart](docs/QUICKSTART.md): obtain the authorized LMSYS data, prepare one frozen split, train one model, and classify new prompts. A completed run can be used on a CPU:

```bash
python -m qba_predictor predict --run runs/lmsys_q85_seed42 --csv examples/prompts.csv --output runs/new_predictions.csv --device cpu
```

CPU inference uses FP32 even when a saved run was trained with BF16/FP16. Training metadata, model files, and the chosen decision threshold remain unchanged. New prediction sidecars record the actual device and precision; scores need not be bitwise identical across precisions.

## Label and decision definitions

```text
length_threshold = quantile(training_output_tokens, 0.85)
L_star = (output_len > length_threshold)          # 1 = long, 0 = short
long_probability = softmax(encoder(prompt))[1]
L_hat = (long_probability >= decision_threshold)
```

The response-length cutoff is fitted on training data. The probability decision threshold is selected on validation data. The test set participates in neither choice. The completed example uses a training cutoff of 371 tokens; this value is not a universal constant.

LMSYS answers come from mixed original backends. A pinned Qwen3-8B tokenizer supplies a common counting convention; it is not the model that generated those answers. DeBERTa's 256-token input budget uses its own tokenizer. See the [data preparation protocol](docs/LMSYS_DATA_PREPARATION.md).

The default decision rule constrains validation long-to-short errors to at most 0.40 and then minimizes short-to-long errors. This is an exploratory operating point, not a test-set guarantee or a proven optimum for QBA. All three seeds, including the one exceeding this bound on test data, are reported.

## Documentation

| Document | Purpose |
|---|---|
| [Quickstart](docs/QUICKSTART.md) | Portable CPU demo, one real training run, inference, and export |
| [Completed Q85 example](docs/RESULTS_Q85.md) | Configuration, three-seed results, and interpretation limits |
| [Data preparation](docs/LMSYS_DATA_PREPARATION.md) (中文) | Fixed assets, authorized download, sampling, token counting, and grouped splitting |
| [Evaluation protocol](docs/EVALUATION_PROTOCOL.md) (中文) | Conditional errors, threshold selection, and uncertainty |
| [Scheduler contract](docs/SCHEDULER_CONTRACT.md) (中文) | Direct label mapping and limited compatibility replay |
| [Architecture](docs/ARCHITECTURE.md) (中文) | Modules and optional ablations |
| [Cloud runbook](docs/CLOUD_RUNBOOK.md) (中文) | Detailed environment and experiment instructions |
| [Seed study](docs/SEED_STUDY.md) (中文) | Portable repetitions and historical cloud orchestration |
| [Version alignment](docs/VERSION_ALIGNMENT.md) (中文) | Historical Q70 evidence versus the reconstructed Q85 protocol |
| [References](docs/REFERENCES.md) (中文) / [BibTeX](references.bib) | Model, data, and related-method attribution |

## Development and reproducibility

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src scripts tests examples
```

Neural tests additionally require the `train` dependencies and construct tiny local models without downloading pretrained checkpoints. The GitHub workflow installs those dependencies. [Validation records](reports/LOCAL_VALIDATION.md) distinguish engineering checks from measured model performance.

Prepared data and completed runs carry hashes for splits, model files, decisions, and predictions. Output directories must be new or empty. The software version, data schema, dataset identity, model revision, and experiment seed are recorded separately. The schema remains version 1; runs produced with 0.1.0 remain loadable.

## License and citation

Project code and documentation are MIT licensed; upstream model and dataset terms remain separate. Please cite this software with its version or commit and the relevant upstream papers in `references.bib`. [NOTICE.md](NOTICE.md) records the authors' roles and the scope of the license.
