# Version 0.1.1 validation — 7 December 2026

These checks concern the software and publication preparation. They do not add a new training experiment or change the frozen Q85 results.

## Completed checks

- **44 pytest cases passed** on Windows/Python 3.10, including four new CPU deployment cases covering BF16/FP16 run metadata with tiny BERT and DeBERTa models. Existing tests cover grouped splitting, train-only cutoffs, validation-only decisions, frozen-artifact integrity, model reload, and scheduler mapping.
- Ruff checks passed for `src`, `scripts`, `tests`, and `examples`.
- Version 0.1.1 was built into a wheel from a clean source copy, installed into a separate directory, and used to run the offline CPU example. Package metadata contains both authors; the wheel includes the MIT license and attribution notice.
- The standalone synthetic example completed preparation, TF-IDF training, reload, new-prompt prediction, and frozen-label export without downloading a model or data.
- The actual archived seed-42 DeBERTa model, originally trained with BF16, classified the three invented example prompts on CPU FP32. Hashes of the complete saved run were unchanged afterward. Effective device and precision were recorded in the new output sidecar.
- The three saved Q85 runs' data identity, split separation, frozen thresholds, prediction hashes, per-request labels, and aggregate metrics were checked against the archived artifacts. The checked dataset has 35,646/4,924/9,430 train/validation/test rows.
- A 32-request replay through the existing local FCFS and QBA engine completed with lengths, labels, and arrival times preserved. The scheduler adapter source is unchanged by this release preparation.
- All three files in `legacy/handoff_as_received/` remain byte-identical to the pre-refactoring archive tracked in Git.

## Environment notes and scope

The local neural checks used PyTorch 2.10.0+cpu and Transformers 4.57.1; the historical GPU training environment is recorded separately in [RESULTS_Q85.md](../docs/RESULTS_Q85.md). Seven PyTorch deprecation warnings appeared in the tests and did not cause failures.

Real DeBERTa inference additionally used SentencePiece 0.2.1. This Windows SentencePiece build could not open the vocabulary through a Chinese absolute path; the documented ASCII relative run path succeeded. This dependency path limitation is described in the [quickstart](../docs/QUICKSTART.md).

No raw LMSYS conversations, prepared splits, per-request real predictions, weights, or credentials are added to the source repository. The example prompts are invented, and the public result file contains only aggregate statistics, settings, and provenance hashes. A pattern scan of candidate source files found no common Hugging Face/GitHub/API-token or private-key patterns; the unchanged base Git history had also been checked during the preceding review. This is a publication check, not a general security certification.

The interface replay is a compatibility check. End-to-end scheduling benefits, prediction-service latency, and shared-resource contention remain outside the measured claims of this example. This validation record does not assert that a GitHub-hosted workflow has already run.
