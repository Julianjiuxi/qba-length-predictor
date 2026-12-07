# Original prototype archive

Anxuan Che developed the predictor method, concept, and original prototype. Hanzhi Zhang subsequently refactored that prototype into the current pipeline under `src/qba_predictor/`.

`handoff_as_received/` preserves the three supplied source/document files byte-for-byte. Use the repository [quickstart](../docs/QUICKSTART.md) for the supported execution path. The project [MIT License](../LICENSE) and [attribution notice](../NOTICE.md) apply to the authors' archived code as well as the refactoring.

The supplied training script uses the training output-length **0.70 quantile**. The accompanying notebook describes a **Q85** experiment but contains no saved outputs, and its referenced Q85 prediction file was not supplied. The separately audited 9,999 predictions are historical Q70 evidence. Original filenames and claims are retained as part of the archive rather than rewritten as current results.

The reconstructed Q85 example uses a newly reproducible LMSYS subset and its own trained models, thresholds, and results. See [version alignment](../docs/VERSION_ALIGNMENT.md) and [completed Q85 results](../docs/RESULTS_Q85.md); the two experiment versions should be cited separately.
