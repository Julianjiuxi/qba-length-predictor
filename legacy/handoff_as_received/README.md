# DeBERTa Q85 Handoff Package

This package contains the DeBERTa experiment artifacts currently available in the shared workspace.

## Included
- `prediction_data/lmsys_deberta_label_predictions_formal.csv`: formal test-set predictions, including `deberta_long_prob` and the three threshold-based labels.
- `prediction_data/lmsys_deberta_predictor_results_formal.csv`: formal test metrics.
- `prediction_data/lmsys_deberta_threshold_info.csv`: label and probability thresholds.
- `training/train_deberta_lmsys_autodl.py`: training script.
- `scheduler/DeBERTa_Q85_All_Schedulers_VSCode.ipynb`: scheduler experiment notebook.

## Important: model weights are NOT included
The trained Hugging Face model directory (`lmsys_deberta_length_classifier_formal/`), containing files such as `config.json` and `model.safetensors` or `pytorch_model.bin`, was not present in the files available when this package was assembled.

Therefore, this ZIP is a handoff of the available Q85/DeBERTa experiment assets, **not yet a self-contained, load-and-predict model package**. To make it self-contained, add the complete trained model directory as:

`model/`

The `model/` directory must include the model config, model weights, tokenizer files, and any tokenizer vocabulary/sentencepiece files saved by `trainer.save_model()` and `tokenizer.save_pretrained()`.

## Label definition
- `L_star = 0`: Short (`output_len <= length_threshold`)
- `L_star = 1`: Long (`output_len > length_threshold`)
- `length_threshold = 256`

## Probability thresholds recorded in the supplied threshold file
- Default: `0.5`
- Calibrated: `0.519966`
- Accuracy-optimized: `0.625`

For reproducing the prior calibrated setup, use the calibrated threshold. For reproducing the accuracy-optimized classifier, use 0.625. Do not mix these settings silently.

## Runtime notes
The training script uses the original training data path configured inside the script. That source dataset is not included here. The scheduler notebook may also expect the original simulator repository and the Q85-specific input CSV described in its setup cells; those are not included in this ZIP unless separately supplied.
