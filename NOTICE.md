# Authorship, provenance, and third-party materials

## Project contributions

- **Anxuan Che** developed the predictor method and concept, and implemented the original prototype.
- **Hanzhi Zhang** carried out the engineering refactoring of the prototype into the reproducible software pipeline in this repository.

These roles describe this project's contributions. The pretrained DeBERTa architecture, its pretraining method, and standard text-classification techniques remain the work of their respective authors; see [references.bib](references.bib).

## Project license

The project code and documentation, including the authors' original prototype archived under `legacy/handoff_as_received/`, are provided under the [MIT License](LICENSE). Copyright: 2026 Anxuan Che and Hanzhi Zhang.

The legacy files are preserved byte-for-byte as received. Their historical filenames, paths, experimental settings, and status statements are retained for provenance rather than presented as the current execution instructions. The archive audit and the Q70/Q85 distinction are documented in [VERSION_ALIGNMENT.md](docs/VERSION_ALIGNMENT.md).

## Third-party assets

- Microsoft DeBERTa models retain their upstream MIT license and attribution: [DeBERTa-v3-base](https://huggingface.co/microsoft/deberta-v3-base), [DeBERTa-v3-small](https://huggingface.co/microsoft/deberta-v3-small).
- The Qwen3-8B tokenizer retains its upstream Apache-2.0 license: [model/tokenizer repository](https://huggingface.co/Qwen/Qwen3-8B). It defines the token-counting convention here; the Qwen generation model is not used to generate this dataset's answers.
- LMSYS-Chat-1M is governed by its own [dataset access conditions and license agreement](https://huggingface.co/datasets/lmsys/lmsys-chat-1m). The repository MIT license does not replace those terms.
- Dependencies retain their own licenses.

Raw conversations, prepared datasets, model weights, credentials, and per-request prediction tables are excluded from this source repository. Published experiment records contain configuration, provenance hashes, and aggregate statistics. Users obtain upstream data and model assets through the documented download process and their own authorized access.


