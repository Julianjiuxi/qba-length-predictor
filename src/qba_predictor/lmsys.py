"""A new, auditable LMSYS first-turn subset; not a reconstruction of the legacy 50k."""

from __future__ import annotations

import hashlib
import heapq
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .artifacts import digest, environment, file_sha256, fresh_directory, load_prepared, write_json
from .data import normalize_prompt, prepare


def first_pair(row):
    """Only use an actual first user turn followed immediately by its answer."""
    cid, messages = row.get("conversation_id"), row.get("conversation")
    if not isinstance(cid, str) or not cid.strip():
        return None, "missing_conversation_id"
    if not isinstance(messages, list) or len(messages) < 2:
        return None, "missing_first_pair"
    user, answer = messages[:2]
    if not isinstance(user, dict) or not isinstance(answer, dict):
        return None, "invalid_message"
    if user.get("role") != "user" or answer.get("role") != "assistant":
        return None, "nonstandard_first_roles"
    query, response = user.get("content"), answer.get("content")
    if not isinstance(query, str) or not query.strip():
        return None, "empty_query"
    if not isinstance(response, str) or not response.strip():
        return None, "empty_response"
    return {"conversation_id": cid, "query": query, "response": response,
            "model": row.get("model") or "unknown", "language": row.get("language") or "unknown",
            "redacted": row.get("redacted")}, None


@dataclass
class _Item:
    key: tuple
    row: dict = field(compare=False)

    def __lt__(self, other):
        return self.key > other.key  # A max heap: evict the largest hash rank.


def select_first_pairs(shards, count, seed):
    import pyarrow.parquet as pq

    if count < 1:
        raise ValueError("count must be positive")
    heap, seen, audit = [], set(), Counter()
    for shard in sorted(map(Path, shards)):
        parquet = pq.ParquetFile(shard)
        required = {"conversation_id", "conversation"}
        names = parquet.schema_arrow.names
        if not required.issubset(names):
            raise ValueError(f"Missing LMSYS columns in {shard.name}")
        columns = [c for c in ["conversation_id", "conversation", "model", "language", "redacted"]
                   if c in names]
        source_row = 0
        for batch in parquet.iter_batches(batch_size=2048, columns=columns):
            for raw in batch.to_pylist():
                row, reason = first_pair(raw)
                audit["source_rows"] += 1
                if row is None:
                    audit["skipped_" + reason] += 1
                else:
                    cid = row["conversation_id"]
                    if cid in seen:
                        raise ValueError("Duplicate eligible conversation_id in source")
                    seen.add(cid)
                    audit["eligible_conversations"] += 1
                    rank = hashlib.sha256(f"{seed}\0{cid}".encode("utf-8")).hexdigest()
                    row.update(source_shard=shard.name, source_shard_row=source_row)
                    item = _Item((rank, cid), row)
                    if len(heap) < count:
                        heapq.heappush(heap, item)
                    elif item.key < heap[0].key:
                        heapq.heapreplace(heap, item)
                source_row += 1
        print(f"Scanned {shard.name}: {audit['source_rows']} rows, "
              f"{audit['eligible_conversations']} eligible", flush=True)
    if len(heap) != count:
        raise ValueError(f"Need {count} eligible conversations; found {len(heap)}")
    return [item.row for item in sorted(heap, key=lambda x: x.key)], dict(audit)


def verify_download(directory, manifest, repo, revision, suffix=None):
    if manifest["repo_id"] != repo or manifest["revision"] != revision:
        raise ValueError("Downloaded asset identity differs from the recipe")
    paths = []
    for name, details in manifest["files"].items():
        path = (Path(directory) / name).resolve()
        if not path.is_relative_to(Path(directory).resolve()):
            raise ValueError("Manifest path escapes the asset directory")
        if path.stat().st_size != details["bytes"] or file_sha256(path) != details["sha256"]:
            raise ValueError(f"Downloaded asset changed: {name}")
        if suffix is None or name.endswith(suffix):
            paths.append(path)
    if not paths:
        raise ValueError("No matching asset files")
    return paths


def validate_prepared(path):
    manifest, frames = load_prepared(path)
    for key in ["sample_id", "group_id", "conversation_id"]:
        sets = {s: set(frame[key]) for s, frame in frames.items()}
        if any(sets[a] & sets[b] for a, b in [("train", "validation"), ("train", "test"),
                                             ("validation", "test")]):
            raise ValueError(f"Cross-split overlap: {key}")
    prompts = {s: set(frame["query"].map(normalize_prompt)) for s, frame in frames.items()}
    if any(prompts[a] & prompts[b] for a, b in [("train", "validation"), ("train", "test"),
                                              ("validation", "test")]):
        raise ValueError("Cross-split normalized prompt overlap")
    definition = manifest["label_definition"]
    threshold = frames["train"].output_len.quantile(definition["quantile"], interpolation="linear")
    if threshold != definition["length_threshold"]:
        raise ValueError("Length threshold is not the declared training quantile")
    for frame in frames.values():
        if "response" in frame or not frame.L_star.eq((frame.output_len > threshold).astype(int)).all():
            raise ValueError("Response leakage or inconsistent labels")
        if frame.L_star.nunique() != 2:
            raise ValueError("A split lacks one class")
    return manifest


def build_dataset(shards, tokenizer, recipe, config, out, *, source_manifest, tokenizer_manifest):
    if (recipe["schema_version"] != 1 or recipe["sampling_algorithm"] != "sha256_bottom_k_first_pair_v1"
            or any(recipe[k] for k in ["add_special_tokens", "truncation", "apply_chat_template"])):
        raise ValueError("Unsupported recipe")
    out = fresh_directory(out)
    rows, audit = select_first_pairs(shards, recipe["rows"], recipe["sampling_seed"])
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        for column, length in [("query", "input_len"), ("response", "output_len")]:
            encoded = tokenizer([r[column] for r in batch], add_special_tokens=False,
                                truncation=False, padding=False, return_attention_mask=False)
            for row, ids in zip(batch, encoded["input_ids"], strict=True):
                row[length] = len(ids)
                if not row[length]:
                    raise ValueError("An eligible nonempty text tokenized to zero tokens")
        if start % 5120 == 0 or start + 256 >= len(rows):
            print(f"Tokenized {min(start + 256, len(rows))}/{len(rows)} pairs", flush=True)
    frame = pd.DataFrame(rows)
    raw = out / "full_training.csv"
    frame.to_csv(raw, index=False, lineterminator="\n")
    config = {**config, "seed": recipe["split_seed"], "data": {**config["data"]}}
    config["data"].update(
        quantile=recipe["quantile"], group_column="conversation_id",
        source=(f"{recipe['dataset_repo']}@{recipe['dataset_revision']}; "
                f"sha256_bottom_k_first_pair_v1; n={recipe['rows']}; seed={recipe['sampling_seed']}; "
                f"recipe_sha256={digest(recipe)}"),
        target_model="mixed: original LMSYS model field; generation revisions/settings unavailable",
        length_tokenizer=(f"{recipe['length_tokenizer_repo']}@{recipe['length_tokenizer_revision']}; "
                          "add_special_tokens=false; truncation=false; no chat template"),
    )
    write_json(out / "prepare_config.json", config)
    prepare(raw, out / "prepared", config)
    prepared = validate_prepared(out / "prepared")
    if prepared["audit"]["valid_rows"] != len(rows):
        raise ValueError("Preparation unexpectedly dropped an already validated sampled row")
    report = {
        "schema_version": 1, "environment": environment(), "recipe": recipe,
        "recipe_sha256": digest(recipe), "processing_code_sha256": file_sha256(__file__),
        "source_download": source_manifest, "tokenizer_download": tokenizer_manifest,
        "scope": "New deterministic first-turn subset; legacy 50k membership is unknown.",
        "prompt_scope": "First user message only, with original text preserved; no system/history/answer.",
        "length_scope": "Qwen-tokenized original LMSYS text; not original backend generation token counts.",
        "filters": "Valid first user/assistant pair only; no additional language/model/moderation filter.",
        "generation_settings": "Original mixed backends; decoding limits and censoring are unknown.",
        "audit": {**audit, "sampled_rows": len(frame), "selection_order": "ascending SHA256(seed NUL conversation_id)"},
        "source_csv": {"name": raw.name, "sha256": file_sha256(raw)},
        "selected_conversation_ids_sha256": digest(frame.conversation_id.tolist()),
        "model_counts": frame.model.value_counts().to_dict(),
        "language_counts": frame.language.value_counts().to_dict(),
        "token_lengths": {key: {"min": int(frame[key].min()), "max": int(frame[key].max()),
                                "mean": float(frame[key].mean()),
                                "quantiles": {str(q): float(frame[key].quantile(q)) for q in [0.5, 0.85, 0.95, 0.99]}}
                          for key in ["input_len", "output_len"]},
        "dataset_id": prepared["dataset_id"], "label_definition": prepared["label_definition"],
        "splits": prepared["splits"], "prepared_audit": prepared["audit"],
        "validation": "hashes, train-only quantile, labels and group/conversation/prompt separation passed",
    }
    write_json(out / "data_report.json", report)
    return report
