"""Shared training/inference preprocessing; dynamic padding is applied per batch."""

from __future__ import annotations

import numpy as np


def encode_prompts(tokenizer, texts, max_length=256, truncation="head"):
    if truncation not in {"head", "head_tail"}:
        raise ValueError("Unknown truncation strategy")
    special = tokenizer.num_special_tokens_to_add(pair=False)
    budget = max_length - special
    if budget < 1:
        raise ValueError("max_length leaves no room for prompt tokens")
    raw = tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    encoded, raw_lengths = [], []
    for ids in raw:
        raw_lengths.append(len(ids) + special)
        if len(ids) > budget:
            if truncation == "head_tail":
                head = (budget + 1) // 2
                ids = ids[:head] + ids[-(budget - head) :] if budget > head else ids[:head]
            else:
                ids = ids[:budget]
        item = tokenizer.prepare_for_model(
            ids, add_special_tokens=True, truncation=False, return_attention_mask=True, verbose=False
        )
        encoded.append({k: item[k] for k in tokenizer.model_input_names if k in item})
    lengths = [len(item["input_ids"]) for item in encoded]
    return encoded, {
        "n": len(encoded),
        "truncated_fraction": float(np.mean(np.array(raw_lengths) > max_length)),
        "raw_tokens_mean": float(np.mean(raw_lengths)),
        "encoded_tokens_mean": float(np.mean(lengths)),
        "max_length": max_length,
        "truncation": truncation,
    }


class EncodedDataset:
    def __init__(self, encodings, labels=None):
        self.encodings, self.labels = encodings, labels

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, index):
        item = dict(self.encodings[index])
        if self.labels is not None:
            item["labels"] = int(self.labels[index])
        return item


class DynamicCollator:
    def __init__(self, tokenizer, multiple=None):
        self.tokenizer, self.multiple = tokenizer, multiple

    def __call__(self, items):
        import torch

        labels = [item["labels"] for item in items] if "labels" in items[0] else None
        batch = self.tokenizer.pad(
            [{k: v for k, v in item.items() if k != "labels"} for item in items],
            padding=True,
            pad_to_multiple_of=self.multiple,
            return_tensors="pt",
        )
        if labels is not None:
            batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch
