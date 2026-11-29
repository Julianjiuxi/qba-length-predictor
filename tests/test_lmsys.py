import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from qba_predictor.config import load_config
from qba_predictor.lmsys import build_dataset, first_pair, select_first_pairs, validate_prepared


def conversation(i):
    return {"conversation_id": str(i), "model": "synthetic", "language": "English", "redacted": False,
            "conversation": [{"role": "user", "content": f"prompt {i}"},
                             {"role": "assistant", "content": "answer " * (i % 97 + 1)}]}


def test_first_pair_excludes_answers_and_later_context():
    source = conversation(1)
    source["conversation"].extend([{"role": "user", "content": "later question"},
                                    {"role": "assistant", "content": "later answer"}])
    row, reason = first_pair(source)
    assert reason is None and row["query"] == "prompt 1" and row["response"] == "answer answer "
    source["conversation"].insert(0, {"role": "system", "content": "unserialized context"})
    assert first_pair(source)[1] == "nonstandard_first_roles"


def test_sampling_is_order_independent_and_checks_duplicates(tmp_path):
    rows = [conversation(i) for i in range(100)]
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    pq.write_table(pa.Table.from_pylist(rows), a)
    pq.write_table(pa.Table.from_pylist(rows[::-1]), b)
    selected_a, audit = select_first_pairs([a], 20, 42)
    selected_b, _ = select_first_pairs([b], 20, 42)
    assert [r["conversation_id"] for r in selected_a] == [r["conversation_id"] for r in selected_b]
    assert audit == {"source_rows": 100, "eligible_conversations": 100}
    assert len({r["conversation_id"] for r in selected_a}) == 20
    with pytest.raises(ValueError, match="Duplicate eligible"):
        select_first_pairs([a, b], 20, 42)


def test_prepared_data_reproducible_and_response_free(tmp_path):
    source = tmp_path / "source.parquet"
    rows = [conversation(i) for i in range(400)]
    # Shared normalized prompts must stay in the same split.
    for i in range(10):
        rows[i]["conversation"][0]["content"] = "same   prompt"
    pq.write_table(pa.Table.from_pylist(rows), source)

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            assert kwargs == {"add_special_tokens": False, "truncation": False,
                              "padding": False, "return_attention_mask": False}
            return {"input_ids": [list(range(len(text.split()))) for text in texts]}

    recipe = {"schema_version": 1, "sampling_algorithm": "sha256_bottom_k_first_pair_v1", "rows": 400,
              "sampling_seed": 42, "split_seed": 42, "quantile": 0.85, "add_special_tokens": False,
              "truncation": False, "apply_chat_template": False, "dataset_repo": "synthetic",
              "dataset_revision": "test", "length_tokenizer_repo": "synthetic",
              "length_tokenizer_revision": "test"}
    reports = [build_dataset([source], Tokenizer(), recipe, load_config(), tmp_path / name,
                             source_manifest={}, tokenizer_manifest={}) for name in ["first", "second"]]
    assert reports[0]["dataset_id"] == reports[1]["dataset_id"]
    assert sum(s["rows"] for s in reports[0]["splits"].values()) == 400
    prepared = tmp_path / "first" / "prepared"
    manifest = validate_prepared(prepared)
    assert manifest["audit"]["duplicate_prompt_rows"] == 9
    raw = pd.read_csv(tmp_path / "first" / "full_training.csv")
    assert "response" in raw
    assert all("response" not in pd.read_csv(prepared / f"{s}.csv") for s in manifest["splits"])
    # A modification must fail integrity validation, even if labels were not changed.
    with (prepared / "test.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="split hash mismatch"):
        validate_prepared(prepared)
