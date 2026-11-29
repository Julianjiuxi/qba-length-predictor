import numpy as np
import pandas as pd
import pytest

from qba_predictor.artifacts import load_prepared, read_json, write_json
from qba_predictor.config import load_config, merge
from qba_predictor.data import group_ids, normalize_prompt, prepare


def test_train_only_quantile_and_zero_group_overlap(prepared_data):
    path, config, manifest = prepared_data
    _, frames = load_prepared(path)
    expected = float(frames["train"].output_len.quantile(config["data"]["quantile"]))
    assert manifest["label_definition"]["length_threshold"] == expected
    for split, frame in frames.items():
        assert np.array_equal(frame.L_star, (frame.output_len > expected).astype(int))
        assert "response" not in frame
        for other, second in frames.items():
            if split != other:
                assert set(frame.group_id).isdisjoint(second.group_id)


def test_connected_prompt_and_conversation_groups():
    frame = pd.DataFrame(
        {
            "sample_id": list("abcde"),
            "query": ["Same  prompt", "Same\nprompt", "Different", "Other", "separate"],
            "conversation": ["one", "two", "two", "three", "four"],
        }
    )
    groups = group_ids(frame, "conversation")
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[2] and groups[4] != groups[3]
    assert normalize_prompt("Ａ  B") == "A B"


def test_split_tampering_is_detected(prepared_data):
    path, _, _ = prepared_data
    with (path / "test.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_prepared(path)


def test_prepare_does_not_overwrite(prepared_data):
    folder, config, _ = prepared_data
    with pytest.raises(ValueError, match="not empty"):
        prepare(folder.parent / "source.csv", folder, config)


def test_unknown_config_keys_fail():
    with pytest.raises(ValueError, match="Unknown configuration key"):
        merge(load_config(), {"training": {"epohcs": 3}})


def test_manifest_label_event_cannot_change_silently(prepared_data):
    path, _, _ = prepared_data
    manifest = read_json(path / "manifest.json")
    manifest["label_definition"]["length_threshold"] = 371
    write_json(path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="identity mismatch"):
        load_prepared(path)
