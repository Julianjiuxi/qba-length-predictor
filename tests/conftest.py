import importlib.util
import sys

# Some Windows torch/sklearn wheels conflict if their DLLs load in the reverse order.
if sys.platform == "win32" and importlib.util.find_spec("torch") is not None:
    import torch  # noqa: F401 -- initialize Windows DLLs before numpy/sklearn

import numpy as np
import pandas as pd
import pytest

from qba_predictor.config import load_config
from qba_predictor.data import prepare


@pytest.fixture
def prepared_data(tmp_path):
    rng = np.random.default_rng(9)
    n = 400
    output = rng.integers(1, 800, n)
    frame = pd.DataFrame(
        {
            "query": [
                f"request {i} {'detailed explanation' if output[i] > 500 else 'brief answer'}"
                for i in range(n)
            ],
            "input_len": (output // 5 + rng.integers(1, 20, n)).astype(int),
            "output_len": output,
            "response": "not used by classifier",
        }
    )
    source = tmp_path / "source.csv"
    frame.to_csv(source, index=False)
    config = load_config()
    config["evaluation"]["bootstrap_repeats"] = 5
    folder = tmp_path / "prepared"
    manifest = prepare(source, folder, config)
    return folder, config, manifest
