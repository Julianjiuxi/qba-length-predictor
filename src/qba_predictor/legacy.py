"""Audit collaborator artifacts without executing or relabeling them."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import file_sha256, write_json
from .metrics import evaluate


def audit_legacy(archive, output):
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()

        def find(suffix):
            matches = [n for n in names if n.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"Expected one archive member: {suffix}")
            return matches[0]

        frame = pd.read_csv(io.BytesIO(z.read(find("lmsys_deberta_label_predictions_formal.csv"))))
        thresholds = pd.read_csv(io.BytesIO(z.read(find("lmsys_deberta_threshold_info.csv")))).iloc[0]
        script = z.read(find("train_deberta_lmsys_autodl.py")).decode("utf-8")
        notebook = json.loads(z.read(find("DeBERTa_Q85_All_Schedulers_VSCode.ipynb")))
        length_threshold = float(thresholds.length_threshold)
        if not np.array_equal((frame.output_len > length_threshold).astype(int), frame.L_star):
            raise ValueError("Legacy labels do not match their declared length cutoff")
        metrics = {}
        for name, threshold, col in [
            ("default", 0.5, "L_hat_deberta_default"),
            ("prior_match", float(thresholds.deberta_calib_threshold), "L_hat_deberta_calib"),
            ("accuracy", float(thresholds.deberta_accuracy_optimized_threshold), "L_hat_deberta_acc_opt"),
        ]:
            if not np.array_equal((frame.deberta_long_prob >= threshold).astype(int), frame[col]):
                raise ValueError(f"Legacy threshold mismatch: {name}")
            metrics[name] = evaluate(frame.L_star, frame.deberta_long_prob, threshold, frame.output_len)
        result = {
            "archive_filename": Path(archive).name,
            "archive_sha256": file_sha256(archive),
            "evidence_label": "legacy-Q70; not a Q85 benchmark",
            "length_threshold": length_threshold,
            "script_contains_quantile_0_7": "quantile(0.7)" in script,
            "n": len(frame),
            "metrics": metrics,
            "notebook_executed_cells": sum(c.get("execution_count") is not None for c in notebook["cells"]),
            "missing_handoff_items": [
                "trained checkpoint",
                "full training source data",
                "Q85 test predictions",
                "Q85 training configuration",
                "run_q85_deberta_all_schedulers.py",
            ],
            "members": [
                {"name": n, "sha256": hashlib.sha256(z.read(n)).hexdigest(), "bytes": z.getinfo(n).file_size}
                for n in names
                if not n.endswith("/")
            ],
        }
    write_json(output, result)
    return result
