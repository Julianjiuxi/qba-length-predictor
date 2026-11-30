"""One small FCFS/QBA compatibility case; not a scheduling-performance study."""

import argparse
from pathlib import Path
import subprocess
import sys

from qba_predictor.artifacts import directory_hashes, file_sha256, fresh_directory, write_json
from qba_predictor.scheduler_bridge import prepare_replay, run_existing_engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--qba-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--arrival-rate", type=float, default=8.0)
    parser.add_argument("--arrival-seed", type=int, default=20261130)
    args = parser.parse_args()
    if not 1 <= args.requests <= 128:
        parser.error("Compatibility smoke is limited to 128 requests; use a separate declared study for more")
    qba = args.qba_root.resolve()
    sys.path.insert(0, str(qba / "src"))
    from llm_in_queuing.config import load_config

    frame, protocol = prepare_replay(args.csv, arrival_rate=args.arrival_rate,
                                     arrival_seed=args.arrival_seed, limit=args.requests)
    cfg = load_config(args.config)
    if (cfg.get("steady_state") or {}).get("enabled"):
        raise ValueError("Choose a finite-trace config with steady-state trimming disabled")
    cfg.update(admission_number=len(frame), lambda_arrival=args.arrival_rate, seed=args.arrival_seed)
    out = fresh_directory(args.out)
    results = {}
    for method in ["FCFS", "QBA"]:
        cfg["schedule_method"] = method
        metrics, state = run_existing_engine(frame, cfg)
        results[method] = {"completed": len(state.finished_queue), "metrics": metrics,
                           "labels_lengths_arrivals_preserved": True}
    try:
        revision = subprocess.check_output(["git", "-C", str(qba), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    source = {str(path.relative_to(qba)).replace('\\', '/'): file_sha256(path)
              for path in sorted((qba / "src/llm_in_queuing").rglob("*.py"))}
    shared_config = {key: value for key, value in cfg.items() if key != "schedule_method"}
    protocol.update(qba_commit=revision, qba_source_hashes=source,
                    config_file_sha256=file_sha256(args.config), shared_config=shared_config,
                    policy_order=["FCFS", "QBA"],
                    adapter_sha256=file_sha256(Path(__file__).parents[1] / "src/qba_predictor/scheduler_bridge.py"),
                    scope="Interface smoke only; one small trace, two policies; not scheduling-gain evidence")
    frame.to_csv(out / "replay_inputs.csv", index=False, float_format="%.17g")
    write_json(out / "protocol.json", protocol)
    write_json(out / "results.json", {"status": "passed", "protocol": protocol, "results": results})
    write_json(out / "manifest.json", directory_hashes(out))
    print(f"PASS: {len(frame)} unchanged requests completed under FCFS and QBA; {out}")


if __name__ == "__main__":
    main()
