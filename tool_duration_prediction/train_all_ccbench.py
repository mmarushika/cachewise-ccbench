#!/usr/bin/env python3
"""Run the full CC-Bench tool duration prediction pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent


def run(script: str, extra: list[str] | None = None) -> None:
    cmd = [sys.executable, str(PACKAGE_DIR / script), *(extra or [])]
    subprocess.run(cmd, check=True, cwd=str(PACKAGE_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parsed-traces",
        type=Path,
        default=ROOT / "parsed_traces/cc-bench",
        help="Input CC-Bench parsed_traces directory",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=ROOT / "parsed_traces/cc-bench/train_test_split.json",
        help="Train/test split JSON file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "workload_analysis/cc-bench",
        help="Output directory for CC-Bench models and stats",
    )
    args = parser.parse_args()

    tool_calls_path = args.output / "all_tool_calls.json"

    print("\n=== Step 1: Extract tool call dataset from CC-Bench parsed traces ===")
    run(
        "extract_tool_calls_ccbench.py",
        ["--input", str(args.parsed_traces), "--output", str(tool_calls_path)],
    )

    print("\n=== Step 2: Train TF-IDF duration clusters on CC-Bench training split ===")
    run(
        "build_clusters_ccbench.py",
        [
            "--dataset",
            str(tool_calls_path),
            "--splits",
            str(args.splits),
            "--output",
            str(args.output),
        ],
    )

    print(f"\nCC-Bench pipeline complete. Models and stats in {args.output}")


if __name__ == "__main__":
    main()
