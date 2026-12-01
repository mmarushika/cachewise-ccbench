#!/usr/bin/env python3
"""Extract parsed events.json and train/test splits for CC-Bench (GLM-4.5)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from event_parser_ccbench import (
    events_to_dict,
    parse_ccbench_trajectory,
)

DEFAULT_RAW_DIR = ROOT / "raw_traces/cc-bench"
DEFAULT_PARSED_DIR = ROOT / "parsed_traces/cc-bench"


def discover_ccbench_raw_files(input_dir: Path) -> list[Path]:
    """Find CC-Bench session JSONL files under input_dir."""
    files: list[Path] = []
    for path in sorted(input_dir.rglob("*.jsonl")):
        if path.name == "manifest.json":
            continue
        files.append(path)
    return files


def load_raw_entries_from_jsonl(jsonl_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load raw entries and row-level metadata from session JSONL."""
    entries: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not meta:
                meta = {
                    "row_id": item.get("row_id"),
                    "task_id": item.get("task_id"),
                    "model_name": item.get("model_name", "GLM-4.5"),
                    "session_id": item.get("synthetic_session_id"),
                }
            entries.append(item)
    return entries, meta


def compute_task_disjoint_split(
    sessions: list[dict[str, Any]],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute deterministic 80/20 task-disjoint split on task_id."""
    unique_tasks = sorted(list({int(s["task_id"]) for s in sessions}))
    rng = random.Random(seed)
    shuffled_tasks = list(unique_tasks)
    rng.shuffle(shuffled_tasks)

    n_train = int(round(len(shuffled_tasks) * train_ratio))
    train_tasks = sorted(shuffled_tasks[:n_train])
    test_tasks = sorted(shuffled_tasks[n_train:])
    train_task_set = set(train_tasks)

    train_sessions: list[str] = []
    test_sessions: list[str] = []
    task_to_session: dict[str, str] = {}
    session_to_split: dict[str, str] = {}

    for s in sessions:
        t_id = int(s["task_id"])
        sess_id = s["session_id"]
        task_to_session[str(t_id)] = sess_id
        if t_id in train_task_set:
            train_sessions.append(sess_id)
            session_to_split[sess_id] = "train"
        else:
            test_sessions.append(sess_id)
            session_to_split[sess_id] = "test"

    return {
        "seed": seed,
        "train_ratio": train_ratio,
        "total_tasks": len(unique_tasks),
        "total_sessions": len(sessions),
        "num_train_tasks": len(train_tasks),
        "num_test_tasks": len(test_tasks),
        "num_train_sessions": len(train_sessions),
        "num_test_sessions": len(test_sessions),
        "train_tasks": train_tasks,
        "test_tasks": test_tasks,
        "train_sessions": sorted(train_sessions),
        "test_sessions": sorted(test_sessions),
        "task_to_session": task_to_session,
        "session_to_split": session_to_split,
    }


def extract_events_ccbench(
    input_dir: Path,
    output_dir: Path,
    split_seed: int = 42,
    train_ratio: float = 0.8,
) -> dict[str, Any]:
    jsonl_files = discover_ccbench_raw_files(input_dir)
    if not jsonl_files:
        raise FileNotFoundError(f"No .jsonl files found under {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_sessions: list[dict[str, Any]] = []
    all_diagnostics: list[dict[str, Any]] = []

    global_tool_calls = 0
    global_matched_calls = 0
    global_unmatched_calls = 0
    global_llm_calls = 0
    global_invocations: set[str] = set()
    global_duplicate_invocations = 0
    global_negative_durations = 0
    global_invalid_timestamps = 0

    print(f"Extracting events from {len(jsonl_files)} raw session files...")
    for jsonl_path in jsonl_files:
        entries, meta = load_raw_entries_from_jsonl(jsonl_path)
        row_id = meta["row_id"]
        task_id = meta["task_id"]
        model_name = meta.get("model_name", "GLM-4.5")
        session_id = meta.get("session_id") or f"ccbench_row_{row_id}"

        events, diag = parse_ccbench_trajectory(
            trajectory=entries,
            row_id=row_id,
            task_id=task_id,
            model_name=model_name,
        )

        # Check global invocation ID duplicates across rows
        for e in events:
            if e.event_type == "tool_call":
                if e.tool_use_id in global_invocations:
                    global_duplicate_invocations += 1
                global_invocations.add(e.tool_use_id)

        events_dict = events_to_dict(events)

        task_dir_name = f"task_{task_id:04d}"
        session_out_dir = output_dir / task_dir_name / session_id
        session_out_dir.mkdir(parents=True, exist_ok=True)
        events_json_path = session_out_dir / "events.json"

        with events_json_path.open("w", encoding="utf-8") as f:
            json.dump(events_dict, f, indent=2, ensure_ascii=False)
            f.write("\n")

        rel_out = events_json_path.relative_to(ROOT)
        rel_in = jsonl_path.relative_to(ROOT)

        global_tool_calls += diag["num_tool_calls"]
        global_matched_calls += diag["matched_tool_calls"]
        global_unmatched_calls += diag["unmatched_tool_calls"]
        global_llm_calls += diag["num_llm_calls"]
        global_negative_durations += diag["negative_durations"]
        global_invalid_timestamps += diag["invalid_timestamps"]

        session_info = {
            "row_id": row_id,
            "task_id": task_id,
            "model_name": model_name,
            "session_id": session_id,
            "input_path": str(rel_in),
            "output_path": str(rel_out),
            "num_events": len(events),
            "num_llm_calls": diag["num_llm_calls"],
            "num_tool_calls": diag["num_tool_calls"],
            "matched_tool_calls": diag["matched_tool_calls"],
            "unmatched_tool_calls": diag["unmatched_tool_calls"],
            "negative_durations": diag["negative_durations"],
        }
        manifest_sessions.append(session_info)
        all_diagnostics.append(diag)

    # Deterministic train/test task-disjoint split
    split_info = compute_task_disjoint_split(
        manifest_sessions, train_ratio=train_ratio, seed=split_seed
    )

    # Persist train/test split assignments
    split_path = output_dir / "train_test_split.json"
    with split_path.open("w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)
        f.write("\n")

    # Also persist to tool_duration_prediction/datasets/splits/
    shared_splits_dir = ROOT / "tool_duration_prediction/datasets/splits"
    shared_splits_dir.mkdir(parents=True, exist_ok=True)
    shared_split_path = shared_splits_dir / "ccbench_train_sessions.json"
    with shared_split_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "train_sessions": split_info["train_sessions"],
                "train_session_count": split_info["num_train_sessions"],
                "test_sessions": split_info["test_sessions"],
                "test_session_count": split_info["num_test_sessions"],
                "source": "ccbench_task_disjoint_80_20",
                "seed": split_seed,
                "train_tasks": split_info["train_tasks"],
                "test_tasks": split_info["test_tasks"],
            },
            f,
            indent=2,
        )
        f.write("\n")

    manifest = {
        "version": "1.0",
        "dataset_name": "zai-org/CC-Bench-trajectories",
        "model_name": "GLM-4.5",
        "num_rows": len(manifest_sessions),
        "num_sessions": len(manifest_sessions),
        "num_tasks": len(set(s["task_id"] for s in manifest_sessions)),
        "total_llm_calls": global_llm_calls,
        "total_tool_calls": global_tool_calls,
        "matched_tool_calls_with_valid_duration": global_matched_calls,
        "unmatched_tool_calls": global_unmatched_calls,
        "duplicate_invocation_ids": global_duplicate_invocations,
        "negative_durations": global_negative_durations,
        "invalid_timestamps": global_invalid_timestamps,
        "split_summary": {
            "num_train_tasks": split_info["num_train_tasks"],
            "num_test_tasks": split_info["num_test_tasks"],
            "num_train_sessions": split_info["num_train_sessions"],
            "num_test_sessions": split_info["num_test_sessions"],
            "split_file": str(split_path.relative_to(ROOT)),
        },
        "sessions": manifest_sessions,
    }

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(f"\nWrote {len(manifest_sessions)} parsed sessions to {output_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Split assignments: {split_path}")
    print(
        f"Summary: {global_llm_calls} LLM calls, {global_tool_calls} tool calls "
        f"({global_matched_calls} matched, {global_unmatched_calls} unmatched)"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Input directory of CC-Bench raw traces",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PARSED_DIR,
        help="Output directory for CC-Bench parsed traces",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/test split",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Training fraction for task-disjoint split",
    )
    args = parser.parse_args()

    extract_events_ccbench(
        input_dir=args.input,
        output_dir=args.output,
        split_seed=args.seed,
        train_ratio=args.train_ratio,
    )


if __name__ == "__main__":
    main()
