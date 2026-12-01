#!/usr/bin/env python3
"""Ingest CC-Bench raw trajectories from Hugging Face for GLM-4.5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = ROOT / "raw_traces/cc-bench"


def ingest_ccbench(
    output_dir: Path,
    model_filter: str = "GLM-4.5",
    dataset_name: str = "zai-org/CC-Bench-trajectories",
    split: str = "train",
) -> dict[str, Any]:
    print(f"Loading dataset '{dataset_name}' (split='{split}')...")
    ds = load_dataset(dataset_name, split=split, verification_mode="no_checks")
    total_rows = len(ds)
    print(f"Total rows in dataset train split: {total_rows}")

    print(f"Filtering rows for model_name == '{model_filter}'...")
    filtered_ds = ds.filter(lambda x: x["model_name"] == model_filter)
    num_filtered = len(filtered_ds)
    print(f"Filtered rows: {num_filtered}")

    output_dir.mkdir(parents=True, exist_ok=True)
    sessions_meta: list[dict[str, Any]] = []

    for row in filtered_ds:
        row_id = int(row["id"])
        task_id = int(row["task_id"])
        model_name = str(row["model_name"])
        session_id = f"ccbench_row_{row_id}"

        task_dir = output_dir / f"task_{task_id:04d}"
        task_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = task_dir / f"{session_id}.jsonl"

        traj_raw = row["trajectory"]
        entries: list[dict[str, Any]] = (
            json.loads(traj_raw) if isinstance(traj_raw, str) else traj_raw
        )

        with jsonl_path.open("w", encoding="utf-8") as f:
            for entry in entries:
                # Add row-level metadata for traceability
                line_obj = dict(entry)
                line_obj["row_id"] = row_id
                line_obj["task_id"] = task_id
                line_obj["model_name"] = model_name
                line_obj["synthetic_session_id"] = session_id
                f.write(json.dumps(line_obj, ensure_ascii=False) + "\n")

        rel_path = jsonl_path.relative_to(ROOT)
        sessions_meta.append(
            {
                "row_id": row_id,
                "task_id": task_id,
                "model_name": model_name,
                "session_id": session_id,
                "task_category": row.get("task_category"),
                "output_path": str(rel_path),
                "num_entries": len(entries),
                "user_messages": row.get("user_messages"),
                "assistant_messages": row.get("assistant_messages"),
                "total_tokens": row.get("total_tokens"),
                "tool_calls": row.get("tool_calls"),
                "tool_failures": row.get("tool_failures"),
                "failure_rate": row.get("failure_rate"),
            }
        )

    # Sort sessions by task_id then row_id
    sessions_meta.sort(key=lambda s: (s["task_id"], s["row_id"]))

    manifest = {
        "version": "1.0",
        "dataset_name": dataset_name,
        "split": split,
        "model_name": model_filter,
        "total_dataset_rows": total_rows,
        "num_rows": num_filtered,
        "num_tasks": len(set(s["task_id"] for s in sessions_meta)),
        "num_sessions": len(sessions_meta),
        "total_transcript_entries": sum(s["num_entries"] for s in sessions_meta),
        "sessions": sessions_meta,
    }

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Saved {len(sessions_meta)} raw session JSONL files under {output_dir}")
    print(f"Raw traces manifest: {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Output directory for CC-Bench raw traces",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="GLM-4.5",
        help="Model name to filter for",
    )
    args = parser.parse_args()

    ingest_ccbench(output_dir=args.output, model_filter=args.model)


if __name__ == "__main__":
    main()
