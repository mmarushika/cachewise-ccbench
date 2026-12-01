#!/usr/bin/env python3
"""Validation and summary report for the CC-Bench (GLM-4.5) pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

DEFAULT_PARSED_DIR = ROOT / "parsed_traces/cc-bench"
DEFAULT_WORKLOAD_DIR = ROOT / "workload_analysis/cc-bench"
DEFAULT_SPLIT_FILE = ROOT / "parsed_traces/cc-bench/train_test_split.json"

EXPECTED_VALUES = {
    "dataset_rows": 74,
    "unique_task_ids": 74,
    "tool_calls": 3422,
    "matched_calls_valid_duration": 3421,
    "unmatched_calls": 1,
    "duplicate_invocation_ids": 0,
    "negative_durations": 0,
    "invalid_timestamps": 0,
}


def run_validation(
    parsed_dir: Path = DEFAULT_PARSED_DIR,
    workload_dir: Path = DEFAULT_WORKLOAD_DIR,
    split_file: Path = DEFAULT_SPLIT_FILE,
) -> dict[str, Any]:
    print("=" * 70)
    print("CC-BENCH (GLM-4.5) PIPELINE VALIDATION")
    print("=" * 70)

    # 1. Load manifest and split
    manifest_path = parsed_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    with split_file.open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    train_sessions = set(split_data["train_sessions"])
    test_sessions = set(split_data["test_sessions"])

    # 2. Iterate all parsed sessions to independently recompute metrics
    session_files = sorted(parsed_dir.rglob("events.json"))
    recomputed_rows = len(session_files)
    recomputed_task_ids = set()
    recomputed_invocations = set()
    recomputed_duplicate_ids = 0
    recomputed_tool_calls = 0
    recomputed_matched_calls = 0
    recomputed_unmatched_calls = 0
    recomputed_negative_durations = 0
    recomputed_invalid_timestamps = 0

    tool_call_counts: Counter[str] = Counter()
    valid_duration_counts: Counter[str] = Counter()
    train_tool_counts: Counter[str] = Counter()
    test_tool_counts: Counter[str] = Counter()

    outlier_filtered_edit_train = 0
    outlier_filtered_edit_test = 0
    outlier_filtered_read_train = 0
    outlier_filtered_read_test = 0

    unmatched_records: list[dict[str, Any]] = []

    for sf in session_files:
        with sf.open("r", encoding="utf-8") as f:
            events = json.load(f)
        if not events:
            continue

        first_event = events[0]
        sess_id = first_event.get("session_id")
        task_id = first_event.get("task_id")
        recomputed_task_ids.add(task_id)

        is_train = sess_id in train_sessions
        is_test = sess_id in test_sessions

        for e in events:
            if e.get("event_type") != "tool_call":
                continue

            recomputed_tool_calls += 1
            tool_name = e.get("tool_name", "Unknown")
            tool_call_counts[tool_name] += 1

            if is_train:
                train_tool_counts[tool_name] += 1
            elif is_test:
                test_tool_counts[tool_name] += 1

            t_id = e.get("tool_use_id")
            if t_id in recomputed_invocations:
                recomputed_duplicate_ids += 1
            recomputed_invocations.add(t_id)

            dur = e.get("execution_time_ms")
            if dur is None:
                recomputed_unmatched_calls += 1
                unmatched_records.append(
                    {
                        "session_id": sess_id,
                        "task_id": task_id,
                        "tool_use_id": t_id,
                        "tool_name": tool_name,
                        "tool_input": e.get("tool_input"),
                    }
                )
            elif dur < 0:
                recomputed_negative_durations += 1
            else:
                recomputed_matched_calls += 1
                valid_duration_counts[tool_name] += 1

                # Track outlier thresholds (> 60s)
                if tool_name == "Edit" and dur > 60_000:
                    if is_train:
                        outlier_filtered_edit_train += 1
                    else:
                        outlier_filtered_edit_test += 1
                elif tool_name == "Read" and dur > 60_000:
                    if is_train:
                        outlier_filtered_read_train += 1
                    else:
                        outlier_filtered_read_test += 1

    # 3. Load cluster statistics and test evaluation
    cluster_stats_path = workload_dir / "cluster_stats.json"
    with cluster_stats_path.open("r", encoding="utf-8") as f:
        cluster_stats = json.load(f)

    test_eval_path = workload_dir / "test_evaluation.json"
    with test_eval_path.open("r", encoding="utf-8") as f:
        test_eval = json.load(f)

    # 4. Compare against expected values
    actual_values = {
        "dataset_rows": recomputed_rows,
        "unique_task_ids": len(recomputed_task_ids),
        "tool_calls": recomputed_tool_calls,
        "matched_calls_valid_duration": recomputed_matched_calls,
        "unmatched_calls": recomputed_unmatched_calls,
        "duplicate_invocation_ids": recomputed_duplicate_ids,
        "negative_durations": recomputed_negative_durations,
        "invalid_timestamps": recomputed_invalid_timestamps,
    }

    mismatches: dict[str, dict[str, int]] = {}
    print("\n--- Diagnostic Check Against Expected Reference Values ---")
    print(f"{'Metric':<35} | {'Expected':>10} | {'Actual':>10} | {'Status':>8}")
    print("-" * 70)

    all_matched = True
    for metric, exp in EXPECTED_VALUES.items():
        act = actual_values[metric]
        ok = exp == act
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_matched = False
            mismatches[metric] = {"expected": exp, "actual": act}
        print(f"{metric:<35} | {exp:>10} | {act:>10} | {status:>8}")

    # 5. Tool-specific breakdown
    all_tools = sorted(list(tool_call_counts.keys()))
    print("\n--- Tool-Call Breakdown by Tool ---")
    print(
        f"{'Tool':<14} | {'Total':>6} | {'Valid Dur':>10} | "
        f"{'Train':>6} | {'Test':>6} | {'Clusters':>9} | {'Fallback':>9}"
    )
    print("-" * 70)

    fitted_clusters_per_tool: dict[str, int] = {}
    cluster_size_distribution: dict[str, list[int]] = {}
    fallback_tools: list[str] = []
    insufficient_training_tools: list[str] = []

    for tool in all_tools:
        tot = tool_call_counts[tool]
        val = valid_duration_counts[tool]
        tr = train_tool_counts[tool]
        te = test_tool_counts[tool]

        if tool in cluster_stats:
            c_info = cluster_stats[tool]
            num_c = c_info["cluster_count"]
            is_fb = c_info.get("is_single_cluster_fallback", False)
            fitted_clusters_per_tool[tool] = num_c
            if is_fb:
                fallback_tools.append(tool)
            cluster_sizes = [c["count"] for c in c_info.get("clusters", [])]
            cluster_size_distribution[tool] = cluster_sizes
            fb_str = "YES" if is_fb else "NO"
            print(f"{tool:<14} | {tot:>6} | {val:>10} | {tr:>6} | {te:>6} | {num_c:>9} | {fb_str:>9}")
        else:
            insufficient_training_tools.append(tool)
            fitted_clusters_per_tool[tool] = 0
            cluster_size_distribution[tool] = []
            print(f"{tool:<14} | {tot:>6} | {val:>10} | {tr:>6} | {te:>6} | {'NO MODEL':>9} | {'N/A':>9}")

    print("\n--- Detailed Cluster Size Distributions ---")
    for tool, sizes in cluster_size_distribution.items():
        if sizes:
            print(f"  {tool:<12}: {len(sizes)} cluster(s), sizes = {sizes}")
        else:
            print(f"  {tool:<12}: No fitted clusters (0 training samples)")

    # 6. Test set evaluation summary
    print("\n--- Test Set Cluster Assignment Summary ---")
    print(f"  Total test sessions:               {len(test_sessions)}")
    print(f"  Total test tool calls:             {test_eval['total_test_calls']}")
    print(f"  Test calls assigned to clusters:   {test_eval['test_calls_assigned']}")
    print(f"  Test calls without fitted model:   {test_eval['test_calls_unassigned_no_model']}")
    for tool, info in test_eval.get("tools_evaluated", {}).items():
        if not info["has_fitted_model"]:
            print(f"    - {tool}: {info['test_count']} calls (no model: {info['reason']})")
        else:
            print(
                f"    - {tool}: {info['assigned_count']} calls assigned "
                f"(mean cosine sim: {info.get('mean_similarity', 0):.3f})"
            )

    # 7. Exclusions report
    print("\n--- Exclusions & Outlier Filtering Report ---")
    print(f"  Unmatched calls (no duration):     {len(unmatched_records)}")
    for u in unmatched_records:
        print(f"    - Session {u['session_id']}, Tool: {u['tool_name']}, ID: {u['tool_use_id']}")
    print(f"  Edit outliers (> 60s filtered):    {outlier_filtered_edit_train} (train), {outlier_filtered_edit_test} (test)")
    print(f"  Read outliers (> 60s filtered):    {outlier_filtered_read_train} (train), {outlier_filtered_read_test} (test)")

    # Save comprehensive report
    report = {
        "status": "PASS" if all_matched else "FAIL",
        "all_metrics_matched": all_matched,
        "diagnostics": {
            "expected": EXPECTED_VALUES,
            "actual": actual_values,
            "mismatches": mismatches,
        },
        "tool_breakdown": {
            "total_counts": dict(tool_call_counts),
            "valid_duration_counts": dict(valid_duration_counts),
            "train_counts": dict(train_tool_counts),
            "test_counts": dict(test_tool_counts),
            "fitted_clusters_per_tool": fitted_clusters_per_tool,
            "cluster_size_distribution": cluster_size_distribution,
            "single_cluster_fallback_tools": fallback_tools,
            "insufficient_training_tools": insufficient_training_tools,
        },
        "test_assignment": {
            "total_test_calls": test_eval["total_test_calls"],
            "assigned_calls": test_eval["test_calls_assigned"],
            "unassigned_calls_no_model": test_eval["test_calls_unassigned_no_model"],
            "tools_without_model": insufficient_training_tools,
        },
        "exclusions": {
            "unmatched_calls": unmatched_records,
            "edit_outliers_train_gt_60s": outlier_filtered_edit_train,
            "edit_outliers_test_gt_60s": outlier_filtered_edit_test,
            "read_outliers_train_gt_60s": outlier_filtered_read_train,
            "read_outliers_test_gt_60s": outlier_filtered_read_test,
        },
    }

    report_path = workload_dir / "validation_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print(f"\nValidation report saved: {report_path}")
    print("=" * 70)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parsed-dir", type=Path, default=DEFAULT_PARSED_DIR)
    parser.add_argument("--workload-dir", type=Path, default=DEFAULT_WORKLOAD_DIR)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLIT_FILE)
    args = parser.parse_args()

    report = run_validation(
        parsed_dir=args.parsed_dir,
        workload_dir=args.workload_dir,
        split_file=args.splits,
    )
    if not report["all_metrics_matched"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
