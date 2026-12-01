#!/usr/bin/env python3
"""Extract all tool calls and context from parsed CC-Bench traces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent
sys.path.insert(0, str(PACKAGE_DIR))

DEFAULT_INPUT_DIR = ROOT / "parsed_traces/cc-bench"
DEFAULT_OUTPUT_FILE = ROOT / "workload_analysis/cc-bench/all_tool_calls.json"


def iter_ccbench_events_files(events_dir: Path) -> list[Path]:
    """Find all events.json under CC-Bench parsed traces."""
    if not events_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {events_dir}")
    return sorted(events_dir.rglob("events.json"))


def load_events(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def calculate_context_at_point(events: list[dict[str, Any]], event_index: int) -> dict[str, Any]:
    context: dict[str, Any] = {
        "total_events_before": event_index,
        "llm_calls_before": 0,
        "tool_calls_before": 0,
        "total_input_tokens": 0,
        "total_cache_read_tokens": 0,
        "current_context_length": 0,
        "session_progress": 0.0,
    }
    total_events = len(events)
    if total_events > 0:
        context["session_progress"] = event_index / total_events

    current_context = 0
    for i in range(min(event_index, len(events))):
        event = events[i]
        if event.get("event_type") == "llm_call":
            context["llm_calls_before"] += 1
            input_tokens = event.get("input_tokens", 0) or 0
            cache_read = event.get("cache_read_input_tokens", 0) or 0
            context["total_input_tokens"] += input_tokens
            context["total_cache_read_tokens"] += cache_read
            current_context = max(current_context, input_tokens + cache_read)
        elif event.get("event_type") == "tool_call":
            context["tool_calls_before"] += 1

    context["current_context_length"] = current_context
    return context


def extract_tool_call_context(events: list[dict[str, Any]], tool_call_index: int) -> dict[str, Any]:
    tool_call = events[tool_call_index]
    associated_llm_id = tool_call.get("associated_llm_call_id")
    associated_llm = None
    for i in range(tool_call_index - 1, -1, -1):
        if (
            events[i].get("event_type") == "llm_call"
            and events[i].get("message_id") == associated_llm_id
        ):
            associated_llm = events[i]
            break

    tool_input = tool_call.get("tool_input", {}) or {}
    command = None
    if tool_call.get("tool_name") in ("Bash", "Shell") and isinstance(tool_input, dict):
        command = tool_input.get("command")

    exec_ms = tool_call.get("execution_time_ms")
    exec_sec = (exec_ms / 1000.0) if exec_ms is not None else None

    result: dict[str, Any] = {
        "tool_name": tool_call.get("tool_name"),
        "tool_input": tool_input,
        "command": command,
        "execution_time_ms": exec_ms,
        "execution_time_seconds": exec_sec,
        "is_error": tool_call.get("is_error"),
        "has_result": tool_call.get("has_result", False),
        "tool_use_id": tool_call.get("tool_use_id"),
        "task_id": tool_call.get("task_id"),
        "row_id": tool_call.get("row_id"),
        "model_name": tool_call.get("model_name"),
        "associated_llm_model": associated_llm.get("model") if associated_llm else None,
        "associated_llm_input_tokens": associated_llm.get("input_tokens") if associated_llm else None,
        "associated_llm_cache_read": (
            associated_llm.get("cache_read_input_tokens") if associated_llm else None
        ),
    }
    result.update(calculate_context_at_point(events, tool_call_index))
    return result


def extract_all_tool_calls_ccbench(events_dir: Path) -> list[dict[str, Any]]:
    all_tool_calls: list[dict[str, Any]] = []
    files = iter_ccbench_events_files(events_dir)

    for path in files:
        events = load_events(path)
        if not events:
            continue
        session_id = events[0].get("session_id") or path.parent.name
        project_id = path.parent.parent.name
        sorted_events = sorted(events, key=lambda e: (e.get("timestamp", ""), 0 if e.get("event_type") == "llm_call" else 1))

        for i, event in enumerate(sorted_events):
            if event.get("event_type") != "tool_call":
                continue
            ctx = extract_tool_call_context(sorted_events, i)
            all_tool_calls.append(
                {
                    "session_id": session_id,
                    "project_id": project_id,
                    "event_index": i,
                    **ctx,
                }
            )
    return all_tool_calls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args()

    tool_calls = extract_all_tool_calls_ccbench(args.input)
    total_calls = len(tool_calls)
    valid_durations = sum(1 for t in tool_calls if t.get("execution_time_ms") is not None)
    unmatched = sum(1 for t in tool_calls if t.get("execution_time_ms") is None)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(tool_calls, f, indent=2, ensure_ascii=False)
        f.write("\n")

    # Also save copy in tool_duration_prediction/datasets/ if needed
    alt_out = ROOT / "tool_duration_prediction/datasets/ccbench_all_tool_calls.json"
    alt_out.parent.mkdir(parents=True, exist_ok=True)
    with alt_out.open("w", encoding="utf-8") as f:
        json.dump(tool_calls, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Wrote {total_calls} tool calls to {args.output}")
    print(f"Valid duration labels: {valid_durations}, Unmatched calls: {unmatched}")


if __name__ == "__main__":
    main()
