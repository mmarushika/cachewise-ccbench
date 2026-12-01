from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict


class CCBenchToolCall(BaseModel):
    """Tool invocation event in CC-Bench.

    Note on duration:
    execution_time_ms is the invocation-to-result elapsed time
    ((result_timestamp - invocation_timestamp).total_seconds() * 1000),
    which measures the wall-clock time between the assistant invoking the tool
    and the environment returning the tool result, not necessarily pure
    isolated tool execution time.
    """

    model_config = ConfigDict(extra="ignore")

    event_type: Literal["tool_call"] = "tool_call"
    timestamp: datetime
    session_id: str
    row_id: int
    task_id: int
    model_name: str
    original_session_id: Optional[str] = None
    sessionId: Optional[str] = None
    uuid: Optional[str] = None
    parent_uuid: Optional[str] = None
    parentUuid: Optional[str] = None
    tool_use_id: str
    tool_name: str
    tool_input: dict[str, Any]
    associated_llm_call_id: str
    has_result: bool = False
    is_error: Optional[bool] = None
    execution_time_ms: Optional[float] = None
    result_timestamp: Optional[datetime] = None
    matched_result_metadata: Optional[dict[str, Any]] = None


class CCBenchLLMCall(BaseModel):
    """LLM assistant invocation / turn event in CC-Bench."""

    model_config = ConfigDict(extra="ignore")

    event_type: Literal["llm_call"] = "llm_call"
    timestamp: datetime
    session_id: str
    row_id: int
    task_id: int
    model_name: str
    original_session_id: Optional[str] = None
    sessionId: Optional[str] = None
    uuid: Optional[str] = None
    parent_uuid: Optional[str] = None
    parentUuid: Optional[str] = None
    request_id: Optional[str] = None
    message_id: str
    model: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cache_creation_input_tokens: Optional[int] = None
    cache_read_input_tokens: Optional[int] = None
    stop_reason: Optional[str] = None
    has_tool_use: bool = False
    num_tools_called: int = 0


CCBenchEvent = Union[CCBenchLLMCall, CCBenchToolCall]


def parse_timestamp(timestamp_str: str) -> datetime:
    """Parse ISO timestamp string with optional trailing Z or timezone."""
    if not timestamp_str:
        raise ValueError("Empty timestamp string")
    return datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))


def parse_ccbench_trajectory(
    trajectory: list[dict[str, Any]] | str,
    row_id: int,
    task_id: int,
    model_name: str = "GLM-4.5",
) -> tuple[list[CCBenchEvent], dict[str, Any]]:
    """Parse CC-Bench trajectory JSON into CacheWise-compatible events.

    Extracts:
    1. Tool results (matched by tool_use_id strictly within the same row).
    2. Assistant messages and tool invocations.
    3. Invocation-to-result elapsed time in ms.
    """
    if isinstance(trajectory, str):
        entries: list[dict[str, Any]] = json.loads(trajectory)
    else:
        entries = trajectory

    session_id = f"ccbench_row_{row_id}"

    # First pass: map tool results by tool_use_id within this row
    # Results must not cross rows.
    tool_results: dict[
        str,
        tuple[datetime, Optional[bool], dict[str, Any]],
    ] = {}
    duplicate_result_ids: list[str] = []
    invalid_timestamps: int = 0

    for entry in entries:
        ts_str = entry.get("timestamp")
        if not ts_str:
            continue
        try:
            res_ts = parse_timestamp(ts_str)
        except Exception:
            invalid_timestamps += 1
            continue

        msg = entry.get("message")
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "tool_result":
                        t_id = item.get("tool_use_id")
                        if not t_id:
                            continue
                        if t_id in tool_results:
                            duplicate_result_ids.append(t_id)
                        is_error = item.get("is_error")
                        res_meta = {
                            "result_uuid": entry.get("uuid"),
                            "result_parent_uuid": entry.get("parentUuid"),
                            "result_timestamp": res_ts.isoformat(),
                            "toolUseResult": entry.get("toolUseResult"),
                        }
                        tool_results[t_id] = (res_ts, is_error, res_meta)

    # Second pass: process assistant entries and tool invocations
    events: list[CCBenchEvent] = []
    tool_calls_in_row = 0
    matched_calls_in_row = 0
    unmatched_calls_in_row = 0
    duplicate_invocation_ids: list[str] = []
    negative_durations: int = 0
    row_invocations: set[str] = set()

    for entry in entries:
        if entry.get("type") != "assistant":
            continue

        ts_str = entry.get("timestamp")
        if not ts_str:
            continue
        try:
            inv_ts = parse_timestamp(ts_str)
        except Exception:
            invalid_timestamps += 1
            continue

        msg = entry.get("message", {})
        if not isinstance(msg, dict):
            continue

        msg_id = msg.get("id", f"msg_row{row_id}_{len(events)}")
        entry_model = msg.get("model", model_name)
        orig_session_id = entry.get("sessionId")
        uuid = entry.get("uuid")
        parent_uuid = entry.get("parentUuid")

        tool_calls_for_entry: list[CCBenchToolCall] = []
        content = msg.get("content", [])
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "tool_use":
                    tool_calls_in_row += 1
                    t_id = item.get("id", "")
                    if t_id in row_invocations:
                        duplicate_invocation_ids.append(t_id)
                    row_invocations.add(t_id)

                    tool_name = item.get("name", "Unknown")
                    tool_input = item.get("input", {})
                    if not isinstance(tool_input, dict):
                        tool_input = {"raw_input": tool_input}

                    has_res = False
                    is_err: Optional[bool] = None
                    exec_time_ms: Optional[float] = None
                    res_ts_dt: Optional[datetime] = None
                    res_meta: Optional[dict[str, Any]] = None

                    if t_id in tool_results:
                        res_ts_dt, is_err, res_meta = tool_results[t_id]
                        has_res = True
                        dur = (res_ts_dt - inv_ts).total_seconds() * 1000.0
                        if dur < 0:
                            negative_durations += 1
                        else:
                            matched_calls_in_row += 1
                        exec_time_ms = dur
                    else:
                        unmatched_calls_in_row += 1

                    tool_calls_for_entry.append(
                        CCBenchToolCall(
                            timestamp=inv_ts,
                            session_id=session_id,
                            row_id=row_id,
                            task_id=task_id,
                            model_name=model_name,
                            original_session_id=orig_session_id,
                            sessionId=orig_session_id,
                            uuid=uuid,
                            parent_uuid=parent_uuid,
                            parentUuid=parent_uuid,
                            tool_use_id=t_id,
                            tool_name=tool_name,
                            tool_input=tool_input,
                            associated_llm_call_id=msg_id,
                            has_result=has_res,
                            is_error=is_err,
                            execution_time_ms=exec_time_ms,
                            result_timestamp=res_ts_dt,
                            matched_result_metadata=res_meta,
                        )
                    )

        usage = msg.get("usage", {})
        if not isinstance(usage, dict):
            usage = {}

        llm_call = CCBenchLLMCall(
            timestamp=inv_ts,
            session_id=session_id,
            row_id=row_id,
            task_id=task_id,
            model_name=model_name,
            original_session_id=orig_session_id,
            sessionId=orig_session_id,
            uuid=uuid,
            parent_uuid=parent_uuid,
            parentUuid=parent_uuid,
            request_id=entry.get("requestId"),
            message_id=msg_id,
            model=entry_model,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            cache_creation_input_tokens=usage.get("cache_creation_input_tokens"),
            cache_read_input_tokens=usage.get("cache_read_input_tokens"),
            stop_reason=msg.get("stop_reason"),
            has_tool_use=len(tool_calls_for_entry) > 0,
            num_tools_called=len(tool_calls_for_entry),
        )

        events.append(llm_call)
        events.extend(tool_calls_for_entry)

    # Deterministic sort: timestamp first, LLMCall before ToolCall when equal
    events.sort(key=lambda e: (e.timestamp, 0 if e.event_type == "llm_call" else 1))

    diagnostics = {
        "row_id": row_id,
        "task_id": task_id,
        "session_id": session_id,
        "num_events": len(events),
        "num_llm_calls": sum(1 for e in events if e.event_type == "llm_call"),
        "num_tool_calls": tool_calls_in_row,
        "matched_tool_calls": matched_calls_in_row,
        "unmatched_tool_calls": unmatched_calls_in_row,
        "duplicate_invocation_ids": duplicate_invocation_ids,
        "duplicate_result_ids": duplicate_result_ids,
        "negative_durations": negative_durations,
        "invalid_timestamps": invalid_timestamps,
    }

    return events, diagnostics


def events_to_dict(events: list[CCBenchEvent]) -> list[dict[str, Any]]:
    """Convert CC-Bench events to serializable dicts."""
    out: list[dict[str, Any]] = []
    for event in events:
        d = event.model_dump()
        if d.get("timestamp"):
            d["timestamp"] = d["timestamp"].isoformat()
        if d.get("result_timestamp"):
            d["result_timestamp"] = d["result_timestamp"].isoformat()
        # Ensure redundant alias keys are populated for compatibility
        if "original_session_id" in d and "sessionId" not in d:
            d["sessionId"] = d["original_session_id"]
        if "parent_uuid" in d and "parentUuid" not in d:
            d["parentUuid"] = d["parent_uuid"]
        out.append(d)
    return out
