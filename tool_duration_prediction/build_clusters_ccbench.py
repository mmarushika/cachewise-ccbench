#!/usr/bin/env python3
"""Build per-tool TF-IDF duration clusters and prob-still-running models for CC-Bench."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent
sys.path.insert(0, str(PACKAGE_DIR))

DEFAULT_DATASET = ROOT / "workload_analysis/cc-bench/all_tool_calls.json"
DEFAULT_OUTPUT_DIR = ROOT / "workload_analysis/cc-bench"
DEFAULT_SPLIT_FILE = ROOT / "parsed_traces/cc-bench/train_test_split.json"

MIN_CLUSTER_SIZE = 30
MAX_CLUSTERS = 1000
DURATION_THRESHOLD_60 = 60_000
DURATION_THRESHOLD_100 = 100_000
OUTLIER_THRESHOLDS = {"Edit": 60_000, "Read": 60_000}


def normalize_command(command: str | None) -> str:
    """Normalize whitespace and lowercase command string."""
    if not command:
        return ""
    return " ".join(command.strip().lower().split())


def flatten_tool_input(tool_input: Any) -> list[str]:
    """Recursively extract keys and values from nested dicts and lists."""
    tokens: list[str] = []

    def _rec(value: Any) -> None:
        if isinstance(value, dict):
            for key, val in value.items():
                tokens.append(str(key))
                _rec(val)
        elif isinstance(value, list):
            for item in value:
                _rec(item)
        elif value is not None:
            tokens.append(str(value))

    _rec(tool_input)
    return tokens


def build_text_representation(entry: dict[str, Any]) -> str:
    """Build input-only textual representation for TF-IDF.

    Includes: tool name, command (where applicable), and recursively
    flattened tool-input keys and values.
    Excludes: duration, error status, result content, task ID, row ID,
    model name (to prevent any target or identity leakage).
    """
    tool_name = entry.get("tool_name") or ""
    command_text = normalize_command(entry.get("command"))
    tool_input_tokens = flatten_tool_input(entry.get("tool_input"))
    parts = [tool_name]
    if command_text:
        parts.append(command_text)
    parts.extend(tool_input_tokens)
    combined = " ".join(parts)
    return combined.strip() or "(empty)"


def compute_duration_stats(durations_ms: np.ndarray) -> dict[str, float]:
    """Compute duration summary statistics."""
    if durations_ms.size == 0:
        return {
            "count": 0,
            "mean_s": 0.0,
            "median_s": 0.0,
            "p90_s": 0.0,
            "pct_ge_60s": 0.0,
            "pct_ge_100s": 0.0,
        }
    durations_s = durations_ms / 1000.0
    return {
        "count": int(durations_ms.size),
        "mean_s": float(durations_s.mean()),
        "median_s": float(np.median(durations_s)),
        "p90_s": float(np.percentile(durations_s, 90)),
        "pct_ge_60s": float((durations_ms >= DURATION_THRESHOLD_60).mean() * 100),
        "pct_ge_100s": float((durations_ms >= DURATION_THRESHOLD_100).mean() * 100),
    }


def compute_prob_still_running_curve(
    durations_ms: np.ndarray, max_points: int = 200
) -> list[dict[str, float]]:
    """Compute empirical survival curve P(T > t | C)."""
    if durations_ms.size == 0:
        return []
    sorted_ms = np.sort(durations_ms)
    n = sorted_ms.size
    unique_times, first_idx = np.unique(sorted_ms, return_index=True)
    prob_still_running = 1.0 - first_idx / n
    points = list(zip(unique_times, prob_still_running))
    if len(points) > max_points:
        idx = np.linspace(0, len(points) - 1, max_points, dtype=int)
        points = [points[i] for i in idx]
    return [{"t_ms": float(t), "prob_still_running": float(p)} for t, p in points]


def extract_top_terms(
    vectorizer: TfidfVectorizer, centroid: Any, top_k: int = 10
) -> list[str]:
    """Extract top TF-IDF terms for a cluster centroid."""
    c_arr = np.asarray(centroid).ravel()
    feature_names = np.array(vectorizer.get_feature_names_out())
    if c_arr.size != feature_names.size:
        return []
    top_indices = c_arr.argsort()[::-1][:top_k]
    return [str(feature_names[idx]) for idx in top_indices if c_arr[idx] > 0]


def build_clusters_ccbench(
    dataset_path: Path,
    split_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    with dataset_path.open("r", encoding="utf-8") as f:
        dataset: list[dict[str, Any]] = json.load(f)

    with split_path.open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    train_sessions = set(split_data["train_sessions"])
    test_sessions = set(split_data["test_sessions"])

    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    stats_path = output_dir / "cluster_stats.json"

    # Separate train and test calls
    train_data_by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    test_data_by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)

    train_total_calls = 0
    test_total_calls = 0
    missing_duration_train = 0
    missing_duration_test = 0
    negative_duration_train = 0
    negative_duration_test = 0
    filtered_outliers_train = 0
    filtered_outliers_test = 0

    for idx, entry in enumerate(dataset):
        sess = entry.get("session_id")
        tool_name = entry.get("tool_name", "Unknown")
        dur_ms = entry.get("execution_time_ms")

        is_train = sess in train_sessions
        is_test = sess in test_sessions

        if not (is_train or is_test):
            continue

        if is_train:
            train_total_calls += 1
            if dur_ms is None:
                missing_duration_train += 1
                continue
            if dur_ms < 0:
                negative_duration_train += 1
                continue
            if tool_name in OUTLIER_THRESHOLDS and dur_ms > OUTLIER_THRESHOLDS[tool_name]:
                filtered_outliers_train += 1
                continue
            train_data_by_tool[tool_name].append(
                {
                    "dataset_index": idx,
                    "session_id": sess,
                    "text": build_text_representation(entry),
                    "duration_ms": float(dur_ms),
                    "tool_input": entry.get("tool_input"),
                    "command": entry.get("command"),
                }
            )
        else:
            test_total_calls += 1
            if dur_ms is None:
                missing_duration_test += 1
                continue
            if dur_ms < 0:
                negative_duration_test += 1
                continue
            test_data_by_tool[tool_name].append(
                {
                    "dataset_index": idx,
                    "session_id": sess,
                    "text": build_text_representation(entry),
                    "duration_ms": float(dur_ms),
                    "tool_input": entry.get("tool_input"),
                    "command": entry.get("command"),
                }
            )

    cluster_summary: dict[str, Any] = {}
    all_models: dict[str, Any] = {}
    fallback_tools: list[str] = []
    clustered_tools: list[str] = []

    print(f"\nFitting models on {len(train_sessions)} training sessions...")
    for tool_name, info in sorted(train_data_by_tool.items(), key=lambda kv: kv[0]):
        texts = [rec["text"] for rec in info]
        durations = np.array([rec["duration_ms"] for rec in info], dtype=float)
        n_samples = len(texts)

        overall_stats = compute_duration_stats(durations)
        overall_prob_still_running = compute_prob_still_running_curve(durations)

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=1)
        tfidf_matrix = vectorizer.fit_transform(texts)

        # Fallback to single cluster if insufficient samples
        if n_samples < MIN_CLUSTER_SIZE * 2:
            labels = np.zeros(n_samples, dtype=int)
            cluster_model = None
            fallback_tools.append(tool_name)
            centroids = np.asarray(tfidf_matrix.mean(axis=0))
            print(f"  {tool_name:12s}: {n_samples:4d} samples -> single cluster fallback (n < 60)")
        else:
            n_clusters = min(MAX_CLUSTERS, max(2, n_samples // MIN_CLUSTER_SIZE))
            batch_size = min(512, max(32, n_clusters * 10))
            cluster_model = MiniBatchKMeans(
                n_clusters=n_clusters,
                random_state=42,
                batch_size=batch_size,
                n_init="auto",
            )
            labels = cluster_model.fit_predict(tfidf_matrix)
            centroids = cluster_model.cluster_centers_
            clustered_tools.append(tool_name)
            print(f"  {tool_name:12s}: {n_samples:4d} samples -> {n_clusters} clusters")

        clusters_info: list[dict[str, Any]] = []
        for label in np.unique(labels):
            idxs = np.where(labels == label)[0]
            cluster_durations = durations[idxs]
            stats = compute_duration_stats(cluster_durations)
            prob_still_running = compute_prob_still_running_curve(cluster_durations)
            centroid = np.asarray(tfidf_matrix[idxs].mean(axis=0))
            top_terms = extract_top_terms(vectorizer, centroid)
            clusters_info.append(
                {
                    "cluster_id": int(label),
                    "count": stats["count"],
                    "mean_s": stats["mean_s"],
                    "median_s": stats["median_s"],
                    "p90_s": stats["p90_s"],
                    "pct_ge_60s": stats["pct_ge_60s"],
                    "pct_ge_100s": stats["pct_ge_100s"],
                    "top_terms": top_terms,
                    "prob_still_running_curve": prob_still_running,
                }
            )

        model_blob = {
            "tool_name": tool_name,
            "vectorizer": vectorizer,
            "cluster_model": cluster_model,
            "centroids": centroids,
            "overall_stats": overall_stats,
            "overall_prob_still_running": overall_prob_still_running,
            "cluster_stats": clusters_info,
            "labels": labels,
            "dataset_indices": [rec["dataset_index"] for rec in info],
        }

        safe_tool_name = tool_name.replace("/", "_")
        model_path = models_dir / f"{safe_tool_name}.pkl"
        with model_path.open("wb") as f:
            pickle.dump(model_blob, f)

        all_models[tool_name] = model_blob
        cluster_summary[tool_name] = {
            "sample_count": n_samples,
            "cluster_count": len(clusters_info),
            "is_single_cluster_fallback": cluster_model is None,
            "overall_stats": overall_stats,
            "overall_prob_still_running": overall_prob_still_running,
            "clusters": clusters_info,
            "model_path": str(model_path.relative_to(output_dir)),
        }

    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(cluster_summary, f, indent=2)
        f.write("\n")

    bundle_path = output_dir / "all_models.pkl"
    with bundle_path.open("wb") as f:
        pickle.dump(all_models, f)

    # Evaluate test set assignment against fitted training clusters
    print(f"\nEvaluating test set ({len(test_sessions)} sessions) against fitted models...")
    test_eval_by_tool: dict[str, Any] = {}
    total_test_evaluated = 0
    total_test_assigned = 0
    total_test_unassigned_no_model = 0

    for tool_name, test_info in sorted(test_data_by_tool.items(), key=lambda kv: kv[0]):
        n_test = len(test_info)
        total_test_evaluated += n_test

        if tool_name not in all_models:
            print(f"  {tool_name:12s}: {n_test:4d} test calls -> NO FITTED MODEL in training set")
            total_test_unassigned_no_model += n_test
            test_eval_by_tool[tool_name] = {
                "test_count": n_test,
                "has_fitted_model": False,
                "assigned_count": 0,
                "unassigned_count": n_test,
                "reason": "Tool was not present in training tasks",
            }
            continue

        model = all_models[tool_name]
        vectorizer = model["vectorizer"]
        cluster_model = model["cluster_model"]
        centroids = model["centroids"]

        test_texts = [rec["text"] for rec in test_info]
        test_tfidf = vectorizer.transform(test_texts)

        if cluster_model is None or centroids is None:
            # Single cluster fallback
            assigned_labels = [0] * n_test
            similarities = [1.0] * n_test
        else:
            sims = cosine_similarity(test_tfidf, centroids)
            assigned_labels = sims.argmax(axis=1).tolist()
            similarities = sims.max(axis=1).tolist()

        total_test_assigned += n_test
        label_counts = defaultdict(int)
        for lbl in assigned_labels:
            label_counts[int(lbl)] += 1

        print(
            f"  {tool_name:12s}: {n_test:4d} test calls -> assigned to {len(label_counts)} clusters "
            f"(mean cosine sim: {np.mean(similarities):.3f})"
        )
        test_eval_by_tool[tool_name] = {
            "test_count": n_test,
            "has_fitted_model": True,
            "assigned_count": n_test,
            "unassigned_count": 0,
            "assigned_cluster_distribution": dict(sorted(label_counts.items())),
            "mean_similarity": float(np.mean(similarities)),
            "median_similarity": float(np.median(similarities)),
        }

    test_evaluation = {
        "num_test_sessions": len(test_sessions),
        "total_test_calls": test_total_calls,
        "valid_test_calls": total_test_evaluated,
        "missing_duration_test": missing_duration_test,
        "test_calls_assigned": total_test_assigned,
        "test_calls_unassigned_no_model": total_test_unassigned_no_model,
        "tools_evaluated": test_eval_by_tool,
    }

    test_eval_path = output_dir / "test_evaluation.json"
    with test_eval_path.open("w", encoding="utf-8") as f:
        json.dump(test_evaluation, f, indent=2)
        f.write("\n")

    summary = {
        "tools_fitted": len(all_models),
        "clustered_tools": clustered_tools,
        "fallback_tools": fallback_tools,
        "filtered_outliers_train": filtered_outliers_train,
        "missing_duration_train": missing_duration_train,
        "stats_path": str(stats_path),
        "bundle_path": str(bundle_path),
        "test_eval_path": str(test_eval_path),
    }
    print(f"\nBuilt models for {len(all_models)} tools")
    print(f"Stats saved: {stats_path}")
    print(f"Bundle saved: {bundle_path}")
    print(f"Test evaluation saved: {test_eval_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    build_clusters_ccbench(
        dataset_path=args.dataset,
        split_path=args.splits,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
