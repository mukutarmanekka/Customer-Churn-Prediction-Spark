from __future__ import annotations

from datetime import datetime, timezone
from math import isfinite


def build_candidate_benchmark(model, fit_seconds, validation_scoring_seconds,
                              validation_pr_auc, validation_roc_auc, threshold_selection):
    """Create a consistent, JSON-safe benchmark row for one fitted candidate."""
    values = {
        "fit_seconds": fit_seconds,
        "validation_scoring_seconds": validation_scoring_seconds,
        "validation_pr_auc": validation_pr_auc,
        "validation_roc_auc": validation_roc_auc,
    }
    if not str(model).strip():
        raise ValueError("Model name must be non-empty.")
    if any(not isfinite(float(value)) or float(value) < 0 for value in values.values()):
        raise ValueError("Benchmark timings and metrics must be finite and non-negative.")
    row = {
        "model": str(model),
        **{key: float(value) for key, value in values.items()},
        "threshold_feasible": threshold_selection is not None,
        "validation_threshold": None,
        "validation_precision": None,
        "validation_recall": None,
        "validation_f1": None,
        "validation_expected_cost_per_subscriber": None,
    }
    if threshold_selection is not None:
        if not isinstance(threshold_selection, dict) or not isinstance(threshold_selection.get("metrics"), dict):
            raise ValueError("Threshold selection must contain metrics.")
        selected = threshold_selection["metrics"]
        required = ("precision", "recall", "f1", "expected_cost_per_subscriber")
        if any(key not in selected for key in required) or "threshold" not in threshold_selection:
            raise ValueError("Threshold selection metrics are incomplete.")
        row.update({
            "validation_threshold": float(threshold_selection["threshold"]),
            "validation_precision": float(selected["precision"]),
            "validation_recall": float(selected["recall"]),
            "validation_f1": float(selected["f1"]),
            "validation_expected_cost_per_subscriber": float(selected["expected_cost_per_subscriber"]),
        })
    if any(not isfinite(value) for key, value in row.items()
           if key not in {"model", "threshold_feasible"} and value is not None):
        raise ValueError("Benchmark metrics must be finite.")
    return row


def build_benchmark_report(protocol, split_description, training_rows, validation_rows,
                           feature_count, threshold_strategy, candidates, created_at=None):
    """Build a reproducible report for one evaluation protocol."""
    if protocol not in {"within_cohort", "out_of_time"}:
        raise ValueError("Protocol must be within_cohort or out_of_time.")
    if not split_description or not threshold_strategy:
        raise ValueError("Split description and threshold strategy are required.")
    if training_rows <= 0 or validation_rows <= 0 or feature_count <= 0:
        raise ValueError("Training rows, validation rows and feature count must be positive.")
    candidates = list(candidates)
    if not candidates:
        raise ValueError("At least one candidate benchmark row is required.")
    names = [row.get("model") for row in candidates]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Candidate model names must be present and unique.")
    ordered = sorted(candidates, key=lambda row: (-row["validation_pr_auc"], -row["validation_roc_auc"], row["model"]))
    return {
        "report_version": 1,
        "protocol": protocol,
        "split_description": split_description,
        "training_rows": int(training_rows),
        "validation_rows": int(validation_rows),
        "feature_count": int(feature_count),
        "threshold_strategy": str(threshold_strategy),
        "selection_metric": "validation_pr_auc",
        "selected_model_by_validation_pr_auc": ordered[0]["model"],
        "candidates": ordered,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "interpretation": (
            "Candidate ranking uses validation PR-AUC. Threshold-based precision, recall and F1 "
            "are also computed on validation data only. Timings describe this run's Spark environment "
            "and should not be compared across different hardware or cluster configurations as if controlled."
        ),
    }
