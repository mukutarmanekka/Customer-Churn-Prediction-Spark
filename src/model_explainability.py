"""Lightweight, model-native explanations for Spark MLlib classifiers."""
from __future__ import annotations

import math


def _vector_values(values):
    array = values.toArray() if hasattr(values, "toArray") else values
    return array.tolist() if hasattr(array, "tolist") else list(array)


def extract_feature_importance(pipeline_model, feature_names):
    """Return normalized model-native feature importance in descending order."""
    if not pipeline_model.stages:
        raise ValueError("The fitted pipeline has no estimator stage.")

    estimator = pipeline_model.stages[-1]
    if hasattr(estimator, "featureImportances"):
        raw_values = _vector_values(estimator.featureImportances)
        method = "spark_tree_feature_importances"
    elif hasattr(estimator, "coefficients"):
        raw_values = _vector_values(estimator.coefficients)
        method = "absolute_standardized_logistic_coefficients"
    else:
        raise TypeError(
            f"Unsupported estimator for native feature explanations: {type(estimator).__name__}"
        )

    if len(raw_values) != len(feature_names):
        raise ValueError(
            f"Expected {len(feature_names)} feature scores, received {len(raw_values)}."
        )

    scores = []
    for name, raw_value in zip(feature_names, raw_values):
        value = float(raw_value)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite feature score for {name}: {value}")
        scores.append((name, value, abs(value)))

    total = sum(item[2] for item in scores)
    results = [
        {
            "feature": name,
            "raw_score": raw_value,
            "importance": magnitude / total if total else 0.0,
            "method": method,
        }
        for name, raw_value, magnitude in scores
    ]
    return sorted(results, key=lambda item: item["importance"], reverse=True)
