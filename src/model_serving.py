"""Spark MLlib-backed inference for the saved, calibrated churn model."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from src.feature_contract import FEATURES
from src.probability_calibration import apply_calibrator


def validate_feature_payload(payload: dict[str, Any]) -> dict[str, float]:
    if not isinstance(payload, dict):
        raise ValueError("features must be a JSON object.")
    missing = sorted(set(FEATURES) - set(payload))
    extra = sorted(set(payload) - set(FEATURES))
    if missing or extra:
        details = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if extra:
            details.append("unexpected: " + ", ".join(extra))
        raise ValueError("Feature contract mismatch (" + "; ".join(details) + ").")
    validated = {}
    for name in FEATURES:
        value = payload[name]
        if isinstance(value, bool):
            raise ValueError(f"Feature '{name}' must be a finite number, not a boolean.")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{name}' must be numeric.") from exc
        if not math.isfinite(number):
            raise ValueError(f"Feature '{name}' must be finite.")
        validated[name] = number
    return validated


def build_prediction(raw_probability: float, calibrator: dict[str, Any], threshold: float) -> dict[str, Any]:
    raw_probability = float(raw_probability)
    threshold = float(threshold)
    if not math.isfinite(raw_probability) or not 0 <= raw_probability <= 1:
        raise ValueError("Raw model probability must be between 0 and 1.")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be between 0 and 1.")
    calibrated = float(apply_calibrator(calibrator, raw_probability))
    return {
        "raw_churn_probability": raw_probability,
        "churn_probability": calibrated,
        "predicted_churn": int(calibrated >= threshold),
        "churn_risk": "High" if calibrated >= 0.70 else "Medium" if calibrated >= 0.35 else "Low",
        "decision_threshold": threshold,
    }


class ChurnModelService:
    """Load one successful model snapshot and serve calibrated predictions."""

    def __init__(self, artifact_dir: str | Path | None = None):
        self.artifact_dir = Path(
            artifact_dir or os.getenv(
                "MODEL_ARTIFACT_DIR",
                Path(__file__).resolve().parents[1] / "artifacts" / "last_successful",
            )
        )
        self.spark = None
        self.model = None
        self.calibrator = None
        self.threshold = None
        self.metadata = None

    def load(self) -> dict[str, Any]:
        if self.model is not None:
            return self.metadata
        model_path = self.artifact_dir / "model"
        metrics_path = self.artifact_dir / "metrics.json"
        calibration_path = self.artifact_dir / "calibration_standard.json"
        missing = [str(path) for path in (model_path, metrics_path, calibration_path) if not path.exists()]
        if missing:
            raise FileNotFoundError("A complete successful model snapshot is required. Missing: " + ", ".join(missing))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        method = calibration.get("selected_method")
        if method not in {"identity", "platt", "isotonic"}:
            raise ValueError("Calibration report has an unsupported selected_method.")
        self.calibrator = {"method": method, **(calibration.get("calibrator_parameters") or {})}
        self.threshold = float(metrics["validation_threshold"])
        if not 0 <= self.threshold <= 1:
            raise ValueError("Saved validation threshold must be between 0 and 1.")
        from pyspark.ml import PipelineModel
        from pyspark.sql import SparkSession
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        self.spark = (SparkSession.builder
                      .appName("KKBoxChurnModelServing")
                      .master(os.getenv("SERVING_SPARK_MASTER", "local[2]"))
                      .config("spark.ui.enabled", "false")
                      .config("spark.driver.memory", os.getenv("SERVING_SPARK_DRIVER_MEMORY", "1g"))
                      .getOrCreate())
        self.model = PipelineModel.load(str(model_path))
        self.metadata = {
            "model": metrics.get("selected_model"),
            "dataset": metrics.get("dataset"),
            "feature_cutoff": metrics.get("feature_cutoff"),
            "model_created_at": metrics.get("created_at"),
            "calibration_method": method,
            "decision_threshold": self.threshold,
            "feature_count": len(FEATURES),
            "feature_names": FEATURES,
        }
        return self.metadata

    def predict(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            raise ValueError("At least one prediction row is required.")
        if len(rows) > 1000:
            raise ValueError("A prediction batch cannot exceed 1000 rows.")
        validated_rows = [validate_feature_payload(row.get("features")) for row in rows]
        self.load()
        from pyspark.ml.functions import vector_to_array
        from pyspark.sql.types import DoubleType, StructField, StructType
        schema = StructType([StructField(name, DoubleType(), False) for name in FEATURES])
        frame = self.spark.createDataFrame(
            [tuple(features[name] for name in FEATURES) for features in validated_rows],
            schema=schema,
        )
        scored = self.model.transform(frame).withColumn(
            "raw_churn_probability", vector_to_array("probability")[1]
        )
        raw_probabilities = [float(row.raw_churn_probability) for row in scored.select("raw_churn_probability").collect()]
        if len(raw_probabilities) != len(rows):
            raise RuntimeError("Spark inference returned an unexpected number of predictions.")
        output = []
        for row, raw_probability in zip(rows, raw_probabilities):
            result = build_prediction(raw_probability, self.calibrator, self.threshold)
            result["subscriber_id"] = row.get("subscriber_id")
            output.append(result)
        return output

    def close(self) -> None:
        if self.spark is not None:
            self.spark.stop()
            self.spark = None
            self.model = None
