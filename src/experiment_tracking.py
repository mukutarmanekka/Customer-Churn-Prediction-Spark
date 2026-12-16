"""Small MLflow adapter for reproducible Spark model experiments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def normalize_param(value: Any) -> str:
    """Convert Spark parameter values into MLflow-compatible strings."""
    if value is None:
        return "null"
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return json.dumps(value, sort_keys=True, default=str)


def log_run(
    mlflow: Any,
    *,
    run_name: str,
    params: dict,
    metrics: dict,
    tags: dict,
    artifacts: list[Path] | None = None,
) -> str:
    """Log one completed experiment run and return its MLflow run ID."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({key: normalize_param(value) for key, value in params.items()})
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
        mlflow.set_tags({key: str(value) for key, value in tags.items()})
        for artifact in artifacts or []:
            if artifact.is_file():
                mlflow.log_artifact(str(artifact))
        return run.info.run_id
