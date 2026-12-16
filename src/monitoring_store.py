"""Durable, local history for model evaluations and data-drift reports.

SQLite is used deliberately: it ships with Python, requires no service, and stores
monitoring history across Streamlit reruns and application restarts.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "monitoring_history.sqlite3"


def _database_path(db_path: str | Path | None = None) -> Path:
    configured = db_path or os.getenv("MONITORING_DB_PATH") or DEFAULT_DB_PATH
    path = Path(configured).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _connect(db_path: str | Path | None = None):
    connection = sqlite3.connect(_database_path(db_path), timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_store(db_path: str | Path | None = None) -> None:
    """Create the append-only monitoring tables when they do not exist."""
    with _connect(db_path) as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS model_runs (
                id TEXT PRIMARY KEY,
                recorded_at TEXT NOT NULL,
                protocol TEXT NOT NULL,
                dataset TEXT,
                selected_model TEXT,
                test_pr_auc REAL,
                test_roc_auc REAL,
                test_precision REAL,
                test_recall REAL,
                test_f1 REAL,
                test_accuracy REAL,
                test_brier_score REAL,
                test_expected_calibration_error REAL,
                selected_threshold REAL,
                training_rows INTEGER,
                validation_rows INTEGER,
                test_rows INTEGER,
                source_run_id TEXT,
                metrics_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_model_runs_recorded_at
                ON model_runs(recorded_at DESC);
            CREATE TABLE IF NOT EXISTS drift_reports (
                id TEXT PRIMARY KEY,
                recorded_at TEXT NOT NULL,
                model_run_id TEXT REFERENCES model_runs(id),
                batch_label TEXT,
                reference_rows INTEGER NOT NULL,
                current_rows INTEGER NOT NULL,
                feature_count INTEGER NOT NULL,
                max_psi REAL,
                mean_psi REAL,
                predicted_churn_rate REAL,
                report_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_drift_reports_recorded_at
                ON drift_reports(recorded_at DESC);
            CREATE TABLE IF NOT EXISTS drift_features (
                report_id TEXT NOT NULL REFERENCES drift_reports(id) ON DELETE CASCADE,
                feature_name TEXT NOT NULL,
                psi REAL,
                reference_missing_rate REAL,
                current_missing_rate REAL,
                mean_shift REAL,
                PRIMARY KEY (report_id, feature_name)
            );
            CREATE INDEX IF NOT EXISTS idx_drift_features_name
                ON drift_features(feature_name);
        """)


def record_model_run(
    metrics: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    *,
    protocol: str = "within_cohort",
    db_path: str | Path | None = None,
) -> str:
    """Append one successfully completed model evaluation and its source JSON."""
    initialize_store(db_path)
    metadata = metadata or {}
    recorded_at = str(metadata.get("completed_at") or metrics.get("created_at") or "")
    if not recorded_at:
        raise ValueError("Model run must include completed_at or metrics.created_at")
    run_id = str(uuid.uuid4())
    tracking = metrics.get("experiment_tracking") or {}
    values = (
        run_id, recorded_at, protocol, metrics.get("dataset"), metrics.get("selected_model"),
        metrics.get("test_pr_auc"), metrics.get("test_roc_auc"), metrics.get("test_precision"),
        metrics.get("test_recall"), metrics.get("test_f1"), metrics.get("test_accuracy"),
        (metrics.get("probability_calibration") or {}).get("test_calibrated", {}).get("brier_score",
            metrics.get("test_brier_score")),
        (metrics.get("probability_calibration") or {}).get("test_calibrated", {}).get(
            "expected_calibration_error", metrics.get("test_expected_calibration_error")),
        metrics.get("validation_threshold"), metrics.get("training_rows"),
        metrics.get("validation_rows"), metrics.get("test_rows"),
        tracking.get("selected_run_id"),
        json.dumps(metrics, sort_keys=True, allow_nan=False),
        json.dumps(metadata, sort_keys=True, allow_nan=False),
    )
    with _connect(db_path) as connection:
        connection.execute("""
            INSERT INTO model_runs (
                id, recorded_at, protocol, dataset, selected_model, test_pr_auc, test_roc_auc,
                test_precision, test_recall, test_f1, test_accuracy, test_brier_score,
                test_expected_calibration_error, selected_threshold, training_rows,
                validation_rows, test_rows, source_run_id, metrics_json, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, values)
    return run_id


def latest_model_run_id(db_path: str | Path | None = None) -> str | None:
    initialize_store(db_path)
    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT id FROM model_runs ORDER BY recorded_at DESC, rowid DESC LIMIT 1"
        ).fetchone()
    return str(row["id"]) if row else None


def record_drift_report(
    report: dict[str, Any],
    *,
    model_run_id: str | None = None,
    batch_label: str | None = None,
    db_path: str | Path | None = None,
) -> str:
    """Append a drift report and queryable per-feature PSI/missingness rows."""
    initialize_store(db_path)
    features = report.get("features")
    if not isinstance(features, dict) or not features:
        raise ValueError("Drift report must contain at least one feature")
    prediction = report.get("prediction_distribution") or {}
    churn_rate = prediction.get("predicted_churn_rate") or {}
    psi_values = [float(item["psi"]) for item in features.values() if item.get("psi") is not None]
    report_id = str(uuid.uuid4())
    recorded_at = str(report.get("generated_at") or "")
    if not recorded_at:
        raise ValueError("Drift report must include generated_at")
    with _connect(db_path) as connection:
        if model_run_id is not None:
            exists = connection.execute("SELECT 1 FROM model_runs WHERE id = ?", (model_run_id,)).fetchone()
            if not exists:
                raise ValueError(f"Unknown model_run_id: {model_run_id}")
        connection.execute("""
            INSERT INTO drift_reports (
                id, recorded_at, model_run_id, batch_label, reference_rows, current_rows,
                feature_count, max_psi, mean_psi, predicted_churn_rate, report_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            report_id, recorded_at, model_run_id, batch_label,
            int(report.get("reference_rows", 0)), int(report.get("current_rows", 0)),
            len(features), max(psi_values) if psi_values else None,
            sum(psi_values) / len(psi_values) if psi_values else None,
            churn_rate.get("current"),
            json.dumps(report, sort_keys=True, allow_nan=False),
        ))
        connection.executemany("""
            INSERT INTO drift_features (
                report_id, feature_name, psi, reference_missing_rate,
                current_missing_rate, mean_shift
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, [(
            report_id, name, item.get("psi"), item.get("reference_missing_rate"),
            item.get("current_missing_rate"),
            (item.get("distribution") or {}).get("mean_shift"),
        ) for name, item in features.items()])
    return report_id


def list_model_runs(limit: int = 50, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500")
    initialize_store(db_path)
    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM model_runs ORDER BY recorded_at DESC, rowid DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def list_drift_reports(limit: int = 50, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500")
    initialize_store(db_path)
    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM drift_reports ORDER BY recorded_at DESC, rowid DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


def list_drift_features(report_id: str, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    initialize_store(db_path)
    with _connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM drift_features WHERE report_id = ? ORDER BY psi DESC", (report_id,)
        ).fetchall()
    return [dict(row) for row in rows]
