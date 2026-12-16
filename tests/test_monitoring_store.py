import json

import pytest

from src.monitoring_store import (
    initialize_store,
    latest_model_run_id,
    list_drift_features,
    list_drift_reports,
    list_model_runs,
    record_drift_report,
    record_model_run,
)


def sample_metrics():
    return {
        "created_at": "2026-12-17T01:00:00+00:00",
        "dataset": "KKBox test fixture",
        "selected_model": "GBT",
        "test_pr_auc": 0.81,
        "test_roc_auc": 0.88,
        "test_precision": 0.7,
        "test_recall": 0.9,
        "test_f1": 0.7875,
        "test_accuracy": 0.82,
        "validation_threshold": 0.4,
        "training_rows": 100,
        "validation_rows": 20,
        "test_rows": 20,
        "probability_calibration": {
            "test_calibrated": {
                "brier_score": 0.12,
                "expected_calibration_error": 0.04,
            }
        },
    }


def sample_drift():
    return {
        "generated_at": "2026-12-17T01:10:00+00:00",
        "reference_rows": 100,
        "current_rows": 25,
        "features": {
            "amount": {
                "psi": 0.31,
                "reference_missing_rate": 0.0,
                "current_missing_rate": 0.08,
                "distribution": {"mean_shift": 1.5},
            },
            "activity": {
                "psi": 0.05,
                "reference_missing_rate": 0.01,
                "current_missing_rate": 0.01,
                "distribution": {"mean_shift": -0.2},
            },
        },
        "prediction_distribution": {
            "predicted_churn_rate": {"current": 0.3},
        },
    }


def test_model_run_is_persisted_and_queryable(tmp_path):
    db_path = tmp_path / "monitoring.sqlite3"
    run_id = record_model_run(
        sample_metrics(), {"completed_at": "2026-12-17T01:01:00+00:00"},
        db_path=db_path,
    )
    rows = list_model_runs(db_path=db_path)
    assert len(rows) == 1
    assert rows[0]["id"] == run_id
    assert rows[0]["selected_model"] == "GBT"
    assert rows[0]["test_pr_auc"] == pytest.approx(0.81)
    assert rows[0]["test_brier_score"] == pytest.approx(0.12)
    assert json.loads(rows[0]["metrics_json"])["test_recall"] == pytest.approx(0.9)
    assert latest_model_run_id(db_path) == run_id


def test_drift_report_and_feature_metrics_are_persisted(tmp_path):
    db_path = tmp_path / "monitoring.sqlite3"
    run_id = record_model_run(
        sample_metrics(), {"completed_at": "2026-12-17T01:01:00+00:00"},
        db_path=db_path,
    )
    report_id = record_drift_report(
        sample_drift(), model_run_id=run_id, batch_label="weekly-upload",
        db_path=db_path,
    )
    reports = list_drift_reports(db_path=db_path)
    assert len(reports) == 1
    assert reports[0]["id"] == report_id
    assert reports[0]["model_run_id"] == run_id
    assert reports[0]["max_psi"] == pytest.approx(0.31)
    assert reports[0]["mean_psi"] == pytest.approx(0.18)
    features = list_drift_features(report_id, db_path)
    assert [row["feature_name"] for row in features] == ["amount", "activity"]
    assert features[0]["current_missing_rate"] == pytest.approx(0.08)


def test_drift_report_rejects_unknown_model_run(tmp_path):
    with pytest.raises(ValueError, match="Unknown model_run_id"):
        record_drift_report(sample_drift(), model_run_id="missing", db_path=tmp_path / "x.db")


def test_limits_are_validated(tmp_path):
    with pytest.raises(ValueError, match="limit"):
        list_model_runs(0, tmp_path / "x.db")
    with pytest.raises(ValueError, match="at least one feature"):
        record_drift_report(
            {"generated_at": "2026-12-17T01:00:00Z", "features": {}},
            db_path=tmp_path / "x.db",
        )


def test_database_initialization_is_idempotent(tmp_path):
    db_path = tmp_path / "monitoring.sqlite3"
    initialize_store(db_path)
    initialize_store(db_path)
    assert list_model_runs(db_path=db_path) == []
