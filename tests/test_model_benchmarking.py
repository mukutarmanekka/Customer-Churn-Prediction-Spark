import pytest

from src.model_benchmarking import build_candidate_benchmark, build_benchmark_report


def selection(threshold=0.4):
    return {
        "threshold": threshold,
        "metrics": {
            "threshold": threshold,
            "precision": 0.8,
            "recall": 0.75,
            "f1": 0.774,
            "expected_cost_per_subscriber": 0.2,
        },
    }


def candidate(name, pr_auc, fit_seconds=10):
    return build_candidate_benchmark(
        name, fit_seconds, 2.5, pr_auc, 0.91, selection()
    )


def test_candidate_benchmark_has_consistent_metrics_and_timings():
    row = candidate("LogisticRegression", 0.82)
    assert row["model"] == "LogisticRegression"
    assert row["fit_seconds"] == 10.0
    assert row["validation_scoring_seconds"] == 2.5
    assert row["validation_precision"] == 0.8
    assert row["validation_recall"] == 0.75


def test_candidate_can_record_an_unmet_threshold_constraint():
    row = build_candidate_benchmark("LogisticRegression", 4, 1, 0.8, 0.9, None)
    assert row["threshold_feasible"] is False
    assert row["validation_f1"] is None


def test_report_sorts_by_validation_pr_auc_and_selects_top_candidate():
    report = build_benchmark_report(
        "within_cohort", "70/15/15 subscriber hash split",
        700, 150, 20, "f1",
        [candidate("RandomForest", 0.81), candidate("GBT", 0.84)],
        created_at="2026-12-17T00:00:00+00:00",
    )
    assert report["selected_model_by_validation_pr_auc"] == "GBT"
    assert [row["model"] for row in report["candidates"]] == ["GBT", "RandomForest"]
    assert report["protocol"] == "within_cohort"


def test_report_rejects_duplicate_candidate_names():
    with pytest.raises(ValueError, match="unique"):
        build_benchmark_report(
            "out_of_time", "February to March", 100, 50, 20, "f1",
            [candidate("GBT", 0.8), candidate("GBT", 0.81)],
        )


def test_candidate_rejects_invalid_timing():
    with pytest.raises(ValueError, match="finite and non-negative"):
        build_candidate_benchmark("GBT", -1, 2, 0.8, 0.9, selection())


def test_report_rejects_invalid_protocol():
    with pytest.raises(ValueError, match="Protocol"):
        build_benchmark_report("random", "split", 100, 50, 20, "f1", [candidate("GBT", 0.8)])
