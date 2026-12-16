import pytest

from src.threshold_optimization import evaluate_thresholds, select_threshold


LABELS = [1, 1, 0, 0, 1, 0]
PROBABILITIES = [0.9, 0.7, 0.8, 0.2, 0.4, 0.1]


def test_f1_strategy_selects_best_validation_f1():
    result = select_threshold(LABELS, PROBABILITIES, thresholds=[0.3, 0.5, 0.75])
    assert result["strategy"] == "f1"
    assert result["threshold"] == result["metrics"]["threshold"]
    assert result["metrics"]["f1"] == max(row["f1"] for row in result["threshold_curve"])


def test_min_precision_strategy_enforces_constraint_and_maximizes_recall():
    result = select_threshold(
        LABELS, PROBABILITIES, strategy="min_precision",
        min_precision=0.75, thresholds=[0.3, 0.5, 0.75, 0.85],
    )
    assert result["metrics"]["precision"] >= 0.75
    eligible = [row for row in result["threshold_curve"] if row["precision"] >= 0.75]
    assert result["metrics"]["recall"] == max(row["recall"] for row in eligible)


def test_min_recall_strategy_enforces_constraint_and_maximizes_precision():
    result = select_threshold(
        LABELS, PROBABILITIES, strategy="min_recall",
        min_recall=2 / 3, thresholds=[0.3, 0.5, 0.75, 0.85],
    )
    assert result["metrics"]["recall"] >= 2 / 3
    eligible = [row for row in result["threshold_curve"] if row["recall"] >= 2 / 3]
    assert result["metrics"]["precision"] == max(row["precision"] for row in eligible)


def test_min_cost_uses_configured_false_positive_and_negative_costs():
    result = select_threshold(
        LABELS, PROBABILITIES, strategy="min_cost",
        false_positive_cost=5, false_negative_cost=1,
        thresholds=[0.3, 0.5, 0.75, 0.85],
    )
    expected = min(row["expected_cost_per_subscriber"] for row in result["threshold_curve"])
    assert result["metrics"]["expected_cost_per_subscriber"] == expected


def test_cost_defaults_are_neutral_equal_weights():
    row = evaluate_thresholds([1, 0], [0.2, 0.8], thresholds=[0.5])[0]
    assert row["fp"] == 1
    assert row["fn"] == 1
    assert row["expected_cost_per_subscriber"] == 1.0


def test_higher_false_positive_cost_prefers_a_more_conservative_threshold():
    result = select_threshold(
        LABELS, PROBABILITIES, strategy="min_cost",
        false_positive_cost=5, false_negative_cost=1,
        thresholds=[0.3, 0.5, 0.75, 0.85],
    )
    assert result["threshold"] == 0.85


def test_higher_false_negative_cost_prefers_a_more_sensitive_threshold():
    result = select_threshold(
        LABELS, PROBABILITIES, strategy="min_cost",
        false_positive_cost=1, false_negative_cost=5,
        thresholds=[0.3, 0.5, 0.75, 0.85],
    )
    assert result["threshold"] == 0.3


@pytest.mark.parametrize("kwargs", [
    {"strategy": "min_precision"},
    {"strategy": "min_recall"},
    {"strategy": "unknown"},
])
def test_invalid_strategy_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        select_threshold(LABELS, PROBABILITIES, **kwargs)


def test_unattainable_precision_constraint_is_rejected():
    with pytest.raises(ValueError, match="No candidate threshold"):
        select_threshold(
            [1, 0], [0.1, 0.9], strategy="min_precision",
            min_precision=1.0, thresholds=[0.5],
        )


def test_invalid_probability_is_rejected():
    with pytest.raises(ValueError, match="Probabilities"):
        evaluate_thresholds([0, 1], [0.2, 1.2])


def test_label_probability_length_must_match():
    with pytest.raises(ValueError, match="equal lengths"):
        evaluate_thresholds([0, 1], [0.5])
