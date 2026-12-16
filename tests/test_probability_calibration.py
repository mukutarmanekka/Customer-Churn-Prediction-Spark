import pytest

from src.probability_calibration import (
    apply_calibrator,
    evaluate_calibration,
    fit_calibrator,
    select_calibrator,
)


def test_identity_calibration_preserves_probabilities():
    calibrator = fit_calibrator([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], "identity")
    assert apply_calibrator(calibrator, [0.1, 0.9]) == [0.1, 0.9]


def test_platt_calibration_returns_valid_probabilities():
    calibrator = fit_calibrator(
        [0, 0, 0, 1, 1, 1],
        [0.2, 0.4, 0.6, 0.4, 0.6, 0.8],
        "platt",
    )
    values = apply_calibrator(calibrator, [0.0, 0.2, 0.5, 0.8, 1.0])
    assert all(0 <= value <= 1 for value in values)
    assert values == sorted(values)


def test_isotonic_calibration_is_monotonic():
    calibrator = fit_calibrator(
        [0, 1, 0, 1, 1, 0],
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "isotonic",
    )
    values = apply_calibrator(calibrator, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert values == sorted(values)
    assert all(0 <= value <= 1 for value in values)


def test_brier_and_ece_are_zero_for_perfect_probabilities():
    result = evaluate_calibration([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])
    assert result["brier_score"] == 0
    assert result["expected_calibration_error"] == 0


def test_calibration_requires_both_classes():
    with pytest.raises(ValueError, match="both label classes"):
        fit_calibrator([0, 0, 0], [0.1, 0.2, 0.3], "platt")


def test_invalid_method_is_rejected():
    with pytest.raises(ValueError, match="must be identity"):
        fit_calibrator([0, 1], [0.2, 0.8], "temperature")


def test_calibration_rejects_invalid_probabilities():
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_calibration([0, 1], [0.2, 1.2])


def test_calibrator_selection_uses_a_separate_selection_sample():
    report = select_calibrator(
        [0, 0, 1, 1, 0, 1], [0.1, 0.3, 0.7, 0.9, 0.2, 0.8],
        [0, 1, 0, 1], [0.2, 0.8, 0.3, 0.7],
    )
    assert report["selected_method"] in {"identity", "platt", "isotonic"}
    assert report["fit_rows"] == 6
    assert report["selection_rows"] == 4
    assert report["candidates"][0]["selection_brier_score"] <= report["candidates"][-1]["selection_brier_score"]


def test_reliability_bins_cover_only_non_empty_bins():
    result = evaluate_calibration([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], bin_count=5)
    assert sum(item["count"] for item in result["reliability_bins"]) == 4
    assert result["brier_score"] >= 0
    assert result["expected_calibration_error"] >= 0
