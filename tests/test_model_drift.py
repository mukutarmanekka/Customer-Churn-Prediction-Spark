import pandas as pd
import pytest

from src.model_drift import compare_batches, population_stability_index


FEATURES = ["amount", "activity"]


def test_psi_is_near_zero_for_identical_distributions():
    reference = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    report = population_stability_index(reference, reference.copy())
    assert report["psi"] == pytest.approx(0.0, abs=1e-9)


def test_psi_detects_shifted_distribution():
    reference = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 5)
    current = pd.Series([30, 31, 32, 33, 34, 35, 36, 37, 38, 39] * 5)
    assert population_stability_index(reference, current)["psi"] > 0.25


def test_compare_reports_missingness_and_prediction_shift():
    reference = pd.DataFrame({
        "amount": [10, 20, 30, 40, None],
        "activity": [1, 1, 2, 2, 3],
        "churn_probability": [0.1, 0.2, 0.3, 0.4, 0.2],
        "predicted_churn": [0, 0, 0, 1, 0],
    })
    current = pd.DataFrame({
        "amount": [10, None, 50, 60, 70],
        "activity": [1, 2, 2, 3, 3],
        "churn_probability": [0.6, 0.7, 0.8, 0.9, 0.8],
        "predicted_churn": [1, 1, 1, 1, 1],
    })
    report = compare_batches(reference, current, features=FEATURES)
    amount = report["features"]["amount"]
    assert amount["reference_missing_rate"] == pytest.approx(0.2)
    assert amount["current_missing_rate"] == pytest.approx(0.2)
    assert amount["distribution"]["current_mean"] > amount["distribution"]["reference_mean"]
    assert report["prediction_distribution"]["predicted_churn_rate"]["reference"] == pytest.approx(0.2)
    assert report["prediction_distribution"]["predicted_churn_rate"]["current"] == pytest.approx(1.0)
    assert report["prediction_distribution"]["probability"]["psi"] > 0


def test_monitor_rejects_missing_contract_feature():
    reference = pd.DataFrame({"amount": [1, 2], "activity": [1, 2]})
    current = pd.DataFrame({"amount": [1, 2]})
    with pytest.raises(ValueError, match="missing contract features"):
        compare_batches(reference, current, features=FEATURES)


def test_monitor_handles_constant_feature():
    reference = pd.DataFrame({"amount": [5, 5, 5, 5]})
    current = pd.DataFrame({"amount": [5, 5, 5, 5]})
    report = compare_batches(reference, current, features=["amount"])
    assert report["features"]["amount"]["psi"] == pytest.approx(0.0, abs=1e-9)


def test_monitor_rejects_empty_batches():
    with pytest.raises(ValueError, match="empty"):
        compare_batches(pd.DataFrame({"amount": [1]}), pd.DataFrame(), features=["amount"])
