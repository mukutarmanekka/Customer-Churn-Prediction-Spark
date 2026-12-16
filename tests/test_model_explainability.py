from types import SimpleNamespace

import pytest

from src.model_explainability import extract_feature_importance


class FakeVector:
    def __init__(self, values):
        self.values = values

    def toArray(self):
        return self.values


def test_tree_importance_is_normalized_and_sorted():
    model = SimpleNamespace(stages=[
        SimpleNamespace(featureImportances=FakeVector([0.2, 0.6, 0.2]))
    ])

    result = extract_feature_importance(model, ["a", "b", "c"])

    assert [row["feature"] for row in result] == ["b", "a", "c"]
    assert [row["importance"] for row in result] == pytest.approx([0.6, 0.2, 0.2])
    assert all(row["method"] == "spark_tree_feature_importances" for row in result)


def test_logistic_coefficients_keep_direction_and_use_absolute_importance():
    model = SimpleNamespace(stages=[
        SimpleNamespace(coefficients=FakeVector([-2.0, 1.0]))
    ])

    result = extract_feature_importance(model, ["negative", "positive"])

    assert [row["feature"] for row in result] == ["negative", "positive"]
    assert [row["raw_score"] for row in result] == [-2.0, 1.0]
    assert [row["importance"] for row in result] == pytest.approx([2 / 3, 1 / 3])
    assert result[0]["method"] == "absolute_standardized_logistic_coefficients"


def test_feature_count_must_match_model_vector():
    model = SimpleNamespace(stages=[
        SimpleNamespace(featureImportances=FakeVector([0.2, 0.8]))
    ])

    with pytest.raises(ValueError, match="Expected 3 feature scores"):
        extract_feature_importance(model, ["a", "b", "c"])


def test_unsupported_estimator_fails_clearly():
    model = SimpleNamespace(stages=[SimpleNamespace()])

    with pytest.raises(TypeError, match="Unsupported estimator"):
        extract_feature_importance(model, ["a"])


def test_spark_dense_vector_is_supported():
    pyspark = pytest.importorskip("pyspark")
    from pyspark.ml.linalg import Vectors

    model = SimpleNamespace(stages=[
        SimpleNamespace(featureImportances=Vectors.dense([0.25, 0.75]))
    ])

    result = extract_feature_importance(model, ["signal", "noise"])

    assert [row["feature"] for row in result] == ["noise", "signal"]
    assert [row["importance"] for row in result] == pytest.approx([0.75, 0.25])
