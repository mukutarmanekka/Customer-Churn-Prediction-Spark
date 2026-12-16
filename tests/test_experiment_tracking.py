from contextlib import contextmanager
from pathlib import Path

from src.experiment_tracking import log_run, normalize_param


class FakeRun:
    class Info:
        run_id = "run-123"

    info = Info()


class FakeMLflow:
    def __init__(self):
        self.params = None
        self.metrics = None
        self.tags = None
        self.artifacts = []

    @contextmanager
    def start_run(self, run_name):
        self.run_name = run_name
        yield FakeRun()

    def log_params(self, values):
        self.params = values

    def log_metrics(self, values):
        self.metrics = values

    def set_tags(self, values):
        self.tags = values

    def log_artifact(self, path):
        self.artifacts.append(path)


def test_normalize_param_handles_spark_values():
    assert normalize_param(3) == "3"
    assert normalize_param(True) == "True"
    assert normalize_param(None) == "null"
    assert normalize_param([1, 2]) == "[1, 2]"


def test_log_run_records_parameters_metrics_tags_and_artifacts(tmp_path):
    artifact = tmp_path / "metrics.json"
    artifact.write_text("{}", encoding="utf-8")
    mlflow = FakeMLflow()

    run_id = log_run(
        mlflow,
        run_name="RandomForest",
        params={"numTrees": 20, "feature_subset": ["a", "b"]},
        metrics={"validation_pr_auc": 0.42},
        tags={"dataset": "KKBox", "split": "hash"},
        artifacts=[artifact, Path(tmp_path / "missing.json")],
    )

    assert run_id == "run-123"
    assert mlflow.run_name == "RandomForest"
    assert mlflow.params == {"numTrees": "20", "feature_subset": '["a", "b"]'}
    assert mlflow.metrics == {"validation_pr_auc": 0.42}
    assert mlflow.tags == {"dataset": "KKBox", "split": "hash"}
    assert mlflow.artifacts == [str(artifact)]
