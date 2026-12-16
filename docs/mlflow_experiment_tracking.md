# MLflow experiment tracking

Training records experiments in a local, file-backed MLflow store at
`artifacts/mlruns`. No tracking-server container or cloud account is required.
The Spark master image installs the pinned MLflow client used by the training job.

## What is logged

Each candidate model gets a separate run containing:
- Estimator parameters and the shared feature count.
- Training and validation row counts.
- Validation PR-AUC and ROC-AUC.
- Dataset, feature cutoff, split strategy and Git commit SHA tags.

A separate selected-model run records:
- The selected model and validation-selected decision threshold.
- Validation F1 and held-out test PR-AUC, ROC-AUC, precision, recall, F1 and accuracy.
- The metrics JSON and feature-contract source file as artifacts.

The Spark ML model continues to be saved in the existing HDFS model location.
MLflow stores experiment metadata and evaluation artifacts; this change does not
duplicate the full model artifact.

## View experiments

From the project root, after installing `requirements.txt`:

```powershell
mlflow ui --backend-store-uri artifacts/mlruns --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`. Runs persist between training executions because
the MLflow store is under the project-mounted `artifacts` directory.

## Configuration

- `MLFLOW_TRACKING_URI`: optional tracking URI; defaults to
  `file:/opt/project/artifacts/mlruns` inside the Spark master container.
- `MLFLOW_EXPERIMENT_NAME`: optional experiment name; defaults to
  `KKBox-Customer-Churn`.

The standard training workflow uses a deterministic subscriber-hash 70/15/15 split within the February 2017 expiry cohort. For a genuine later-cohort evaluation, run `src.temporal_validation`; it records a separate `KKBox-Customer-Churn-Temporal` experiment by default, with February training and March validation/test cohorts. See [temporal validation](temporal_validation.md) for the required data and command.
