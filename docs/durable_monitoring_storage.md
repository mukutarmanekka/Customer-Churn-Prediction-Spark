# Durable monitoring history

The dashboard stores model evaluation snapshots and uploaded-batch drift reports in a local SQLite database. SQLite is part of Python's standard library; no additional service or package is required.

## Storage location

By default, the database is created at:

`artifacts/monitoring_history.sqlite3`

Override the location with `MONITORING_DB_PATH` if the dashboard runs on a persistent mounted volume. The parent directory is created automatically. Keep the database on local or mounted storage with reliable file locking; do not place it on an unsupported network filesystem.

The database is runtime data and is ignored by Git along with the rest of `artifacts/`. Back it up with the model artifacts if long-term retention is required.

## What is retained

- **Model runs:** timestamp, evaluation protocol, selected model, test PR-AUC, ROC-AUC, precision, recall, F1, accuracy, Brier score, expected calibration error, decision threshold, row counts, source tracking run ID when available, and the full metrics/metadata JSON.
- **Drift reports:** timestamp, uploaded batch filename, reference/current row counts, feature count, maximum/mean PSI, predicted churn rate when available, and the full report JSON.
- **Feature drift:** one row per feature and drift report, including PSI, reference/current missingness, and mean shift.

Writes are append-only. The dashboard records a model row only after a successful, verified standard training run. A drift row is added when a user runs drift analysis on an uploaded prediction batch. Failed/cancelled training attempts are not recorded as model evaluations.

## Querying the history

The storage API is in `src/monitoring_store.py`:

- `record_model_run(metrics, metadata, protocol="within_cohort")`
- `record_drift_report(report, model_run_id=None, batch_label=None)`
- `list_model_runs(limit=50)`
- `list_drift_reports(limit=50)`
- `list_drift_features(report_id)`

Each function accepts an optional `db_path` argument for tests or custom deployments. `list_drift_features` returns the feature-level rows for one report. The dashboard displays recent model quality and maximum-PSI trends across stored runs.

The default dashboard workflow currently records standard within-cohort training runs. The storage API accepts a protocol label so other evaluation workflows can be integrated without changing the schema.

## Validation

Run:

```powershell
python -m pytest -q tests/test_monitoring_store.py
```

Tests use temporary SQLite databases and do not touch production monitoring history.
