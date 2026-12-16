# Temporal validation for KKBox churn prediction

## Why this uses two cohorts

The official KKBox data contains two labelled expiry cohorts:

- `train.csv`: subscribers whose memberships expire in February 2017.
- `train_v2.csv`: a later cohort whose memberships expire in March 2017.

The churn target is whether a subscriber makes a valid new subscription within 30 days after the current membership expires. The label is therefore observed after the feature snapshot. The competition's `WSDMChurnLabeller.scala` example builds February labels from January history and later renewal activity.

The temporal runner follows that boundary:

| Cohort | Labels | Feature cutoff | Role |
|---|---|---|---|
| February 2017 expirations | `train.csv` | 2017-01-31 | Model training |
| March 2017 expirations | `train_v2.csv` | 2017-02-28 | Future validation and test |

It reads `transactions_v2.csv`, which includes the extended transaction history, but filters transactions separately at each cohort's feature cutoff. The same shared feature builder is used by the standard training pipeline and this temporal runner.

## Required files

Place these files in `data/raw/kkbox/`:

- `train.csv`
- `train_v2.csv`
- `transactions_v2.csv`
- `members_v3.csv`

The existing standard training workflow continues to use `train.csv`, `transactions.csv`, and `members_v3.csv`. The two additional files are required only for the temporal evaluation.

Upload the temporal files to HDFS:

```powershell
docker compose exec namenode hdfs dfs -mkdir -p /kkbox/input
docker compose exec -T namenode hdfs dfs -D dfs.client.use.datanode.hostname=false -put -f /opt/project/data/raw/kkbox/train_v2.csv /kkbox/input/train_v2.csv
docker compose exec -T namenode hdfs dfs -D dfs.client.use.datanode.hostname=false -put -f /opt/project/data/raw/kkbox/transactions_v2.csv /kkbox/input/transactions_v2.csv
```

## Run

From the project root, run the temporal evaluation in the Spark master container:

```powershell
$env:SPARK_DRIVER_HOST = "YOUR_MASTER_LAN_IP"
docker compose exec -T spark-master bash -lc "cd /opt/project && HDFS_MASTER_HOST=$env:SPARK_DRIVER_HOST SPARK_DRIVER_HOST=$env:SPARK_DRIVER_HOST OUTPUT_DIR=/opt/project/artifacts /opt/spark/bin/spark-submit --master spark://spark-master:7077 --deploy-mode client --driver-memory 512m --executor-memory 512m --conf spark.driver.host=$env:SPARK_DRIVER_HOST --conf spark.driver.bindAddress=0.0.0.0 --conf spark.driver.port=44575 --conf spark.driver.blockManager.port=44576 --conf spark.executor.memoryOverhead=128m --conf spark.driver.memoryOverhead=128m /opt/project/src/temporal_validation.py"
```

The run trains the same three Spark MLlib candidates with class weights, chooses the model by future-cohort validation PR-AUC, applies the configured decision-threshold strategy to validation predictions, and reports final metrics on the disjoint future-cohort test partition. It also records candidate fit/scoring times and validation metrics in MLflow.

Outputs:
- `artifacts/temporal_validation_metrics.json`
- `artifacts/benchmark_temporal.json` — candidate validation metrics, threshold-based precision/recall/F1 and run timings.
- `artifacts/calibration_temporal.json` — selected probability mapping, candidate Brier scores and held-out reliability metrics.

## Important interpretation

The March cohort is deterministically divided by subscriber hash into separate 50% validation and 50% test subsets. Both subsets are from the later March cohort; this keeps threshold selection separate from final evaluation while preserving the chronological boundary between February training and March evaluation.

This is a two-cohort out-of-time benchmark, not rolling-window cross-validation. It is more representative of future performance than randomly splitting the February cohort, but a longer sequence of labelled monthly cohorts would be needed for repeated rolling-origin backtesting.

The temporal candidate benchmark includes model fit time and validation scoring time. These timings are run-specific and depend on the available Spark cluster resources. See [model_benchmarking.md](model_benchmarking.md) for interpretation and comparison guidance.

The selected classifier's probabilities are calibrated using a deterministic split of the March validation partition. Identity, Platt and isotonic mappings are fitted on one half and compared by Brier score on the other half. The configured decision threshold is then selected on calibrated probabilities from that selection half. The final March test half remains untouched until final evaluation. See [probability_calibration.md](probability_calibration.md) for the method and report fields.

The historical benchmark metrics already published in the README are retained as historical results. They must not be presented as results from this temporal evaluation. The new metrics are only valid after running this workflow against the official data files.
