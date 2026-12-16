<div align="center">

# Customer Churn Prediction & Retention Analytics

**A distributed PySpark machine-learning pipeline with a live cluster-monitoring and retention analytics dashboard.**

[![Apache Spark](https://img.shields.io/badge/Apache_Spark-4.1.4-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![PySpark](https://img.shields.io/badge/PySpark-4.1.4-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)](https://spark.apache.org/docs/latest/api/python/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Hadoop HDFS](https://img.shields.io/badge/Hadoop_HDFS-3.2.1-66CCFF?style=for-the-badge&logo=apachehadoop&logoColor=black)](https://hadoop.apache.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Spark MLlib](https://img.shields.io/badge/Spark-MLlib-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)](https://spark.apache.org/mllib/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Visualization-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/python/)

[![Dataset](https://img.shields.io/badge/Dataset-KKBox%20WSDM%202018-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data)

</div>

---

**Domain:** Distributed data engineering, machine learning and retention analytics  
**Dataset:** KKBox WSDM 2018 Churn Prediction Challenge  
**Core stack:** Apache Spark 4.1.4, PySpark, Spark MLlib, Hadoop HDFS, Docker Compose, Streamlit, FastAPI, Pandas and Plotly

## 1. Executive summary

This project implements a distributed subscription-churn prediction pipeline for the KKBox music-streaming subscription dataset. It ingests subscriber labels, subscription transaction history and member attributes into HDFS, builds subscriber-level features with PySpark, trains and compares three Spark MLlib classifiers, selects a model and decision threshold using validation data, evaluates the selected model on a held-out test set, and exposes predictions through an interactive Streamlit retention workbench.

The project also includes operational controls and infrastructure observability. Training runs in a background thread, can be stopped from the dashboard, and reports RUNNING, COMPLETED, FAILED or CANCELLED lifecycle states. The Results tab preserves the latest verified successful result even if a later attempt is stopped or fails. The separate Monitoring tab displays live Spark, HDFS, Docker, master-host and worker-host telemetry. An optional FastAPI service exposes authenticated single and batch predictions from the saved, calibrated Spark MLlib model.

## 2. Problem statement and objectives

Subscription businesses need to identify subscribers who are likely to churn so retention teams can prioritize outreach and incentives. The project addresses the prediction and operational workflow rather than claiming that a model score alone prevents churn.

Objectives:
- Build a repeatable distributed ETL and machine-learning workflow.
- Use HDFS as the shared distributed storage layer.
- Perform feature engineering and model training with PySpark and Spark MLlib.
- Compare multiple classifiers under a consistent validation protocol.
- Select the decision threshold without tuning on the final test set.
- Produce subscriber-level churn probabilities and risk bands.
- Provide a dashboard for model evaluation, retention-list filtering and cluster monitoring.
- Serve calibrated single-subscriber and batch predictions through an optional API with feature-contract validation and API-key protection.
- Support physical workers, local Docker-only development and a hybrid topology combining Docker workers on the physical Windows master with workers on separate physical PCs.
- Preserve verified successful results when an individual training attempt is cancelled or fails.

## 3. System architecture

### 3.1 Hybrid cluster architecture

![Excalidraw-style architecture diagram](assets/architecture.jpg)

*The diagram shows the Windows master, local Docker Spark workers, physical Windows/Linux workers, HDFS, the PySpark/Spark MLlib pipeline, and the Streamlit Results and Monitoring dashboard.*

### 3.2 Logical data and execution flow

```mermaid
flowchart LR
    A[KKBox CSV datasets] --> B[HDFS input]
    B --> C[PySpark feature engineering]
    C --> D[Subscriber feature table]
    D --> E[70/15/15 deterministic hash split]
    E --> F[Train Logistic Regression]
    E --> G[Train Random Forest]
    E --> H[Train Gradient-Boosted Trees]
    F --> I[Validation PR-AUC comparison]
    G --> I
    H --> I
    I --> J[Select model and validation threshold]
    J --> K[Held-out test evaluation]
    K --> L[HDFS predictions and model]
    L --> M[Verified local artifacts]
    M --> N[Streamlit Results and Retention Workbench]
    O[Spark / HDFS / Docker / host telemetry] --> P[Streamlit Monitoring]
```

### 3.2 Infrastructure components

| Component | Responsibility |
|---|---|
| HDFS NameNode | HDFS namespace, metadata and block-location management |
| HDFS DataNode | Stores distributed input and output blocks |
| Spark Standalone master | Coordinates worker registration and application scheduling |
| Spark workers | Execute distributed Spark tasks and ML workloads |
| Spark driver | Orchestrates feature engineering, model training and evaluation |
| Docker Compose | Runs the master-side HDFS and Spark services |
| Worker telemetry agent | Exposes real host CPU, memory, disk and network metrics over HTTP |
| Streamlit | Training controls, Results, retention analysis and Monitoring |

The standard master-side Compose stack contains the NameNode, DataNode and Spark master. The Windows master can also run one or more Docker bridge Spark Workers. In Hybrid (local Docker + physical) mode, those local Docker workers run alongside native Spark Workers on separate physical PCs. The dashboard validates the expected local Docker container IPs and selected physical worker IPs before submitting training. The physical workers must be reachable over the LAN; Docker bridge workers are intentionally local to the master PC.

## 4. Dataset and data scope

The project uses the official **KKBox WSDM 2018 Churn Prediction Challenge** dataset.

<div align="center">

[![Download dataset from Kaggle](https://img.shields.io/badge/Download%20Dataset-Kaggle%20Competition-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data)

</div>

### Download and prepare the data

1. Create or sign in to your [Kaggle account](https://www.kaggle.com/).
2. Open the [KKBox Churn Prediction Challenge — Data page](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data).
3. Read and accept the competition rules if Kaggle prompts you to do so.
4. Download the competition data archive and extract the following **three required CSV files** for the standard training workflow. For temporal validation, also obtain the two optional cohort files listed below:
   - `train.csv` — subscriber identifiers and the official `is_churn` target.
   - `transactions.csv` — payment, subscription plan, renewal and cancellation history.
   - `members_v3.csv` — registration, demographic and member attributes.
   - `train_v2.csv` — optional labelled March 2017 expiry cohort for temporal validation.
   - `transactions_v2.csv` — optional extended transaction history for temporal validation.
5. Place the extracted files in this exact project directory structure:

```text
data/
└── raw/
    └── kkbox/
        ├── train.csv
        ├── transactions.csv
        ├── members_v3.csv
        ├── train_v2.csv             # optional: temporal validation
        └── transactions_v2.csv     # optional: temporal validation
```

The application setup uploads the three standard files to HDFS under `/kkbox/input/`. The optional temporal-validation files must be uploaded separately as described in [docs/temporal_validation.md](docs/temporal_validation.md). **Do not rename the files or place them in a different directory.**

> **Dataset access:** The data is hosted by Kaggle, not by this repository. A Kaggle account and acceptance of the competition rules may be required. The raw dataset is intentionally excluded from Git because of its size and the competition's data-use terms. Do not upload or redistribute the competition files through this repository.

**Standard training feature cutoff:** 2017-01-31. This is the information boundary for the February 2017 expiry cohort; transactions after this date are excluded from its features. The temporal workflow builds the later March cohort with a separate 2017-02-28 cutoff.

The current implementation does not aggregate the large listening activity logs (`user_logs.csv` and `user_logs_v2.csv`). These files are not required by the current pipeline.

## 5. Data engineering and feature engineering

PySpark reads the source datasets from HDFS, applies the feature cutoff and constructs one feature row per subscriber. The engineered variables represent subscription activity, payment behaviour, renewal/cancellation behaviour, recency and member attributes.

The current feature set contains 20 variables:

| Feature group | Features |
|---|---|
| Transaction volume and value | transaction_count, lifetime_amount_paid, avg_amount_paid, avg_plan_price, avg_plan_days |
| Renewal and cancellation | auto_renew_rate, cancel_rate, last_auto_renew, last_cancel |
| Recency and recent activity | days_since_last_transaction, transactions_last_30d, transactions_last_90d, transactions_last_180d, amount_last_90d |
| Most recent transaction | last_payment_method |
| Member attributes | city, bd, registered_via, gender_code, registration_days |

Recency is the number of days between the feature cutoff and the most recent eligible transaction. Recent activity features summarize transaction counts and amounts over the specified lookback windows. The target is the competition-provided is_churn label. The dataset is imbalanced, so the training pipeline uses class-weighted estimators.

## 6. Train, validation and test methodology

The subscriber population is divided deterministically by subscriber hash:
- Training: 70%
- Validation: 15%
- Test: 15%

This is a deterministic subscriber-level split within the February 2017 expiry cohort, not a chronological holdout. It remains the default workflow for repeatable model development. Its validation and test results should be interpreted as a within-cohort retrospective benchmark.

For an out-of-time evaluation, use the separate [temporal validation workflow](docs/temporal_validation.md). It trains on the February expiry cohort with features available through 2017-01-31, then evaluates on the March expiry cohort using features available through 2017-02-28. The March cohort is split by subscriber hash into separate validation and test samples so threshold selection does not touch the final test sample.

The validation set is used to compare models and select the operating threshold using the configured strategy. The held-out test set is used for final reporting after model and threshold selection; it is never used to tune the threshold.

## 7. Model development

Three class-weighted Spark MLlib models are trained and compared:

1. **Logistic Regression** — linear baseline classifier.
2. **Random Forest** — bagged tree ensemble that captures nonlinear feature interactions.
3. **Gradient-Boosted Trees** — sequential tree ensemble that focuses later trees on errors from earlier trees.

Validation PR-AUC is the primary model-selection metric because churn is the minority class. ROC-AUC is also reported. The decision threshold is selected on validation data using configurable F1, minimum-precision, minimum-recall or weighted-error-cost strategies, then fixed for held-out test evaluation. See [docs/threshold_optimization.md](docs/threshold_optimization.md).

## 8. Reported benchmark results

The metrics below are preserved historical results from an earlier run, before the February-cohort feature cutoff was corrected to 2017-01-31. They are retained for traceability, but must not be treated as leakage-safe results or compared directly with the new temporal evaluation. Rerun training to produce results using the corrected cutoff. A later successful run replaces the preserved successful result snapshot.

### 8.1 Dataset split

| Measure | Value |
|---|---:|
| Training subscribers | 694,513 |
| Validation subscribers | 149,393 |
| Held-out test subscribers | 149,025 |
| Churned labels | 44,653 |
| Retained labels | 649,860 |
| Overall observed churn rate | 6.39% |

### 8.2 Validation model comparison

| Model | Validation PR-AUC | Validation ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.6601 | 0.9679 |
| Random Forest | 0.8116 | 0.9814 |
| Gradient-Boosted Trees | **0.8346** | **0.9836** |

Gradient-Boosted Trees achieved the highest validation PR-AUC and was selected.

### 8.3 Selected threshold and held-out test metrics

The validation-selected decision threshold was **0.70**.

| Metric | Held-out test result |
|---|---:|
| PR-AUC | **0.8364** |
| ROC-AUC | **0.9854** |
| Precision | 66.71% |
| Recall | 91.37% |
| F1 score | 0.7712 |
| Specificity | 96.96% |
| Balanced accuracy | 0.9416 |
| Accuracy | 96.61% |

Confusion matrix:

| | Predicted retained | Predicted churned |
|---|---:|---:|
| Actually retained | 135,444 (TN) | 4,253 (FP) |
| Actually churned | 805 (FN) | 8,523 (TP) |

The selected threshold prioritizes high churn recall while maintaining useful precision. This identifies most churned subscribers, at the cost of including some retained subscribers in the intervention list. Business teams should consider campaign capacity and intervention costs before choosing a production threshold.

## 9. Dashboard and user workflows

The Streamlit interface intentionally retains two separate tabs.

### 9.1 Results

The Results tab contains:
- Held-out subscriber count and observed churn rate.
- Selected model and test PR-AUC.
- Test ROC-AUC, precision, recall and F1.
- Validation model-comparison chart and table, including candidate fit/scoring times and threshold-based metrics.
- Structured benchmark report for within-cohort evaluation, with an optional side-by-side view when the temporal report is available.
- Probability calibration comparison (identity, Platt and isotonic), Brier score, expected calibration error and test reliability diagram.
- Held-out confusion matrix.
- Subscriber risk-segment distribution.
- Churn-probability histogram.
- Retention action workbench with risk-level and minimum-probability filters.
- Downloadable filtered retention list.
- Validation threshold optimization chart showing precision, recall and F1 across candidate thresholds.
- Expandable evaluation details and limitations.

A cancelled or failed training attempt does not erase the previous verified result. The tab reports the latest attempt's status and continues to display metrics and predictions from the most recent successful run. A new result snapshot is published only after the new model, metrics and predictions pass artifact checks.

### 9.2 Monitoring

The Monitoring tab refreshes its monitoring fragment every five seconds; it does not intentionally refresh the entire dashboard page on that interval. It displays:
- Spark master availability and registered worker state.
- Worker host, Spark UI reachability, cores, allocated memory, executor count and active applications.
- Worker host CPU, RAM, disk and network metrics from the node telemetry agent.
- Master-host CPU, RAM, disk and network metrics.
- Docker container CPU, memory, network and block I/O.
- Spark jobs, tasks, stages, executor activity, shuffle and spill metrics.
- HDFS capacity, DataNode state, missing blocks and under-replicated blocks.
- Training lifecycle state and the training log.

Spark worker core and memory values are Spark allocations, not physical host CPU or RAM usage. Host-level worker metrics are read separately from the agent endpoint.

The Results tab also retains successful model evaluation snapshots and uploaded-batch drift reports in `artifacts/monitoring_history.sqlite3`. This SQLite history survives dashboard reruns and restarts; it includes model quality/calibration metrics, batch-level PSI summaries and queryable per-feature drift rows. See [durable monitoring storage](docs/durable_monitoring_storage.md) for the schema and API. Live infrastructure polling remains session-scoped.

## 10. Training lifecycle and result integrity

A training attempt moves through one of these states:

| State | Meaning |
|---|---|
| RUNNING | Cluster preparation or training is in progress |
| COMPLETED | Training and required artifact verification succeeded |
| CANCELLED | The user stopped the current training attempt |
| FAILED | The pipeline exited with an error |

Training runs in a background thread so Monitoring can remain responsive. The Stop control requests termination of this project's Spark driver entry point; HDFS and the Spark master remain available.

On a successful run, the application verifies non-empty prediction CSV output, the saved MLlib model and valid metrics. It then stores a copy under artifacts/last_successful/. A later cancelled or failed attempt may leave temporary working artifacts in artifacts/, but it does not replace this verified result snapshot.

## 11. Monitoring agent and security boundary

The standalone src/node_monitor_agent.py exposes GET /health and GET /metrics. It listens on TCP 9108 and reports host-level CPU, memory, disk and cumulative network counters using psutil. Run it on each worker host. The master collects its own OS metrics directly and does not need this agent.

The worker does not need the full project directory or datasets just to expose telemetry; only the agent script and psutil are needed for monitoring. A Spark worker additionally needs a compatible Spark runtime, Java and the configured Python interpreter.

Restrict inbound TCP 9108 to the master LAN IP. Do not expose the telemetry endpoint to untrusted networks.

## 12. Repository layout

| Path | Purpose |
|---|---|
| app.py | Streamlit application, training lifecycle and Results/Monitoring tabs |
| src/train_churn_model.py | PySpark feature engineering, model training, evaluation and prediction |
| src/monitoring.py | Spark, HDFS, Docker, master and worker telemetry collection |
| src/feature_contract.py | Shared model feature definitions used by training and drift monitoring |
| src/feature_engineering.py | Shared cutoff-aware feature builder for each labelled cohort |
| src/temporal_validation.py | February-to-March out-of-time validation and MLflow tracking |
| src/model_explainability.py | Model-native feature importance for Spark MLlib classifiers |
| src/model_benchmarking.py | Consistent candidate benchmark rows and protocol-specific reports |
| src/probability_calibration.py | Platt/isotonic probability calibration, Brier score and reliability metrics |
| src/threshold_optimization.py | Validation-only threshold search with F1, precision/recall constraints and weighted error cost |
| src/model_drift.py | Training-reference batch drift analysis (PSI, missingness and prediction shifts) |
| src/monitoring_store.py | Append-only SQLite history for model evaluations and batch drift reports |
| src/experiment_tracking.py | Small MLflow adapter for logging model experiment runs |
| tests/test_experiment_tracking.py | Unit tests for experiment parameter and metric logging |
| docs/mlflow_experiment_tracking.md | MLflow setup, tracked metadata and UI usage |
| docs/model_explainability.md | Feature importance methods, outputs and interpretation limits |
| docs/model_benchmarking.md | Candidate benchmark metrics, timing interpretation and report artifacts |
| docs/probability_calibration.md | Calibration methodology, test metrics and applying the saved calibration mapping |
| docs/threshold_optimization.md | Threshold strategies, relative error costs and configuration |
| tests/test_model_drift.py | Unit tests for the model-data monitoring module |
| tests/test_monitoring_store.py | SQLite persistence and history retrieval tests |
| tests/test_model_benchmarking.py | Unit tests for benchmark rows and report validation |
| tests/test_probability_calibration.py | Unit tests for calibration mappings, Brier score and reliability bins |
| docs/model_drift_monitoring.md | Drift monitoring usage and PSI interpretation guide |
| docs/durable_monitoring_storage.md | SQLite monitoring history schema, retention and query API |
| docs/model_serving_api.md | Authenticated model serving API setup, request contract and security |
| src/monitoring_ui.py | Monitoring tab and live charts |
| src/node_monitor_agent.py | Standalone worker host metrics endpoint |
| docker/Dockerfile.spark | Project Spark runtime image |
| src/model_serving.py | Spark MLlib model loading, feature validation and calibrated inference |
| src/serving_api.py | FastAPI health, readiness, metadata, single and batch prediction endpoints |
| tests/test_model_serving.py | Model-serving contract, calibration, API-key and endpoint tests |
| scripts/smoke_test_model_serving.py | End-to-end Spark model save/load and inference smoke test |
| docs/prediction_request.example.json | Example single-subscriber prediction payload |
| docker-compose.yml | HDFS, Spark services, optional local worker and optional model-serving API |
| scripts/run_cluster.ps1 | Windows master cluster bootstrap |
| setup_linux_master | Short Linux master setup entry point |
| setup_linux_master.sh | Linux master bootstrap and dashboard launcher |
| setup_linux_worker.sh | Native Linux worker and telemetry bootstrap |
| setup_windows_master_wsl.ps1 | Windows-to-WSL2 Linux master setup |
| setup_windows_worker_wsl.ps1 | Windows-to-WSL2 Linux worker setup |
| setup.md | Full environment and cluster setup guide |
| artifacts/ | Runtime-only outputs, ignored by Git; the dashboard preserves the latest verified successful run locally |

## 13. Limitations and responsible interpretation

- Listening activity logs are not yet included in feature engineering.
- The default deterministic hash split is within the February cohort; use the separate two-cohort temporal workflow for an out-of-time benchmark.
- Competition labels and historical data may not represent a current production population.
- High predictive performance does not establish that a retention offer will causally prevent churn.
- Threshold choice should account for intervention cost, campaign capacity and false-positive/false-negative trade-offs.
- Live cluster telemetry charts are held in the active Streamlit session; model evaluation and uploaded-batch drift history are persisted separately in local SQLite.
- Spark Standalone does not provide strict per-application host affinity. The dashboard's selected-host control is a required-host preflight, not a guarantee that tasks execute only on those hosts.

## 14. Further development

Potential extensions include listening-activity feature aggregation, repeated rolling-origin backtesting across additional labelled cohorts, durable live infrastructure telemetry, automated worker service management and scheduled model retraining.

---

For installation, network configuration, worker setup and run commands, see **[setup.md](setup.md)**.
