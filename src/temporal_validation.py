import json, os
from datetime import datetime, timezone
import time
from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import BinaryClassificationEvaluator

from src.experiment_tracking import log_run
from src.feature_contract import FEATURES
from src.feature_engineering import build_cohort_features
from src.model_explainability import extract_feature_importance
from src.threshold_optimization import select_threshold
from src.model_benchmarking import build_candidate_benchmark, build_benchmark_report
from src.probability_calibration import select_calibrator, apply_calibrator, evaluate_calibration


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("OUTPUT_DIR", str(ROOT / "artifacts")))
TRAIN_CUTOFF = "2017-01-31"
FUTURE_CUTOFF = "2017-02-28"


def main():
    driver_python = os.getenv("SPARK_PYSPARK_DRIVER_PYTHON", "/usr/bin/python3")
    executor_python = os.getenv("SPARK_PYSPARK_PYTHON", "python3.10")
    hdfs_host = os.getenv("HDFS_MASTER_HOST", os.getenv("SPARK_DRIVER_HOST", "192.168.137.1")).strip()
    hdfs_uri = os.getenv("HDFS_NAMENODE_URI", f"hdfs://{hdfs_host}:9000").rstrip("/")
    driver_host = os.getenv("SPARK_DRIVER_HOST", hdfs_host).strip()
    spark = (SparkSession.builder.appName("KKBoxTemporalChurnValidation")
             .config("spark.driver.host", driver_host)
             .config("spark.driver.bindAddress", "0.0.0.0")
             .config("spark.driver.port", "44575")
             .config("spark.driver.blockManager.port", "44576")
             .config("spark.ui.bindAddress", "0.0.0.0")
             .config("spark.ui.port", "4040")
             .config("spark.network.timeout", "240s")
             .config("spark.executor.heartbeatInterval", "30s")
             .config("spark.rpc.askTimeout", "240s")
             .config("spark.pyspark.python", executor_python)
             .config("spark.pyspark.driver.python", driver_python)
             .config("spark.executorEnv.PYSPARK_PYTHON", executor_python)
             .config("spark.hadoop.dfs.client.use.datanode.hostname", "true")
             .config("spark.blockManager.port", "7100")
             .config("spark.port.maxRetries", "20")
             .config("spark.sql.shuffle.partitions", os.getenv("SPARK_SHUFFLE_PARTITIONS", "48"))
             .config("spark.sql.adaptive.enabled", "true")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    train_labels = os.getenv("TEMPORAL_TRAIN_LABELS_PATH", f"{hdfs_uri}/kkbox/input/train.csv")
    future_labels = os.getenv("TEMPORAL_FUTURE_LABELS_PATH", f"{hdfs_uri}/kkbox/input/train_v2.csv")
    transactions = os.getenv("TEMPORAL_TRANSACTIONS_PATH", f"{hdfs_uri}/kkbox/input/transactions_v2.csv")
    members = os.getenv("MEMBERS_PATH", f"{hdfs_uri}/kkbox/input/members_v3.csv")

    import mlflow
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", f"file:{OUT / 'mlruns'}")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "KKBox-Customer-Churn-Temporal")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    train = build_cohort_features(spark, train_labels, transactions, members, TRAIN_CUTOFF).cache()
    future = build_cohort_features(spark, future_labels, transactions, members, FUTURE_CUTOFF).cache()

    # February labels train the model. March labels are a future cohort; split that cohort
    # deterministically so threshold selection and final test evaluation remain disjoint.
    future = future.withColumn("cohort_bucket", F.pmod(F.xxhash64("msno"), F.lit(100)))
    validation = future.filter(F.col("cohort_bucket") < 50).drop("cohort_bucket").cache()
    test = future.filter(F.col("cohort_bucket") >= 50).drop("cohort_bucket").cache()

    train_counts = {int(r["label"]): r["count"] for r in train.groupBy("label").count().collect()}
    validation_counts = {int(r["label"]): r["count"] for r in validation.groupBy("label").count().collect()}
    test_counts = {int(r["label"]): r["count"] for r in test.groupBy("label").count().collect()}
    train_rows = sum(train_counts.values())
    validation_rows = sum(validation_counts.values())
    test_rows = sum(test_counts.values())
    if len(train_counts) != 2 or len(validation_counts) != 2 or len(test_counts) != 2:
        raise ValueError(
            f"Temporal cohort split must contain both labels: train={train_counts}, "
            f"validation={validation_counts}, test={test_counts}"
        )

    weights = {
        0: train_rows / (2 * train_counts[0]),
        1: train_rows / (2 * train_counts[1]),
    }
    train = train.withColumn(
        "class_weight",
        F.when(F.col("label") == 1, F.lit(weights[1])).otherwise(F.lit(weights[0]))
    )

    assembler = VectorAssembler(inputCols=FEATURES, outputCol="raw_features", handleInvalid="keep")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True)
    candidates = [
        ("LogisticRegression", LogisticRegression(featuresCol="features", labelCol="label",
          weightCol="class_weight", maxIter=80, regParam=0.05)),
        ("RandomForest", RandomForestClassifier(featuresCol="features", labelCol="label",
          weightCol="class_weight", numTrees=80, maxDepth=8, seed=42)),
        ("GradientBoostedTrees", GBTClassifier(featuresCol="features", labelCol="label",
          weightCol="class_weight", maxIter=35, maxDepth=5, stepSize=0.08, seed=42))
    ]
    pr = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR")
    roc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
    experiment_tags = {
        "dataset": "KKBox WSDM 2018 Churn Prediction Challenge",
        "split_strategy": "february_train_march_future_cohort",
        "training_feature_cutoff": TRAIN_CUTOFF,
        "future_feature_cutoff": FUTURE_CUTOFF,
        "training_cohort": "February 2017 membership expirations",
        "evaluation_cohort": "March 2017 membership expirations",
        "git_commit": os.getenv("GIT_COMMIT", "unknown"),
        "feature_count": str(len(FEATURES)),
    }

    threshold_strategy = os.getenv("DECISION_THRESHOLD_STRATEGY", "f1").strip().lower()
    min_precision = float(os.getenv("MIN_PRECISION_TARGET", "0.65"))
    min_recall = float(os.getenv("MIN_RECALL_TARGET", "0.90"))
    false_positive_cost = float(os.getenv("FALSE_POSITIVE_COST", "1.0"))
    false_negative_cost = float(os.getenv("FALSE_NEGATIVE_COST", "1.0"))
    results, fitted, candidate_run_ids, threshold_selections = [], {}, {}, {}
    for name, estimator in candidates:
        fit_started = time.perf_counter()
        model = Pipeline(stages=[assembler, scaler, estimator]).fit(train)
        fit_seconds = time.perf_counter() - fit_started

        scoring_started = time.perf_counter()
        validation_scores = (model.transform(validation)
                             .withColumn("churn_probability", vector_to_array("probability")[1])
                             .cache())
        validation_pr_auc = pr.evaluate(validation_scores)
        validation_roc_auc = roc.evaluate(validation_scores)
        validation_rows_data = validation_scores.select("label", "churn_probability").collect()
        try:
            threshold_selection = select_threshold(
                [int(row.label) for row in validation_rows_data],
                [float(row.churn_probability) for row in validation_rows_data],
                strategy=threshold_strategy,
                min_precision=min_precision,
                min_recall=min_recall,
                false_positive_cost=false_positive_cost,
                false_negative_cost=false_negative_cost,
            )
        except ValueError as exc:
            if threshold_strategy not in {"min_precision", "min_recall"} or not str(exc).startswith("No candidate threshold meets minimum"):
                raise
            threshold_selection = None
        validation_scoring_seconds = time.perf_counter() - scoring_started
        validation_scores.unpersist()

        benchmark_row = build_candidate_benchmark(
            name, fit_seconds, validation_scoring_seconds,
            validation_pr_auc, validation_roc_auc, threshold_selection,
        )
        validation_metrics = {
            "validation_pr_auc": validation_pr_auc,
            "validation_roc_auc": validation_roc_auc,
            "fit_seconds": fit_seconds,
            "validation_scoring_seconds": validation_scoring_seconds,
        }
        if threshold_selection is not None:
            validation_metrics.update({
                "validation_precision": benchmark_row["validation_precision"],
                "validation_recall": benchmark_row["validation_recall"],
                "validation_f1": benchmark_row["validation_f1"],
                "validation_threshold": benchmark_row["validation_threshold"],
            })
        params = {f"estimator_{p.name}": v for p, v in estimator.extractParamMap().items()}
        candidate_run_ids[name] = log_run(
            mlflow,
            run_name=f"temporal-{name}",
            params={
                **params,
                "feature_count": len(FEATURES),
                "training_rows": train_rows,
                "future_validation_rows": validation_rows,
                "training_feature_cutoff": TRAIN_CUTOFF,
                "future_feature_cutoff": FUTURE_CUTOFF,
                "decision_threshold_strategy": threshold_strategy,
            },
            metrics=validation_metrics,
            tags={**experiment_tags, "run_type": "temporal_candidate", "model": name},
        )
        results.append(benchmark_row)
        fitted[name] = model
        threshold_selections[name] = threshold_selection

    benchmark_report = build_benchmark_report(
        "out_of_time",
        "Train on February 2017 expiry cohort; validate on a deterministic 50% subscriber-hash partition of the March 2017 expiry cohort.",
        train_rows,
        validation_rows,
        len(FEATURES),
        threshold_strategy,
        results,
    )
    winner = benchmark_report["selected_model_by_validation_pr_auc"]
    model = fitted[winner]
    calibration_fit = validation.filter(F.pmod(F.xxhash64("msno"), F.lit(2)) == 0)
    calibration_selection = validation.filter(F.pmod(F.xxhash64("msno"), F.lit(2)) == 1)
    calibration_fit_scores = (model.transform(calibration_fit)
                              .withColumn("raw_churn_probability", vector_to_array("probability")[1]))
    calibration_selection_scores = (model.transform(calibration_selection)
                                    .withColumn("raw_churn_probability", vector_to_array("probability")[1]))
    fit_rows = calibration_fit_scores.select("label", "raw_churn_probability").collect()
    selection_rows = calibration_selection_scores.select("label", "raw_churn_probability").collect()
    calibration_selection_report = select_calibrator(
        [int(row.label) for row in fit_rows],
        [float(row.raw_churn_probability) for row in fit_rows],
        [int(row.label) for row in selection_rows],
        [float(row.raw_churn_probability) for row in selection_rows],
    )
    calibrator = calibration_selection_report["calibrator"]
    calibration_udf = F.udf(
        lambda value: float(apply_calibrator(calibrator, float(value))),
        DoubleType(),
    )
    calibration_selection_scores = calibration_selection_scores.withColumn(
        "churn_probability", calibration_udf(F.col("raw_churn_probability"))
    )
    calibrated_selection_rows = calibration_selection_scores.select("label", "churn_probability").collect()
    threshold_selection = select_threshold(
        [int(row.label) for row in calibrated_selection_rows],
        [float(row.churn_probability) for row in calibrated_selection_rows],
        strategy=threshold_strategy,
        min_precision=min_precision,
        min_recall=min_recall,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
    )
    best = threshold_selection["metrics"]
    validation_calibration = evaluate_calibration(
        [int(row.label) for row in calibrated_selection_rows],
        [float(row.churn_probability) for row in calibrated_selection_rows],
    )
    feature_importance = extract_feature_importance(model, FEATURES)

    test_scores = (model.transform(test)
                   .withColumn("raw_churn_probability", vector_to_array("probability")[1])
                   .withColumn("churn_probability", calibration_udf(F.col("raw_churn_probability"))))
    predictions = test_scores.withColumn(
        "predicted_churn", (F.col("churn_probability") >= best["threshold"]).cast("int")
    )
    matrix = {(int(r.label), int(r.predicted_churn)): r["count"]
              for r in predictions.groupBy("label", "predicted_churn").count().collect()}
    tn, fp = matrix.get((0, 0), 0), matrix.get((0, 1), 0)
    fn, tp = matrix.get((1, 0), 0), matrix.get((1, 1), 0)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    test_calibration_rows = test_scores.select(
        "label", "raw_churn_probability", "churn_probability"
    ).collect()
    test_labels = [int(row.label) for row in test_calibration_rows]
    test_raw_probabilities = [float(row.raw_churn_probability) for row in test_calibration_rows]
    test_calibrated_probabilities = [float(row.churn_probability) for row in test_calibration_rows]
    test_raw_calibration = evaluate_calibration(test_labels, test_raw_probabilities)
    test_calibrated_calibration = evaluate_calibration(test_labels, test_calibrated_probabilities)
    calibration_report = {
        "selected_method": calibration_selection_report["selected_method"],
        "selection_metric": calibration_selection_report["selection_metric"],
        "calibration_fit_rows": calibration_selection_report["fit_rows"],
        "calibration_selection_rows": calibration_selection_report["selection_rows"],
        "candidate_comparison": calibration_selection_report["candidates"],
        "calibrator_parameters": {
            key: value for key, value in calibrator.items() if key != "method"
        },
        "validation_selection": validation_calibration,
        "test_uncalibrated": test_raw_calibration,
        "test_calibrated": test_calibrated_calibration,
        "test_brier_improvement": test_raw_calibration["brier_score"] - test_calibrated_calibration["brier_score"],
    }
    test_metrics = {
        "test_brier_score": test_calibrated_calibration["brier_score"],
        "test_expected_calibration_error": test_calibrated_calibration["expected_calibration_error"],
        "test_pr_auc": pr.evaluate(test_scores),
        "test_roc_auc": roc.evaluate(test_scores),
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
        "test_accuracy": (tn + tp) / test_rows,
    }

    metrics = {
        "dataset": "KKBox WSDM 2018 Churn Prediction Challenge",
        "validation_strategy": "Train on February 2017 expiry cohort; evaluate on March 2017 expiry cohort.",
        "training_cohort": "train.csv (February 2017 membership expirations)",
        "future_cohort": "train_v2.csv (March 2017 membership expirations)",
        "training_feature_cutoff": TRAIN_CUTOFF,
        "future_feature_cutoff": FUTURE_CUTOFF,
        "future_cohort_partition": "Deterministic subscriber hash: 50% validation, 50% test",
        "training_rows": train_rows,
        "validation_rows": validation_rows,
        "test_rows": test_rows,
        "training_label_distribution": {str(k): int(v) for k, v in train_counts.items()},
        "validation_model_comparison": results,
        "model_benchmark": benchmark_report,
        "selected_model": winner,
        "validation_threshold": best["threshold"],
        "validation_threshold_strategy": threshold_strategy,
        "validation_threshold_constraints": threshold_selection["constraints"],
        "validation_threshold_metrics": best,
        "threshold_curve": threshold_selection["threshold_curve"],
        "probability_calibration": calibration_report,
        **test_metrics,
        "test_confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "features": FEATURES,
        "feature_importance": feature_importance,
        "experiment_tracking": {
            "experiment_name": experiment_name,
            "tracking_uri": tracking_uri,
            "candidate_run_ids": candidate_run_ids,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "The future March cohort is partitioned by subscriber hash for separate threshold-selection and final-test samples.",
            "This is a two-cohort out-of-time benchmark, not repeated rolling-window backtesting.",
            "Use the competition-provided train_v2.csv labels; do not regenerate labels from incomplete transaction history."
        ],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    metrics_path = OUT / "temporal_validation_metrics.json"
    feature_importance_path = OUT / "temporal_feature_importance.json"
    benchmark_path = OUT / "benchmark_temporal.json"
    calibration_path = OUT / "calibration_temporal.json"
    calibration_path.write_text(json.dumps(calibration_report, indent=2), encoding="utf-8")
    benchmark_path.write_text(json.dumps(benchmark_report, indent=2), encoding="utf-8")
    feature_importance_path.write_text(json.dumps(feature_importance, indent=2), encoding="utf-8")
    with mlflow.start_run(run_name=f"temporal-selected-{winner}") as run:
        metrics["experiment_tracking"]["selected_run_id"] = run.info.run_id
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        mlflow.log_params({
            "selected_model": winner,
            "decision_threshold": best["threshold"],
            "decision_threshold_strategy": threshold_strategy,
            "probability_calibration_method": calibration_selection_report["selected_method"],
            "false_positive_cost": false_positive_cost,
            "false_negative_cost": false_negative_cost,
            "min_precision_target": min_precision if threshold_strategy == "min_precision" else "not_used",
            "min_recall_target": min_recall if threshold_strategy == "min_recall" else "not_used",
            "training_feature_cutoff": TRAIN_CUTOFF,
            "future_feature_cutoff": FUTURE_CUTOFF,
            "training_rows": train_rows,
            "future_validation_rows": validation_rows,
            "future_test_rows": test_rows,
        })
        mlflow.log_metrics({
            "validation_f1": best["f1"],
            "validation_expected_cost_per_subscriber": best["expected_cost_per_subscriber"],
            **test_metrics,
        })
        mlflow.set_tags({**experiment_tags, "run_type": "temporal_selected_model"})
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(feature_importance_path))
        mlflow.log_artifact(str(benchmark_path))
        mlflow.log_artifact(str(calibration_path))
        mlflow.log_artifact(str(ROOT / "src" / "feature_contract.py"))
    print(json.dumps(metrics, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
