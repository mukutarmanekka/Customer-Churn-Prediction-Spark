import json, os, shutil
from pathlib import Path
from datetime import datetime, timezone
import time
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from src.feature_contract import FEATURES
from src.experiment_tracking import log_run
from src.feature_engineering import build_cohort_features
from src.model_explainability import extract_feature_importance
from src.threshold_optimization import select_threshold
from src.model_benchmarking import build_candidate_benchmark, build_benchmark_report
from src.probability_calibration import select_calibrator, apply_calibrator, evaluate_calibration

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("OUTPUT_DIR", str(ROOT / "artifacts")))
HDFS_MASTER_HOST = os.getenv("HDFS_MASTER_HOST", os.getenv("SPARK_DRIVER_HOST", "192.168.137.1")).strip()
HDFS_NAMENODE_URI = os.getenv("HDFS_NAMENODE_URI", f"hdfs://{HDFS_MASTER_HOST}:9000").rstrip("/")
LABELS = os.getenv("LABELS_PATH", f"{HDFS_NAMENODE_URI}/kkbox/input/train.csv")
TRANSACTIONS = os.getenv("TRANSACTIONS_PATH", f"{HDFS_NAMENODE_URI}/kkbox/input/transactions.csv")
MEMBERS = os.getenv("MEMBERS_PATH", f"{HDFS_NAMENODE_URI}/kkbox/input/members_v3.csv")
HDFS_OUTPUT_DIR = os.getenv("HDFS_OUTPUT_DIR", f"{HDFS_NAMENODE_URI}/kkbox/output")
CUTOFF = os.getenv("FEATURE_CUTOFF", "2017-01-31")

def clear(path):
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)

def main():
    executor_python = os.getenv("SPARK_PYSPARK_PYTHON", "python3.10")
    driver_python = os.getenv("SPARK_PYSPARK_DRIVER_PYTHON", "/usr/bin/python3")
    spark = (SparkSession.builder.appName("KKBoxCustomerChurnPrediction")
             .config("spark.driver.host", os.getenv("SPARK_DRIVER_HOST", "192.168.137.1"))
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
             .config("spark.cores.max", os.getenv("SPARK_CORES_MAX", "32"))
             .config("spark.executor.cores", "1")
             .config("spark.sql.shuffle.partitions", "48")
             .config("spark.sql.adaptive.enabled", "true")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    import mlflow
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", f"file:{OUT / 'mlruns'}")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "KKBox-Customer-Churn")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    experiment_tags = {
        "dataset": "KKBox WSDM 2018 Churn Prediction Challenge",
        "feature_cutoff": CUTOFF,
        "split_strategy": "deterministic_subscriber_hash_70_15_15_within_february_cohort",
        "feature_count": len(FEATURES),
        "git_commit": os.getenv("GIT_COMMIT", "unknown"),
    }

    data = build_cohort_features(spark, LABELS, TRANSACTIONS, MEMBERS, CUTOFF)
    # Stable hash split within the February cohort; use src.temporal_validation for a later-cohort holdout.
    data = data.withColumn("bucket", F.pmod(F.xxhash64("msno"), F.lit(100)))
    data = data.withColumn("split", F.when(F.col("bucket") < 70, "train")
                           .when(F.col("bucket") < 85, "validation").otherwise("test")).cache()

    counts = {r["split"]: r["count"] for r in data.groupBy("split").count().collect()}
    train = data.filter("split='train'")
    val = data.filter("split='validation'")
    test = data.filter("split='test'")
    class_counts = {int(r["label"]): r["count"] for r in train.groupBy("label").count().collect()}
    if len(class_counts) != 2 or not counts.get("validation") or not counts.get("test"):
        raise ValueError(f"Invalid split/class distribution: {counts}, {class_counts}")

    total = sum(class_counts.values())
    weights = {0: total / (2 * class_counts[0]), 1: total / (2 * class_counts[1])}
    train = train.withColumn("class_weight", F.when(F.col("label") == 1, F.lit(weights[1])).otherwise(F.lit(weights[0])))

    features = FEATURES
    assembler = VectorAssembler(inputCols=features, outputCol="raw_features", handleInvalid="keep")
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
    threshold_strategy = os.getenv("DECISION_THRESHOLD_STRATEGY", "f1").strip().lower()
    min_precision = float(os.getenv("MIN_PRECISION_TARGET", "0.65"))
    min_recall = float(os.getenv("MIN_RECALL_TARGET", "0.90"))
    false_positive_cost = float(os.getenv("FALSE_POSITIVE_COST", "1.0"))
    false_negative_cost = float(os.getenv("FALSE_NEGATIVE_COST", "1.0"))
    results, fitted, threshold_selections = [], {}, {}
    candidate_run_ids = {}
    for name, estimator in candidates:
        fit_started = time.perf_counter()
        model = Pipeline(stages=[assembler, scaler, estimator]).fit(train)
        fit_seconds = time.perf_counter() - fit_started

        scoring_started = time.perf_counter()
        validation_scores = (model.transform(val)
                             .withColumn("churn_probability", vector_to_array("probability")[1])
                             .cache())
        validation_pr_auc = pr.evaluate(validation_scores)
        validation_roc_auc = roc.evaluate(validation_scores)
        validation_rows = validation_scores.select("label", "churn_probability").collect()
        try:
            threshold_selection = select_threshold(
                [int(row.label) for row in validation_rows],
                [float(row.churn_probability) for row in validation_rows],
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
        estimator_params = {
            f"estimator_{param.name}": value
            for param, value in estimator.extractParamMap().items()
        }
        candidate_run_ids[name] = log_run(
            mlflow,
            run_name=name,
            params={
                **estimator_params,
                "feature_count": len(features),
                "training_rows": counts.get("train", 0),
                "validation_rows": counts.get("validation", 0),
                "feature_cutoff": CUTOFF,
                "decision_threshold_strategy": threshold_strategy,
            },
            metrics=validation_metrics,
            tags={**experiment_tags, "run_type": "candidate", "model": name},
        )
        results.append(benchmark_row)
        fitted[name] = model
        threshold_selections[name] = threshold_selection

    benchmark_report = build_benchmark_report(
        "within_cohort",
        "Deterministic subscriber hash split: 70% train, 15% validation, 15% test within February 2017 cohort.",
        counts.get("train", 0),
        counts.get("validation", 0),
        len(features),
        threshold_strategy,
        results,
    )
    winner = benchmark_report["selected_model_by_validation_pr_auc"]
    model = fitted[winner]
    calibration_fit = val.filter(F.pmod(F.xxhash64("msno"), F.lit(2)) == 0)
    calibration_selection = val.filter(F.pmod(F.xxhash64("msno"), F.lit(2)) == 1)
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
    threshold = threshold_selection["threshold"]
    validation_calibration = evaluate_calibration(
        [int(row.label) for row in calibrated_selection_rows],
        [float(row.churn_probability) for row in calibrated_selection_rows],
    )
    feature_importance = extract_feature_importance(model, features)

    scored = (model.transform(test)
              .withColumn("raw_churn_probability", vector_to_array("probability")[1])
              .withColumn("churn_probability", calibration_udf(F.col("raw_churn_probability"))))
    predictions = scored.withColumn("predicted_churn", (F.col("churn_probability") >= threshold).cast("int"))
    predictions = predictions.withColumn("churn_risk",
        F.when(F.col("churn_probability") >= 0.70, "High")
         .when(F.col("churn_probability") >= 0.35, "Medium").otherwise("Low"))

    matrix = {(int(r.label), int(r.predicted_churn)): r["count"]
              for r in predictions.groupBy("label", "predicted_churn").count().collect()}
    tn, fp, fn, tp = matrix.get((0, 0), 0), matrix.get((0, 1), 0), matrix.get((1, 0), 0), matrix.get((1, 1), 0)
    n = predictions.count()
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0
    test_calibration_rows = scored.select(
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
    metrics = {
        "dataset": "KKBox WSDM 2018 Churn Prediction Challenge",
        "objective": f"Predict subscriber churn using subscription and member history available through {CUTOFF}",
        "label_definition": "Official is_churn target supplied by the competition",
        "feature_cutoff": CUTOFF,
        "training_rows": counts.get("train", 0), "validation_rows": counts.get("validation", 0),
        "test_rows": n, "label_distribution": {str(k): int(v) for k, v in class_counts.items()},
        "churn_rate": data.agg(F.avg("label")).first()[0],
        "validation_model_comparison": results, "model_benchmark": benchmark_report, "selected_model": winner,
        "validation_threshold": threshold, "validation_threshold_strategy": threshold_strategy,
        "validation_threshold_constraints": threshold_selection["constraints"],
        "validation_threshold_metrics": best, "threshold_curve": threshold_selection["threshold_curve"],
        "probability_calibration": calibration_report,
        "test_pr_auc": pr.evaluate(scored), "test_roc_auc": roc.evaluate(scored),
        "test_precision": precision, "test_recall": recall,
        "test_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
        "test_specificity": specificity, "test_balanced_accuracy": (recall + specificity) / 2,
        "test_accuracy": (tn + tp) / n,
        "test_confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "features": features, "feature_importance": feature_importance,
        "created_at": datetime.now(timezone.utc).isoformat()
    }
    OUT.mkdir(parents=True, exist_ok=True)
    metrics_path = OUT / "metrics.json"
    feature_importance_path = OUT / "feature_importance.json"
    benchmark_path = OUT / "benchmark_standard.json"
    calibration_path = OUT / "calibration_standard.json"
    calibration_path.write_text(json.dumps(calibration_report, indent=2), encoding="utf-8")
    benchmark_path.write_text(json.dumps(benchmark_report, indent=2), encoding="utf-8")
    feature_importance_path.write_text(json.dumps(feature_importance, indent=2), encoding="utf-8")
    final_metrics = {
        "validation_threshold": threshold,
        "validation_f1": best["f1"],
        "validation_expected_cost_per_subscriber": best["expected_cost_per_subscriber"],
        "test_pr_auc": metrics["test_pr_auc"],
        "test_roc_auc": metrics["test_roc_auc"],
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": metrics["test_f1"],
        "test_accuracy": metrics["test_accuracy"],
        "test_brier_score": test_calibrated_calibration["brier_score"],
        "test_expected_calibration_error": test_calibrated_calibration["expected_calibration_error"],
    }
    with mlflow.start_run(run_name=f"selected-{winner}") as final_run:
        mlflow.log_params({
            "selected_model": winner,
            "decision_threshold": threshold,
            "decision_threshold_strategy": threshold_strategy,
            "probability_calibration_method": calibration_selection_report["selected_method"],
            "false_positive_cost": false_positive_cost,
            "false_negative_cost": false_negative_cost,
            "min_precision_target": min_precision if threshold_strategy == "min_precision" else "not_used",
            "min_recall_target": min_recall if threshold_strategy == "min_recall" else "not_used",
            "feature_count": len(features),
            "training_rows": counts.get("train", 0),
            "validation_rows": counts.get("validation", 0),
            "test_rows": n,
            "feature_cutoff": CUTOFF,
        })
        mlflow.log_metrics(final_metrics)
        mlflow.set_tags({
            **experiment_tags,
            "run_type": "selected_model_evaluation",
            "selected_model": winner,
            "candidate_run_ids": json.dumps(candidate_run_ids, sort_keys=True),
        })
        metrics["experiment_tracking"] = {
            "experiment_name": experiment_name,
            "tracking_uri": tracking_uri,
            "candidate_run_ids": candidate_run_ids,
            "selected_run_id": final_run.info.run_id,
        }
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(metrics_path))
        mlflow.log_artifact(str(feature_importance_path))
        mlflow.log_artifact(str(benchmark_path))
        mlflow.log_artifact(str(calibration_path))
        mlflow.log_artifact(str(ROOT / "src" / "feature_contract.py"))
    hdfs_root = HDFS_OUTPUT_DIR.rstrip("/")
    hdfs_predictions = hdfs_root + "/predictions"
    hdfs_model = hdfs_root + "/model"
    predictions.select("msno", "churn_probability", "predicted_churn", "churn_risk",
                       "transaction_count", "days_since_last_transaction", "auto_renew_rate",
                       "cancel_rate", "city", "registered_via", "label").coalesce(1).write.mode("overwrite").option("header", True).csv(hdfs_predictions)
    model.write().overwrite().save(hdfs_model)
    # Keep a bounded, deterministic feature sample for future batch drift comparisons.
    # The reference is derived only from the training split, never validation/test rows.
    reference_size = min(int(os.getenv("DRIFT_REFERENCE_ROWS", "50000")), counts.get("train", 0))
    reference = (train.select(*features)
                 .orderBy(F.xxhash64(*features))
                 .limit(reference_size))
    reference.coalesce(1).write.mode("overwrite").option("header", True).csv(
        hdfs_root + "/drift_reference")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    spark.stop()

if __name__ == "__main__":
    main()
