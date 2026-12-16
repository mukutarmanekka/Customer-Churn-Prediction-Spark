"""Container smoke test: fit a tiny Spark model, save/load it, and serve one prediction."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType

from src.feature_contract import FEATURES
from src.model_serving import ChurnModelService


def main():
    spark = (SparkSession.builder.appName("ChurnServingSmokeTest")
             .master("local[2]").config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    service = None
    try:
        schema = StructType(
            [StructField(name, DoubleType(), False) for name in FEATURES]
            + [StructField("label", IntegerType(), False)]
        )
        rows = [
            tuple(float((index + offset) % 11) for offset in range(len(FEATURES)))
            + (index % 2,)
            for index in range(80)
        ]
        training = spark.createDataFrame(rows, schema)
        pipeline = Pipeline(stages=[
            VectorAssembler(inputCols=FEATURES, outputCol="raw_features", handleInvalid="keep"),
            StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True),
            LogisticRegression(featuresCol="features", labelCol="label", maxIter=5),
        ])
        fitted = pipeline.fit(training)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fitted.write().save(str(root / "model"))
            (root / "metrics.json").write_text(json.dumps({
                "selected_model": "LogisticRegression",
                "validation_threshold": 0.5,
                "feature_cutoff": "2017-01-31",
                "created_at": "serving-smoke-test",
            }), encoding="utf-8")
            (root / "calibration_standard.json").write_text(json.dumps({
                "selected_method": "identity",
                "calibrator_parameters": {},
            }), encoding="utf-8")
            service = ChurnModelService(root)
            predictions = service.predict([{
                "subscriber_id": "smoke-test",
                "features": {name: 1.0 for name in FEATURES},
            }])
            assert len(predictions) == 1
            assert predictions[0]["subscriber_id"] == "smoke-test"
            assert 0 <= predictions[0]["churn_probability"] <= 1
            assert predictions[0]["predicted_churn"] in (0, 1)
            print("SPARK_MODEL_LOAD_AND_CALIBRATED_PREDICTION_PASSED")
            print(json.dumps(predictions[0], sort_keys=True))
    finally:
        if service is not None:
            service.close()
        else:
            spark.stop()


if __name__ == "__main__":
    main()
