# Model serving API

The optional FastAPI service serves predictions from the latest verified Spark MLlib model snapshot. It uses the same Spark 4.1.4 image as the training stack, loads the saved PipelineModel, and applies the calibration mapping and decision threshold selected during validation.

## Prerequisites

- Complete at least one successful training run from the dashboard. The verified snapshot must exist under `artifacts/last_successful/` and contain `model/`, `metrics.json`, and `calibration_standard.json`.
- Docker Compose v2.
- A private API key. Generate one with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Put the generated value in the ignored local `.env` file as `SERVING_API_KEY=your-generated-secret`. Never commit the key or send it in source control.

## Start and stop

Build the shared Spark image if needed, then start only the optional serving profile:

```powershell
docker compose build spark-master
docker compose --profile serving up -d model-api
docker compose logs -f model-api
```

The service listens on port 8000. Check liveness at `http://localhost:8000/health` and model readiness at `http://localhost:8000/ready` using the `X-API-Key` header. Interactive API documentation is available at `http://localhost:8000/docs`.

Stop the API without stopping HDFS or the Spark master:

```powershell
docker compose --profile serving stop model-api
```

The API uses local Spark inference (`local[2]`) in the same 4.1.4 image as training. It reads the host's mounted `artifacts/last_successful` snapshot; it does not retrain or modify model artifacts. Restart the API after a new successful training run to load the newly published snapshot.

## API contract

The readiness, metadata and prediction endpoints require the `X-API-Key` header. If `SERVING_API_KEY` is unset, these endpoints are disabled. Only the lightweight liveness endpoint is public; readiness can initialize Spark and load the model, so it is authenticated as well.

- `GET /health`: unauthenticated process liveness.
- `GET /ready`: authenticated model snapshot load/readiness check.
- `GET /metadata`: authenticated model, feature cutoff, calibration method and threshold.
- `POST /predict`: one subscriber prediction.
- `POST /predict/batch`: 1 to 1000 predictions in one request.

The request contains a `features` object with exactly the 20 engineered model inputs from `src/feature_contract.py`. Values must be finite numbers. The service rejects missing or unexpected feature names rather than silently filling or dropping inputs. The API does not derive these features from raw transaction events; callers must use the same cutoff-aware feature engineering contract as training.

Example request shape (replace every placeholder with a numeric feature value):

```json
{
  "subscriber_id": "optional-subscriber-reference",
  "features": {
    "transaction_count": 12,
    "lifetime_amount_paid": 1200,
    "avg_amount_paid": 100,
    "avg_plan_price": 99,
    "avg_plan_days": 30,
    "auto_renew_rate": 0.8,
    "cancel_rate": 0.1,
    "days_since_last_transaction": 5,
    "transactions_last_30d": 2,
    "transactions_last_90d": 5,
    "transactions_last_180d": 9,
    "amount_last_90d": 300,
    "last_payment_method": 1,
    "last_auto_renew": 1,
    "last_cancel": 0,
    "city": 1,
    "bd": 25,
    "registered_via": 7,
    "gender_code": 1,
    "registration_days": 900
  }
}
```

The example uses numeric placeholders to illustrate the payload shape; supply the actual engineered values for the subscriber. All 20 values must be numbers.

A successful prediction returns raw and calibrated churn probabilities, the saved validation-selected decision threshold, binary prediction, risk band, and the optional subscriber reference. Calibration is applied before the threshold decision, matching the training workflow.

## Security and operations

- Do not expose port 8000 to the public internet. Restrict inbound access with the host firewall to trusted clients on the private network.
- Keep `.env` private and rotate the API key if it is disclosed.
- Use HTTPS and a trusted reverse proxy before allowing traffic beyond a controlled LAN. The Compose service itself provides API-key authentication, not TLS termination.
- Batch size is capped at 1000 rows to bound Spark work per request.
- The endpoint expects already-engineered features; it is not a raw event ingestion API.
- The service uses a local Spark driver and has a 2 GB container memory limit. Increase resources deliberately if the model or concurrent request volume requires it.
- Prediction artifacts and the model snapshot remain on the host under `artifacts/`; back them up and keep the snapshot available while the API is running.

## Tests

```powershell
python -m pytest -q tests/test_model_serving.py
```

The tests cover feature-contract validation, probability calibration, threshold application, API-key enforcement, liveness/readiness and single/batch request handling. The unit tests use a fake predictor and do not require a trained model or Spark cluster.

For an end-to-end Spark load/transform smoke test inside the project's Spark image, run:

```powershell
docker run --rm -e SPARK_LOCAL_IP=127.0.0.1 -v "${PWD}:/opt/project" -w /opt/project ecommerce-churn-spark:4.1.4 python3 scripts/smoke_test_model_serving.py
```

This fits a tiny synthetic PipelineModel, saves it to a temporary directory, reloads it through the serving class, and checks a calibrated prediction. It does not use the KKBox dataset or alter your saved model artifacts.
