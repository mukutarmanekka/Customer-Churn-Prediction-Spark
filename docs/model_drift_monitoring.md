# Model feature drift monitoring

The model-data monitor compares a new prediction batch against a bounded sample
of the training split. It reports Population Stability Index (PSI), missing-value
rates, numeric distribution summaries, predicted churn-rate changes and churn
probability changes.

## Training reference

A successful training run now writes `drift_reference` under the HDFS output
directory. It is a deterministic sample (50,000 rows by default) of **training
features only**, not validation or test rows. The dashboard copies it into
`artifacts/last_successful/drift_reference/` along with the model, metrics and
predictions. Set `DRIFT_REFERENCE_ROWS` to change the sample size.

## Compare a new batch

The batch CSV must contain the 20 model features listed in
`src/feature_contract.py`. It may also contain `churn_probability` and
`predicted_churn` for prediction-distribution monitoring.

```powershell
python -m src.model_drift --reference artifacts/last_successful/drift_reference --batch path/to/new_batch.csv --output artifacts/drift_report.json
```

The reference and batch can each be a CSV file or a directory containing Spark
`part-*.csv` files.

## Interpreting PSI

The report includes per-feature PSI. The commonly used screening heuristic is:
below 0.10 small shift, 0.10–0.25 moderate shift, above 0.25 large shift.
These are heuristics, not universal alert thresholds. Review missingness,
feature semantics, batch size and business context before taking action.
A distribution shift is not itself proof of model quality degradation.

## Tests

```powershell
python -m pytest -q
```
