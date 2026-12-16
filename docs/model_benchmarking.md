# Model benchmarking and performance reports

The standard and temporal Spark training workflows benchmark the same three candidate pipelines:

- Logistic Regression
- Random Forest
- Gradient-Boosted Trees

Each candidate is fitted on the same training partition for a given workflow. The report records:

- Validation PR-AUC and ROC-AUC.
- Validation precision, recall and F1 after applying the configured threshold-selection strategy.
- The selected validation threshold and whether the configured precision/recall constraint was feasible.
- Model fit time and validation scoring time.
- Training and validation row counts, feature count, split protocol, and report timestamp.

The candidate with the highest validation PR-AUC remains the selected model. The threshold strategy is applied independently to each candidate using validation labels and probabilities only. The held-out test partition is evaluated only for the selected model after model and threshold selection; it does not participate in candidate ranking.

## Reports

| Workflow | Report artifact | Evaluation design |
|---|---|---|
| Standard | `artifacts/benchmark_standard.json` | Deterministic 70/15/15 subscriber-hash split within the February 2017 cohort |
| Temporal | `artifacts/benchmark_temporal.json` | Train on February 2017; validate on half of the March 2017 cohort and test on the other half |

The standard report is preserved alongside the last successful dashboard snapshot. The temporal report is written by the separate temporal validation runner. MLflow candidate runs also record fit time, validation scoring time and validation metrics.

## Interpreting the results

- PR-AUC is the primary ranking metric because churn is the minority class.
- ROC-AUC provides a complementary ranking view.
- Precision, recall and F1 depend on the selected decision threshold; they are not threshold-independent ranking metrics.
- Fit and scoring times are measured with `time.perf_counter()` for that run. They vary with cluster size, hardware, cache state, executor availability and concurrent workload. Do not treat timing differences across different environments as controlled comparisons.
- Within-cohort and out-of-time validation use different cohorts and split designs. Compare them as separate evaluation settings, not as a controlled experiment.
- A precision/recall constraint that is infeasible for a candidate is recorded as such. If the highest-PR-AUC candidate cannot satisfy the selected constraint, the run stops rather than silently switching threshold strategies or selecting a different model.

No benchmark numbers are committed as static claims. The JSON reports are generated from actual pipeline runs.
