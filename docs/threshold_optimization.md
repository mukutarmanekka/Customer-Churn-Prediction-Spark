# Decision threshold optimization

The training workflows choose a classification threshold after selecting the best model by validation PR-AUC. Threshold selection uses only validation labels and probabilities. The held-out test partition is not read until the threshold has been fixed.

## Strategies

Configure the strategy in the Streamlit sidebar before starting a training run:

| Strategy | Selection rule |
|---|---|
| `f1` | Select the threshold with the highest validation F1. |
| `min_precision` | Keep thresholds meeting the configured precision floor, then choose the one with the highest recall. |
| `min_recall` | Keep thresholds meeting the configured recall floor, then choose the one with the highest precision. |
| `min_cost` | Minimize weighted false-positive and false-negative cost per validation subscriber. |

Ties are resolved deterministically using the secondary metric and then the threshold. The default candidate grid covers 0.00, 0.05 through 0.99, and 1.00.

A precision or recall constraint that no candidate threshold can satisfy causes the training run to fail with a clear error. It does not silently fall back to another strategy.

## Cost configuration

The cost strategy uses:

`expected cost per subscriber = (FP cost × FP + FN cost × FN) / validation rows`

False-positive and false-negative costs are relative weights, not currency amounts. The default weights are both 1.0, which treats the two error types equally. Set them based on the retention campaign's actual economics and capacity; do not interpret the defaults as measured business costs.

## Reproducible configuration

The Spark training scripts also accept these environment variables:

| Variable | Default | Purpose |
|---|---:|---|
| `DECISION_THRESHOLD_STRATEGY` | `f1` | `f1`, `min_precision`, `min_recall`, or `min_cost` |
| `MIN_PRECISION_TARGET` | `0.65` | Precision floor when using `min_precision` |
| `MIN_RECALL_TARGET` | `0.90` | Recall floor when using `min_recall` |
| `FALSE_POSITIVE_COST` | `1.0` | Relative false-positive cost |
| `FALSE_NEGATIVE_COST` | `1.0` | Relative false-negative cost |

Both the standard February-cohort workflow and the February-to-March temporal workflow use the same selector. The selected strategy, constraints, threshold, validation curve and selected validation metrics are written to the metrics JSON and logged to MLflow.

The Results tab plots validation precision, recall and F1 across the candidate thresholds. Test metrics remain a final evaluation only; they must not be used to change the threshold.
