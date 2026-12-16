# Probability calibration

The selected Spark MLlib classifier produces churn scores, but a high-ranking model is not automatically a reliable probability estimator. This workflow compares raw probabilities with Platt scaling and isotonic regression.

## Method

For each training protocol:

1. Select the classifier by validation PR-AUC, as before.
2. Split the validation partition deterministically by subscriber hash into two disjoint halves.
3. Fit identity, Platt and isotonic mappings on the calibration-fit half.
4. Select the mapping with the lowest Brier score on the separate calibration-selection half. Identity is the tie-break preference.
5. Optimize the configured decision threshold on the calibrated probabilities from the calibration-selection half.
6. Apply the chosen calibrator and threshold to the held-out test partition once.

The test partition is not used to fit the calibrator, choose the calibration method or choose the decision threshold. The calibration report compares raw and calibrated test probabilities after all choices are fixed.

## Metrics

- **Brier score:** mean squared error between predicted probability and binary outcome. Lower is better.
- **Expected calibration error (ECE):** weighted absolute difference between mean predicted probability and observed churn rate across equal-width probability bins. Lower is better.
- **Reliability diagram:** plots observed churn rate against mean predicted probability. Perfect calibration lies on the diagonal.
- **PR-AUC / ROC-AUC:** continue to evaluate ranking quality; calibration does not guarantee these metrics improve.

Calibration metrics depend on sample size and binning. ECE is especially sensitive to the chosen bin count and should be interpreted alongside the Brier score and reliability diagram.

## Reports and model consumption

| Workflow | Report |
|---|---|
| Standard within-cohort | `artifacts/calibration_standard.json` |
| February-to-March temporal | `artifacts/calibration_temporal.json` |

The metrics JSON embeds the same calibration summary. MLflow logs the report as a selected-model artifact. The standard dashboard preserves the calibration report with its last successful run.

The saved Spark pipeline is the underlying uncalibrated classifier. Consumers loading that model must also load the selected calibrator parameters from the calibration report and apply the documented mapping to the raw churn probability. The dashboard's exported predictions already contain calibrated `churn_probability` values.

## Limitations

- Calibration fitting and method selection use halves of the available validation sample, so estimates may be noisy for small cohorts.
- The method is selected by validation Brier score, not by test performance.
- A calibration mapping learned on historical KKBox cohorts may not remain calibrated after population or time drift.
- Calibration improves probability interpretation only when test evidence supports it; the identity mapping can be selected when alternatives do not improve validation Brier score.
