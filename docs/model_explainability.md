# Model explainability

The training workflows export model-native feature importance for the selected Spark MLlib classifier. This keeps explanations lightweight and avoids adding a separate SHAP dependency or another scoring pass over the full training set.

## Supported models

- **Random Forest and Gradient-Boosted Trees:** Spark's native featureImportances values.
- **Logistic Regression:** absolute standardized coefficients are used to rank features. The signed coefficient is retained as raw_score; positive and negative values indicate the direction of association in the fitted linear model.

All importance magnitudes are normalized to sum to 1. The dashboard shows the top features and their relative importance.

## Outputs

- feature_importance.json is saved beside the training metrics.
- The same explanation is embedded in metrics.json (or temporal_validation_metrics.json) for the Streamlit Results tab.
- The selected-model MLflow run logs the explanation JSON as an artifact.

## Interpretation

Feature importance describes how the fitted model uses the available features; it does not establish causation. Tree importance is not a signed effect, and correlated features can share or redistribute importance. Logistic coefficients are conditional on the other input features and are expressed on the standardized feature scale. Use the explanations to guide investigation, not as proof that changing a feature will change churn.
