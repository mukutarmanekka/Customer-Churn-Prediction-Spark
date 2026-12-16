"""Shared feature contract for KKBox churn training and monitoring."""
from __future__ import annotations

FEATURES = [
    "transaction_count",
    "lifetime_amount_paid",
    "avg_amount_paid",
    "avg_plan_price",
    "avg_plan_days",
    "auto_renew_rate",
    "cancel_rate",
    "days_since_last_transaction",
    "transactions_last_30d",
    "transactions_last_90d",
    "transactions_last_180d",
    "amount_last_90d",
    "last_payment_method",
    "last_auto_renew",
    "last_cancel",
    "city",
    "bd",
    "registered_via",
    "gender_code",
    "registration_days",
]
LABEL_COLUMN = "label"
PROBABILITY_COLUMN = "churn_probability"
PREDICTION_COLUMN = "predicted_churn"
