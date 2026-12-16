"""Batch feature and prediction drift monitoring.

Reference data is a training-time sample containing the model's feature columns.
A monitored batch contains the same columns and may additionally include
churn_probability and predicted_churn.

PSI is computed from fixed reference quantile bins. The first and last bins are
open-ended, zero-frequency bins are smoothed, and missing values are reported
separately instead of being silently converted to zero.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.feature_contract import FEATURES, PREDICTION_COLUMN, PROBABILITY_COLUMN


def _finite_numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna()


def _reference_bins(values: pd.Series, bin_count: int) -> np.ndarray:
    """Create monotonic reference quantile edges, handling constant features."""
    quantiles = np.linspace(0, 1, bin_count + 1)
    edges = np.unique(np.quantile(values.to_numpy(dtype=float), quantiles))
    if len(edges) < 2:
        value = float(values.iloc[0])
        epsilon = max(abs(value) * 1e-6, 1e-6)
        edges = np.array([value - epsilon, value + epsilon], dtype=float)
    # Include all future values in the first/last bucket.
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def _distribution(values: pd.Series, edges: np.ndarray, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    counts, _ = np.histogram(values.to_numpy(dtype=float), bins=edges)
    if len(values) == 0:
        proportions = np.full(len(counts), 1.0 / max(len(counts), 1))
    else:
        proportions = counts / len(values)
    proportions = np.clip(proportions, epsilon, None)
    proportions = proportions / proportions.sum()
    return counts, proportions


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    *,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> dict:
    """Compare numeric distributions using reference-quantile PSI bins."""
    ref = _finite_numeric(reference)
    cur = _finite_numeric(current)
    if ref.empty:
        raise ValueError("Reference feature has no finite numeric values")
    if bins < 2:
        raise ValueError("bins must be at least 2")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    edges = _reference_bins(ref, bins)
    ref_counts, ref_share = _distribution(ref, edges, epsilon)
    cur_counts, cur_share = _distribution(cur, edges, epsilon)
    components = (cur_share - ref_share) * np.log(cur_share / ref_share)
    psi = float(np.sum(components))
    return {
        "psi": psi,
        "reference_counts": ref_counts.astype(int).tolist(),
        "current_counts": cur_counts.astype(int).tolist(),
        "reference_share": ref_share.tolist(),
        "current_share": cur_share.tolist(),
        "bin_edges": [float(x) if np.isfinite(x) else None for x in edges],
        "bins": int(len(ref_counts)),
    }


def _missing_rate(series: pd.Series) -> float:
    return float(series.isna().mean()) if len(series) else 0.0


def _feature_summary(reference: pd.Series, current: pd.Series) -> dict:
    ref = _finite_numeric(reference)
    cur = _finite_numeric(current)
    if ref.empty:
        raise ValueError("Reference feature has no finite numeric values")
    if cur.empty:
        return {
            "reference_mean": float(ref.mean()),
            "current_mean": None,
            "reference_std": float(ref.std(ddof=0)),
            "current_std": None,
            "reference_min": float(ref.min()),
            "current_min": None,
            "reference_median": float(ref.median()),
            "current_median": None,
            "reference_max": float(ref.max()),
            "current_max": None,
            "mean_shift": None,
        }
    return {
        "reference_mean": float(ref.mean()),
        "current_mean": float(cur.mean()),
        "reference_std": float(ref.std(ddof=0)),
        "current_std": float(cur.std(ddof=0)),
        "reference_min": float(ref.min()),
        "current_min": float(cur.min()),
        "reference_median": float(ref.median()),
        "current_median": float(cur.median()),
        "reference_max": float(ref.max()),
        "current_max": float(cur.max()),
        "mean_shift": float(cur.mean() - ref.mean()),
    }


def _categorical_distribution(series: pd.Series) -> dict[str, float]:
    if len(series) == 0:
        return {}
    values = series.astype("string").fillna("<MISSING>")
    shares = values.value_counts(normalize=True, dropna=False)
    return {str(key): float(value) for key, value in shares.items()}


def _prediction_summary(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    result = {"available": False}
    if PROBABILITY_COLUMN in reference.columns and PROBABILITY_COLUMN in current.columns:
        ref = _finite_numeric(reference[PROBABILITY_COLUMN])
        cur = _finite_numeric(current[PROBABILITY_COLUMN])
        result["available"] = True
        result["probability"] = {
            "reference_mean": float(ref.mean()) if len(ref) else None,
            "current_mean": float(cur.mean()) if len(cur) else None,
            "reference_std": float(ref.std(ddof=0)) if len(ref) else None,
            "current_std": float(cur.std(ddof=0)) if len(cur) else None,
            "reference_missing_rate": _missing_rate(reference[PROBABILITY_COLUMN]),
            "current_missing_rate": _missing_rate(current[PROBABILITY_COLUMN]),
        }
        if len(ref) and len(cur):
            result["probability"]["psi"] = population_stability_index(ref, cur)["psi"]

    if PREDICTION_COLUMN in reference.columns and PREDICTION_COLUMN in current.columns:
        ref = pd.to_numeric(reference[PREDICTION_COLUMN], errors="coerce")
        cur = pd.to_numeric(current[PREDICTION_COLUMN], errors="coerce")
        ref_rate = float(ref.mean()) if ref.notna().any() else None
        cur_rate = float(cur.mean()) if cur.notna().any() else None
        result["available"] = True
        result["predicted_churn_rate"] = {
            "reference": ref_rate,
            "current": cur_rate,
            "absolute_change": (
                float(cur_rate - ref_rate)
                if ref_rate is not None and cur_rate is not None else None
            ),
            "reference_missing_rate": _missing_rate(ref),
            "current_missing_rate": _missing_rate(cur),
        }
    return result


def compare_batches(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    features: Iterable[str] = FEATURES,
    bins: int = 10,
) -> dict:
    """Return a JSON-serializable drift report for one prediction batch."""
    feature_names = list(features)
    if reference.empty:
        raise ValueError("Reference dataset is empty")
    if current.empty:
        raise ValueError("Current batch is empty")
    missing_reference = sorted(set(feature_names) - set(reference.columns))
    missing_current = sorted(set(feature_names) - set(current.columns))
    if missing_reference:
        raise ValueError(f"Reference data is missing contract features: {missing_reference}")
    if missing_current:
        raise ValueError(f"Current batch is missing contract features: {missing_current}")
    feature_reports = {}
    for name in feature_names:
        ref = reference[name]
        cur = current[name]
        # All model inputs in the current contract are numeric.
        psi_report = population_stability_index(ref, cur, bins=bins)
        feature_reports[name] = {
            **psi_report,
            "reference_missing_rate": _missing_rate(ref),
            "current_missing_rate": _missing_rate(cur),
            "missing_rate_change": _missing_rate(cur) - _missing_rate(ref),
            "distribution": _feature_summary(ref, cur),
        }

    return {
        "report_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "features": feature_reports,
        "prediction_distribution": _prediction_summary(reference, current),
        "interpretation": {
            "psi": "Common heuristic: <0.10 small, 0.10-0.25 moderate, >0.25 large shift. Review context before acting.",
            "note": "PSI is a screening signal, not proof of model degradation or causal change.",
        },
    }


def _load_frame(path: Path) -> pd.DataFrame:
    if path.is_dir():
        files = sorted(path.glob("part-*.csv"))
        if not files:
            raise ValueError(f"No part-*.csv files found in directory: {path}")
        return pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a prediction batch with a training reference.")
    parser.add_argument("--reference", required=True, type=Path, help="CSV containing training feature values.")
    parser.add_argument("--batch", required=True, type=Path, help="CSV or directory containing new batch predictions.")
    parser.add_argument("--output", default=Path("artifacts/drift_report.json"), type=Path)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()

    report = compare_batches(_load_frame(args.reference), _load_frame(args.batch), bins=args.bins)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "reference_rows": report["reference_rows"],
        "current_rows": report["current_rows"],
        "features_monitored": len(report["features"]),
        "prediction_distribution_available": report["prediction_distribution"]["available"],
    }, indent=2))


if __name__ == "__main__":
    main()
