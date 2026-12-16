from math import isfinite


DEFAULT_THRESHOLDS = (0.0,) + tuple(round(value / 100, 2) for value in range(5, 100, 1)) + (1.0,)


def evaluate_thresholds(labels, probabilities, thresholds=None, false_positive_cost=1.0,
                       false_negative_cost=1.0):
    """Calculate validation metrics for each candidate threshold."""
    labels = list(labels)
    probabilities = list(probabilities)
    if not labels or len(labels) != len(probabilities):
        raise ValueError("Labels and probabilities must be non-empty and have equal lengths.")
    if any(label not in (0, 1, False, True) for label in labels):
        raise ValueError("Labels must contain only binary values 0 and 1.")
    if any(not isfinite(float(score)) or not 0 <= float(score) <= 1 for score in probabilities):
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if not isfinite(float(false_positive_cost)) or false_positive_cost < 0:
        raise ValueError("False-positive cost must be a finite non-negative number.")
    if not isfinite(float(false_negative_cost)) or false_negative_cost < 0:
        raise ValueError("False-negative cost must be a finite non-negative number.")

    candidates = DEFAULT_THRESHOLDS if thresholds is None else tuple(float(x) for x in thresholds)
    if not candidates or any(not isfinite(x) or not 0 <= x <= 1 for x in candidates):
        raise ValueError("Thresholds must be non-empty finite values between 0 and 1.")

    rows = []
    total = len(labels)
    for threshold in sorted(set(candidates)):
        tp = sum(int(label) == 1 and float(score) >= threshold
                 for label, score in zip(labels, probabilities))
        fp = sum(int(label) == 0 and float(score) >= threshold
                 for label, score in zip(labels, probabilities))
        fn = sum(int(label) == 1 and float(score) < threshold
                 for label, score in zip(labels, probabilities))
        tn = total - tp - fp - fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        expected_cost = (false_positive_cost * fp + false_negative_cost * fn) / total
        rows.append({
            "threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "specificity": specificity, "expected_cost_per_subscriber": expected_cost,
        })
    return rows


def select_threshold(labels, probabilities, strategy="f1", min_precision=None, min_recall=None,
                     false_positive_cost=1.0, false_negative_cost=1.0, thresholds=None):
    """Select a decision threshold using validation labels and predicted probabilities only."""
    strategy = str(strategy).strip().lower()
    if strategy not in {"f1", "min_precision", "min_recall", "min_cost"}:
        raise ValueError("Strategy must be f1, min_precision, min_recall or min_cost.")
    if strategy == "min_precision":
        if min_precision is None or not 0 < float(min_precision) <= 1:
            raise ValueError("min_precision strategy requires a target in (0, 1].")
    if strategy == "min_recall":
        if min_recall is None or not 0 < float(min_recall) <= 1:
            raise ValueError("min_recall strategy requires a target in (0, 1].")

    rows = evaluate_thresholds(
        labels, probabilities, thresholds,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
    )
    if strategy == "f1":
        eligible = rows
        best = max(eligible, key=lambda row: (row["f1"], row["recall"], row["threshold"]))
    elif strategy == "min_precision":
        eligible = [row for row in rows if row["precision"] >= float(min_precision)]
        if not eligible:
            raise ValueError(f"No candidate threshold meets minimum precision {min_precision:.3f}.")
        best = max(eligible, key=lambda row: (row["recall"], row["f1"], row["threshold"]))
    elif strategy == "min_recall":
        eligible = [row for row in rows if row["recall"] >= float(min_recall)]
        if not eligible:
            raise ValueError(f"No candidate threshold meets minimum recall {min_recall:.3f}.")
        best = max(eligible, key=lambda row: (row["precision"], row["f1"], row["threshold"]))
    else:
        best = min(rows, key=lambda row: (
            row["expected_cost_per_subscriber"], -row["f1"], -row["threshold"]
        ))

    return {
        "strategy": strategy,
        "threshold": best["threshold"],
        "metrics": best,
        "threshold_curve": rows,
        "constraints": {
            "min_precision": min_precision if strategy == "min_precision" else None,
            "min_recall": min_recall if strategy == "min_recall" else None,
            "false_positive_cost": float(false_positive_cost),
            "false_negative_cost": float(false_negative_cost),
        },
    }
