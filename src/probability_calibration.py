from __future__ import annotations

from math import exp, isfinite, log


EPSILON = 1e-6


def _validated_data(labels, probabilities):
    labels, probabilities = list(labels), [float(value) for value in probabilities]
    if not labels or len(labels) != len(probabilities):
        raise ValueError("Labels and probabilities must be non-empty and have equal lengths.")
    if any(label not in (0, 1, False, True) for label in labels):
        raise ValueError("Labels must contain only binary values 0 and 1.")
    if any(not isfinite(value) or not 0 <= value <= 1 for value in probabilities):
        raise ValueError("Probabilities must be finite values between 0 and 1.")
    if len(set(int(label) for label in labels)) != 2:
        raise ValueError("Calibration fitting and evaluation require both label classes.")
    return [int(label) for label in labels], probabilities


def _logit(probability):
    clipped = min(1 - EPSILON, max(EPSILON, probability))
    return log(clipped / (1 - clipped))


def _sigmoid(value):
    if value >= 0:
        return 1 / (1 + exp(-min(value, 700)))
    exp_value = exp(max(value, -700))
    return exp_value / (1 + exp_value)


def fit_calibrator(labels, probabilities, method):
    """Fit identity, Platt-logistic, or isotonic calibration on a calibration-fit sample."""
    labels, probabilities = _validated_data(labels, probabilities)
    method = str(method).strip().lower()
    if method == "identity":
        return {"method": method}
    if method == "platt":
        features = [_logit(value) for value in probabilities]
        intercept, slope = 0.0, 1.0
        for _ in range(100):
            gradient_intercept = gradient_slope = 0.0
            h_ii = h_is = h_ss = 0.0
            for label, feature in zip(labels, features):
                prediction = _sigmoid(intercept + slope * feature)
                weight = max(prediction * (1 - prediction), 1e-9)
                residual = prediction - label
                gradient_intercept += residual
                gradient_slope += residual * feature
                h_ii += weight
                h_is += weight * feature
                h_ss += weight * feature * feature
            gradient_intercept += 1e-6 * intercept
            gradient_slope += 1e-6 * slope
            h_ii += 1e-6
            h_ss += 1e-6
            determinant = h_ii * h_ss - h_is * h_is
            if determinant <= 1e-16:
                raise ValueError("Platt calibration could not estimate a stable logistic fit.")
            delta_intercept = (h_ss * gradient_intercept - h_is * gradient_slope) / determinant
            delta_slope = (h_ii * gradient_slope - h_is * gradient_intercept) / determinant
            intercept -= delta_intercept
            slope -= delta_slope
            if max(abs(delta_intercept), abs(delta_slope)) < 1e-8:
                break
        if not isfinite(intercept) or not isfinite(slope):
            raise ValueError("Platt calibration produced non-finite parameters.")
        return {"method": method, "intercept": intercept, "slope": slope}
    if method == "isotonic":
        ordered = sorted(zip(probabilities, labels), key=lambda item: item[0])
        grouped = []
        for probability, label in ordered:
            if grouped and grouped[-1]["score"] == probability:
                grouped[-1]["sum"] += label
                grouped[-1]["count"] += 1
            else:
                grouped.append({"score": probability, "sum": label, "count": 1})
        blocks = []
        for item in grouped:
            blocks.append({"upper": item["score"], "sum": item["sum"], "count": item["count"]})
            while len(blocks) > 1:
                previous, current = blocks[-2], blocks[-1]
                if previous["sum"] / previous["count"] <= current["sum"] / current["count"]:
                    break
                blocks[-2:] = [{
                    "upper": current["upper"],
                    "sum": previous["sum"] + current["sum"],
                    "count": previous["count"] + current["count"],
                }]
        return {
            "method": method,
            "upper_bounds": [block["upper"] for block in blocks],
            "values": [block["sum"] / block["count"] for block in blocks],
        }
    raise ValueError("Calibration method must be identity, platt or isotonic.")


def apply_calibrator(calibrator, probabilities):
    """Apply a fitted calibration mapping to one probability or an iterable."""
    method = calibrator.get("method")

    def transform(value):
        value = float(value)
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Probabilities must be finite values between 0 and 1.")
        if method == "identity":
            return value
        if method == "platt":
            return _sigmoid(calibrator["intercept"] + calibrator["slope"] * _logit(value))
        if method == "isotonic":
            for upper, calibrated in zip(calibrator["upper_bounds"], calibrator["values"]):
                if value <= upper:
                    return calibrated
            return calibrator["values"][-1]
        raise ValueError("Unknown calibration method.")

    if isinstance(probabilities, (int, float)):
        return transform(probabilities)
    return [transform(value) for value in probabilities]


def evaluate_calibration(labels, probabilities, bin_count=10):
    """Return Brier score, equal-width expected calibration error and reliability bins."""
    labels, probabilities = _validated_data(labels, probabilities)
    if not isinstance(bin_count, int) or bin_count < 2 or bin_count > 100:
        raise ValueError("bin_count must be an integer between 2 and 100.")
    total = len(labels)
    brier = sum((score - label) ** 2 for label, score in zip(labels, probabilities)) / total
    bins = []
    ece = 0.0
    for index in range(bin_count):
        lower, upper = index / bin_count, (index + 1) / bin_count
        members = [
            (label, score) for label, score in zip(labels, probabilities)
            if lower <= score < upper or (index == bin_count - 1 and score == 1)
        ]
        if not members:
            continue
        confidence = sum(score for _, score in members) / len(members)
        observed = sum(label for label, _ in members) / len(members)
        ece += len(members) / total * abs(confidence - observed)
        bins.append({
            "bin_lower": lower,
            "bin_upper": upper,
            "count": len(members),
            "mean_predicted_probability": confidence,
            "observed_churn_rate": observed,
        })
    return {"brier_score": brier, "expected_calibration_error": ece, "reliability_bins": bins}


def select_calibrator(fit_labels, fit_probabilities, selection_labels, selection_probabilities,
                      methods=("identity", "platt", "isotonic")):
    """Fit on one sample and select by Brier score on a separate calibration sample."""
    fit_labels, fit_probabilities = _validated_data(fit_labels, fit_probabilities)
    selection_labels, selection_probabilities = _validated_data(selection_labels, selection_probabilities)
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Calibration methods must be non-empty and unique.")
    candidates, fitted = [], {}
    for method in methods:
        calibrator = fit_calibrator(fit_labels, fit_probabilities, method)
        calibrated = apply_calibrator(calibrator, selection_probabilities)
        evaluation = evaluate_calibration(selection_labels, calibrated)
        fitted[method] = calibrator
        candidates.append({
            "method": method,
            "selection_brier_score": evaluation["brier_score"],
            "selection_expected_calibration_error": evaluation["expected_calibration_error"],
        })
    candidates.sort(key=lambda row: (row["selection_brier_score"], row["method"] != "identity", row["method"]))
    selected_method = candidates[0]["method"]
    return {
        "selected_method": selected_method,
        "calibrator": fitted[selected_method],
        "candidates": candidates,
        "fit_rows": len(fit_labels),
        "selection_rows": len(selection_labels),
        "selection_metric": "brier_score",
    }
