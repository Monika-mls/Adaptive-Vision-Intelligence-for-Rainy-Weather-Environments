
"""Phase II evidence-based adaptive restoration policies."""

import math


CLASSES = (
    "No Rain",
    "Light",
    "Medium",
    "Heavy",
)

TEMPERATURE = 1.333521432163324

THRESHOLDS = (
    0.87,
    1.01,
    1.01,
    1.01,
)

MINIMUM_MARGIN = 0.05


BALANCED_MAPPING = {
    "No Rain": "bypass",
    "Light": "prenet",
    "Medium": "swal",
    "Heavy": "swal",
}

PERFORMANCE_MAPPING = {
    "No Rain": "bypass",
    "Light": "swal",
    "Medium": "swal",
    "Heavy": "swal",
}

ORIGINAL_MAPPING = {
    "No Rain": "bypass",
    "Light": "prenet",
    "Medium": "swal",
    "Heavy": "restormer",
}

VALID_MODELS = (
    "bypass",
    "prenet",
    "swal",
    "restormer",
)

VALID_POLICIES = (
    "balanced",
    "performance",
    "assisted",
    "original",
    "manual",
)


def validate_probabilities(probabilities):

    values = tuple(
        float(value)
        for value in probabilities
    )

    if len(values) != 4:

        raise ValueError(
            "Expected four severity probabilities."
        )

    if any(
        not math.isfinite(value)
        or value < 0
        or value > 1
        for value in values
    ):

        raise ValueError(
            "Invalid severity probabilities."
        )

    if not math.isclose(
        sum(values),
        1.0,
        rel_tol=1e-5,
        abs_tol=1e-6,
    ):

        raise ValueError(
            "Probabilities must sum to one."
        )

    return values


def calibrate_probabilities(
    probabilities,
    temperature=TEMPERATURE,
):

    probabilities = validate_probabilities(
        probabilities
    )

    if (
        not math.isfinite(temperature)
        or temperature <= 0
    ):

        raise ValueError(
            "Temperature must be positive."
        )

    # Equivalent to temperature-scaled softmax
    # when the input contains softmax probabilities.

    log_scores = [
        math.log(value) / temperature
        if value > 0
        else float("-inf")

        for value in probabilities
    ]

    maximum = max(log_scores)

    scores = [
        math.exp(value - maximum)
        for value in log_scores
    ]

    total = sum(scores)

    return tuple(
        value / total
        for value in scores
    )


def select_restoration_policy(
    probabilities,
    policy="original",
    manual_model=None,
):

    if policy not in VALID_POLICIES:

        raise ValueError(
            f"Unknown policy: {policy}"
        )

    raw = validate_probabilities(
        probabilities
    )

    calibrated = calibrate_probabilities(raw)

    ordered = sorted(
        range(4),
        key=lambda index: (
            -calibrated[index],
            index,
        ),
    )

    predicted_index = ordered[0]

    severity = CLASSES[predicted_index]

    confidence = calibrated[predicted_index]

    margin = (
        confidence
        - calibrated[ordered[1]]
    )

    threshold = THRESHOLDS[
        predicted_index
    ]

    strict_acceptance = (
        confidence >= threshold
        and margin >= MINIMUM_MARGIN
    )

    if policy == "manual":

        if manual_model not in VALID_MODELS:

            raise ValueError(
                "Manual mode requires a valid model."
            )

        model = manual_model

        status = "manual_selected"

        reason = "user_selected_model"

    elif policy == "assisted":

        if strict_acceptance:

            model = ORIGINAL_MAPPING[severity]

            status = "accepted"

            reason = "strict_confidence_gate_passed"

        else:

            model = None

            status = "manual_required"

            reason = "strict_confidence_gate_blocked"

    else:

        mappings = {
            "balanced": BALANCED_MAPPING,
            "performance": PERFORMANCE_MAPPING,
            "original": ORIGINAL_MAPPING,
        }

        model = mappings[policy][severity]

        status = "automatic_selected"

        reason = f"{policy}_severity_mapping"

    return {

        "policy": policy,

        "status": status,

        "selected_model": model,

        "predicted_severity": severity,

        "raw_probabilities": dict(
            zip(CLASSES, raw)
        ),

        "calibrated_probabilities": dict(
            zip(CLASSES, calibrated)
        ),

        "confidence": confidence,

        "confidence_margin": margin,

        "strict_threshold": threshold,

        "strict_gate_passed": strict_acceptance,

        "low_confidence_warning": (
            not strict_acceptance
        ),

        "rain_probability": (
            sum(calibrated[1:])
        ),

        "temperature": TEMPERATURE,

        "reason": reason,

        "independent_test_validated": False,
    }
