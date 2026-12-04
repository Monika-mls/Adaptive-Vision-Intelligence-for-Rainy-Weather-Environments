"""Severity-specific evaluation metrics for Phase II."""

import torch

from vision.severity_phase2.metrics import calculate_metrics


def calculate_ordinal_metrics(matrix):

    matrix = torch.as_tensor(matrix).cpu()

    # Reuse our existing confusion matrix validation.

    standard = calculate_metrics(matrix)

    matrix = matrix.long()

    total = standard["total_images"]

    indices = torch.arange(4)

    # Rows represent actual classes.
    # Columns represent predicted classes.

    distances = (
        indices.unsqueeze(1)
        - indices.unsqueeze(0)
    ).abs()

    absolute_error = int(
        (matrix * distances).sum().item()
    )

    severe_errors = int(
        matrix[distances >= 2].sum().item()
    )

    adjacent_errors = int(
        matrix[distances == 1].sum().item()
    )

    heavy_total = int(
        matrix[3].sum().item()
    )

    heavy_underestimated = int(
        matrix[3, :3].sum().item()
    )

    heavy_to_light_or_clean = int(
        matrix[3, :2].sum().item()
    )

    rainy_total = int(
        matrix[1:, :].sum().item()
    )

    rainy_to_clean = int(
        matrix[1:, 0].sum().item()
    )

    # Column index smaller than row index
    # means the model underestimated severity.

    underestimation_count = int(
        torch.tril(matrix, diagonal=-1)
        .sum()
        .item()
    )

    overestimation_count = int(
        torch.triu(matrix, diagonal=1)
        .sum()
        .item()
    )

    return {

        "mean_absolute_severity_error":
            absolute_error / total,

        "severe_misclassification_count":
            severe_errors,

        "severe_misclassification_rate":
            severe_errors / total,

        "adjacent_misclassification_count":
            adjacent_errors,

        "adjacent_misclassification_rate":
            adjacent_errors / total,

        "heavy_underestimation_count":
            heavy_underestimated,

        "heavy_underestimation_rate": (
            heavy_underestimated / heavy_total
            if heavy_total else None
        ),

        "heavy_to_light_or_clean_count":
            heavy_to_light_or_clean,

        "heavy_to_light_or_clean_rate": (
            heavy_to_light_or_clean / heavy_total
            if heavy_total else None
        ),

        "rainy_to_clean_count":
            rainy_to_clean,

        "rainy_to_clean_rate": (
            rainy_to_clean / rainy_total
            if rainy_total else None
        ),

        "underestimation_count":
            underestimation_count,

        "underestimation_rate":
            underestimation_count / total,

        "overestimation_count":
            overestimation_count,

        "overestimation_rate":
            overestimation_count / total,
    }