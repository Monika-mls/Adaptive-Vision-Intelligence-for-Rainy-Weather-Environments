"""Ordinal-aware loss for ordered rain severity."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalSeverityLoss(nn.Module):

    def __init__(self, ordinal_weight=0.5):

        super().__init__()

        if (
            not math.isfinite(ordinal_weight)
            or ordinal_weight < 0
        ):

            raise ValueError(
                "Ordinal weight must be finite "
                "and non-negative."
            )

        self.ordinal_weight = float(
            ordinal_weight
        )

    def components(self, logits, labels):

        if logits.ndim != 2 or logits.shape[1] != 4:

            raise ValueError(
                "Expected logits of shape [batch, 4]."
            )

        if labels.ndim != 1 or len(labels) != len(logits):

            raise ValueError(
                "Invalid label dimensions."
            )

        if len(labels) == 0:
            raise ValueError("Empty batch.")

        if labels.dtype != torch.long:
            raise ValueError("Expected integer labels.")

        if (labels < 0).any() or (labels >= 4).any():
            raise ValueError("Invalid severity label.")

        if not torch.isfinite(logits).all():
            raise ValueError("Invalid logits.")

        cross_entropy = F.cross_entropy(
            logits,
            labels,
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        class_indices = torch.arange(
            4,
            device=logits.device,
            dtype=logits.dtype,
        )

        distances = (
            class_indices.unsqueeze(0)
            - labels.unsqueeze(1)
        ).abs()

        squared_penalties = (
            distances.square() / 9.0
        )

        ordinal_penalty = (
            probabilities * squared_penalties
        ).sum(dim=1).mean()

        total_loss = (
            cross_entropy
            + self.ordinal_weight * ordinal_penalty
        )

        return {
            "cross_entropy": cross_entropy,
            "ordinal_penalty": ordinal_penalty,
            "total_loss": total_loss,
        }

    def forward(self, logits, labels):

        return self.components(
            logits,
            labels,
        )["total_loss"]