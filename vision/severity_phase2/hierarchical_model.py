
"""Hierarchical rain severity classification for Phase II."""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


FEATURE_DIM = 576
NUM_CLASSES = 4


def joint_probabilities(rain_logits, severity_logits):

    if rain_logits.ndim != 2 or rain_logits.shape[1] != 2:
        raise ValueError("Expected rain logits [N, 2].")

    if (
        severity_logits.ndim != 2
        or severity_logits.shape[1] != 3
    ):
        raise ValueError("Expected severity logits [N, 3].")

    if len(rain_logits) != len(severity_logits):
        raise ValueError("Batch sizes differ.")

    if not (
        torch.isfinite(rain_logits).all()
        and torch.isfinite(severity_logits).all()
    ):
        raise ValueError("Non-finite logits.")

    rain_probabilities = torch.softmax(
        rain_logits,
        dim=1,
    )

    severity_probabilities = torch.softmax(
        severity_logits,
        dim=1,
    )

    no_rain = rain_probabilities[:, 0:1]

    rainy_classes = (
        rain_probabilities[:, 1:2]
        * severity_probabilities
    )

    return torch.cat(
        [no_rain, rainy_classes],
        dim=1,
    )


def joint_log_probabilities(rain_logits, severity_logits):

    rain_log = F.log_softmax(
        rain_logits,
        dim=1,
    )

    severity_log = F.log_softmax(
        severity_logits,
        dim=1,
    )

    return torch.cat(
        [
            rain_log[:, 0:1],

            rain_log[:, 1:2] + severity_log,
        ],
        dim=1,
    )


def hierarchical_loss(
    rain_logits,
    severity_logits,
    labels,
):

    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("Invalid label dimensions.")

    if labels.dtype != torch.long:
        raise ValueError("Labels must be torch.long.")

    if len(labels) != len(rain_logits):
        raise ValueError("Label count mismatch.")

    if len(labels) != len(severity_logits):
        raise ValueError("Severity output count mismatch.")

    if (labels < 0).any() or (labels >= 4).any():
        raise ValueError("Invalid severity labels.")

    rainy_mask = labels > 0

    binary_labels = rainy_mask.long()

    rain_loss = F.cross_entropy(
        rain_logits,
        binary_labels,
    )

    rainy_count = int(
        rainy_mask.sum().item()
    )

    if rainy_count > 0:

        intensity_labels = (
            labels[rainy_mask] - 1
        )

        severity_loss = F.cross_entropy(
            severity_logits[rainy_mask],
            intensity_labels,
        )

    else:

        # Maintain a valid computation graph.
        # Clean images do not supervise intensity.

        severity_loss = (
            severity_logits.sum() * 0.0
        )

    rainy_fraction = (
        rainy_count / len(labels)
    )

    total_loss = (
        rain_loss
        + rainy_fraction * severity_loss
    )

    return {
        "total_loss": total_loss,
        "rain_loss": rain_loss,
        "severity_loss": severity_loss,
        "rainy_count": rainy_count,
    }


def make_head(source_classifier, output_classes):

    head = copy.deepcopy(
        source_classifier
    )

    if not isinstance(head[-1], nn.Linear):
        raise TypeError(
            "Expected final classifier layer to be Linear."
        )

    if head[-1].out_features != 4:
        raise ValueError(
            "Expected original four-class classifier."
        )

    input_features = (
        head[-1].in_features
    )

    head[-1] = nn.Linear(
        input_features,
        output_classes,
    )

    # MobileNet-style output initialization.

    nn.init.normal_(
        head[-1].weight,
        mean=0.0,
        std=0.01,
    )

    nn.init.zeros_(
        head[-1].bias
    )

    for parameter in head.parameters():

        parameter.requires_grad_(True)

    return head


class HierarchicalHead(nn.Module):

    def __init__(self, source_classifier):

        super().__init__()

        self.rain_head = make_head(
            source_classifier,
            output_classes=2,
        )

        self.severity_head = make_head(
            source_classifier,
            output_classes=3,
        )

    def forward(self, features):

        if (
            features.ndim != 2
            or features.shape[1] != FEATURE_DIM
        ):

            raise ValueError(
                "Expected features of shape [N, 576]."
            )

        rain_logits = self.rain_head(
            features
        )

        severity_logits = self.severity_head(
            features
        )

        return rain_logits, severity_logits

    def probabilities(self, features):

        rain_logits, severity_logits = self(features)

        return joint_probabilities(
            rain_logits,
            severity_logits,
        )


class HierarchicalSeverityModel(nn.Module):

    """
    Complete image-based hierarchical model.

    Cached features are required only during
    classifier-head training, not image inference.
    """

    def __init__(self, source_model):

        super().__init__()

        self.backbone = copy.deepcopy(
            source_model.model.features
        )

        self.avgpool = copy.deepcopy(
            source_model.model.avgpool
        )

        self.head = HierarchicalHead(
            source_model.model.classifier
        )

        for parameter in self.backbone.parameters():

            parameter.requires_grad_(False)

        self.backbone.eval()

    def train(self, mode=True):

        super().train(mode)

        self.backbone.eval()

        return self

    def extract_features(self, images):

        with torch.no_grad():

            features = self.backbone(images)

            features = self.avgpool(features)

            features = torch.flatten(
                features,
                1,
            )

        return features

    def forward(self, images):

        features = self.extract_features(
            images
        )

        rain_logits, severity_logits = (
            self.head(features)
        )

        return joint_log_probabilities(
            rain_logits,
            severity_logits,
        )

    def predict_probabilities(self, images):

        return self.forward(images).exp()
