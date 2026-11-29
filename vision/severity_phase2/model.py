"""Four-class MobileNetV3-Small severity classifier."""

import hashlib
from pathlib import Path

import torch
import torch.nn as nn

from vision.severity.model import create_severity_model

from vision.severity.predict import validate_checkpoint

from vision.severity_phase2.dataset import (
    CLASS_NAMES,
    NUM_CLASSES,
)


DEFAULT_SOURCE_CHECKPOINT = Path(
    "checkpoints/severity/best.pt"
)

BASELINE_SHA256 = (
    "9f563076d8cdc5e0fa602e16787388991430867af2c98a325dfd58678fcda62b"
)


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


class FourClassSeverityClassifier(nn.Module):

    def __init__(
        self,
        source_checkpoint=DEFAULT_SOURCE_CHECKPOINT,
    ):

        super().__init__()

        source_checkpoint = Path(source_checkpoint)

        if not source_checkpoint.is_file():

            raise FileNotFoundError(
                source_checkpoint
            )

        actual_hash = sha256_file(
            source_checkpoint
        )

        if actual_hash != BASELINE_SHA256:

            raise ValueError(
                "Phase I checkpoint fingerprint mismatch."
            )

        checkpoint = torch.load(
            source_checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        # Reuse existing binary checkpoint validation.

        validate_checkpoint(checkpoint)

        if checkpoint.get("epoch") != 8:

            raise ValueError(
                "Expected original epoch-8 checkpoint."
            )

        # Construct the original binary architecture
        # without downloading ImageNet weights.

        binary_model = create_severity_model(
            pretrained=False,
            freeze_backbone=True,
            device="cpu",
        )

        binary_model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        self.model = binary_model.model

        # Replace only the final output layer.

        input_features = (
            self.model.classifier[3].in_features
        )

        self.model.classifier[3] = nn.Linear(
            input_features,
            NUM_CLASSES,
        )

        self.source_metadata = {

            "source_checkpoint": str(
                source_checkpoint.resolve()
            ),

            "source_checkpoint_sha256":
                actual_hash,

            "source_epoch":
                checkpoint["epoch"],

            "source_macro_f1":
                checkpoint.get("best_macro_f1"),

            "architecture":
                "mobilenet_v3_small",

            "classes":
                list(CLASS_NAMES),

            "preprocessing":
                "IMAGENET1K_V1",
        }

        self.backbone_frozen = False

        self.freeze_backbone()

    def freeze_backbone(self):

        for parameter in self.model.features.parameters():

            parameter.requires_grad_(False)

        for parameter in self.model.classifier.parameters():

            parameter.requires_grad_(True)

        self.backbone_frozen = True

        self.model.features.eval()

    def train(self, mode=True):

        super().train(mode)

        # Frozen feature extractor must remain
        # in evaluation mode during training.

        if self.backbone_frozen:

            self.model.features.eval()

        return self

    def forward(self, images):

        return self.model(images)

    @torch.inference_mode()
    def predict_proba(self, images):

        previous_mode = self.training

        try:

            self.eval()

            logits = self.forward(images)

            return torch.softmax(
                logits,
                dim=1,
            )

        finally:

            self.train(previous_mode)


def create_four_class_model(
    source_checkpoint=DEFAULT_SOURCE_CHECKPOINT,
    device="cpu",
):

    model = FourClassSeverityClassifier(
        source_checkpoint=source_checkpoint
    )

    return model.to(torch.device(device))


def parameter_summary(model):

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {

        "total_parameters": total,

        "trainable_parameters": trainable,

        "frozen_parameters": total - trainable,

        "trainable_percentage": (
            100 * trainable / total
        ),
    }