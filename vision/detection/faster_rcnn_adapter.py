
"""
Faster R-CNN MobileNetV3 detection adapter.

Phase II - Adaptive Vision Intelligence
"""

import time

import torch

from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
)

from vision.detection.ssdlite_adapter import (
    SSDLiteDetector,
    resolve_device,
)


SUPPORTED_VARIANTS = ("320", "high")


class FasterRCNNDetector(SSDLiteDetector):
    """Pretrained Faster R-CNN detector."""

    def __init__(self, device="auto", variant="320"):

        if variant not in SUPPORTED_VARIANTS:
            raise ValueError(
                "Variant must be '320' or 'high'."
            )

        self.device = resolve_device(device)
        self.variant = variant

        start = time.perf_counter()

        if variant == "320":

            self.model_name = (
                "Faster R-CNN MobileNetV3-Large 320 FPN"
            )

            self.weights = (
                FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
                .COCO_V1
            )

            self.model = (
                fasterrcnn_mobilenet_v3_large_320_fpn(
                    weights=self.weights,
                )
            )

        else:

            self.model_name = (
                "Faster R-CNN MobileNetV3-Large FPN"
            )

            self.weights = (
                FasterRCNN_MobileNet_V3_Large_FPN_Weights
                .COCO_V1
            )

            self.model = (
                fasterrcnn_mobilenet_v3_large_fpn(
                    weights=self.weights,
                )
            )

        self.categories = (
            self.weights.meta["categories"]
        )

        self.preprocess = self.weights.transforms()

        self.model = (
            self.model
            .to(self.device)
            .eval()
        )

        self._synchronize()

        self.model_load_seconds = (
            time.perf_counter() - start
        )

        self.warmed_up = False

    def detect(self, source, threshold=0.5):
        """Reuse the shared inference pipeline."""

        result, annotated = super().detect(
            source=source,
            threshold=threshold,
        )

        result["model"] = self.model_name
        result["variant"] = self.variant

        return result, annotated
