
"""Tests for the Faster R-CNN adapter."""

from unittest.mock import patch

import pytest
import torch

from PIL import Image

from vision.detection.faster_rcnn_adapter import (
    FasterRCNNDetector,
    SUPPORTED_VARIANTS,
)

from vision.detection.ssdlite_adapter import (
    SSDLiteDetector,
)

from phase2_checks.benchmark_detectors import (
    create_detector,
)


class FakeDetectionModel:

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def __call__(self, images):

        return [{
            "boxes": torch.tensor([
                [10.0, 10.0, 80.0, 80.0],
            ]),

            "labels": torch.tensor([3]),

            "scores": torch.tensor([0.95]),
        }]


def test_supported_variants():

    assert SUPPORTED_VARIANTS == (
        "320",
        "high",
    )


def test_invalid_variant():

    with pytest.raises(ValueError):

        FasterRCNNDetector(
            device="cpu",
            variant="invalid",
        )


def test_inheritance():

    assert issubclass(
        FasterRCNNDetector,
        SSDLiteDetector,
    )


@pytest.mark.parametrize(
    "variant, factory, expected_name",
    [
        (
            "320",
            "fasterrcnn_mobilenet_v3_large_320_fpn",
            "Faster R-CNN MobileNetV3-Large 320 FPN",
        ),
        (
            "high",
            "fasterrcnn_mobilenet_v3_large_fpn",
            "Faster R-CNN MobileNetV3-Large FPN",
        ),
    ],
)
def test_detector_initialization(
    variant,
    factory,
    expected_name,
):

    target = (
        "vision.detection."
        "faster_rcnn_adapter."
        + factory
    )

    with patch(
        target,
        return_value=FakeDetectionModel(),
    ) as mocked:

        detector = FasterRCNNDetector(
            device="cpu",
            variant=variant,
        )

        assert detector.variant == variant

        assert (
            detector.model_name
            == expected_name
        )

        assert detector.device.type == "cpu"

        assert len(detector.categories) == 91

        assert detector.warmed_up is False

        mocked.assert_called_once()


@pytest.mark.parametrize(
    "variant, factory",
    [
        (
            "320",
            "fasterrcnn_mobilenet_v3_large_320_fpn",
        ),
        (
            "high",
            "fasterrcnn_mobilenet_v3_large_fpn",
        ),
    ],
)
def test_detection_pipeline(
    variant,
    factory,
):

    target = (
        "vision.detection."
        "faster_rcnn_adapter."
        + factory
    )

    with patch(
        target,
        return_value=FakeDetectionModel(),
    ):

        detector = FasterRCNNDetector(
            device="cpu",
            variant=variant,
        )

        image = Image.new(
            "RGB",
            (100, 100),
            "white",
        )

        result, annotated = detector.detect(
            image,
            threshold=0.5,
        )

        assert result["total_objects"] == 1

        assert result["class_counts"] == {
            "car": 1
        }

        assert result["variant"] == variant

        assert (
            result["model"]
            == detector.model_name
        )

        assert annotated.size == (100, 100)


def test_invalid_benchmark_model():

    with pytest.raises(ValueError):

        create_detector(
            "invalid",
            "cpu",
        )


def test_ssdlite_factory():

    with patch(
        "phase2_checks.benchmark_detectors."
        "SSDLiteDetector"
    ) as mocked:

        create_detector(
            "ssdlite",
            "cpu",
        )

        mocked.assert_called_once_with(
            device="cpu"
        )


@pytest.mark.parametrize(
    "model_name, variant",
    [
        ("faster320", "320"),
        ("fasterhigh", "high"),
    ],
)
def test_faster_rcnn_factory(
    model_name,
    variant,
):

    with patch(
        "phase2_checks.benchmark_detectors."
        "FasterRCNNDetector"
    ) as mocked:

        create_detector(
            model_name,
            "cpu",
        )

        mocked.assert_called_once_with(
            device="cpu",
            variant=variant,
        )
