
"""Unit tests for the Phase II detection adapter."""

import json

import pytest
import torch

from PIL import Image

from vision.detection.ssdlite_adapter import (
    SSDLiteDetector,
    resolve_device,
    load_rgb_image,
    validate_threshold,
    format_predictions,
    summarize_detections,
    draw_detections,
)


CATEGORIES = [
    "__background__",
    "person",
    "bicycle",
    "car",
    "N/A",
]


@pytest.fixture
def sample_prediction():

    return {
        "boxes": torch.tensor([
            [10, 20, 100, 150],
            [40, 50, 140, 180],
            [20, 30, 70, 90],
        ], dtype=torch.float32),

        "labels": torch.tensor([3, 1, 2]),

        "scores": torch.tensor([
            0.95,
            0.80,
            0.30,
        ]),
    }


def test_cpu_device():

    assert resolve_device("cpu").type == "cpu"


def test_auto_device():

    expected = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    assert resolve_device("auto").type == expected


def test_invalid_device():

    with pytest.raises((ValueError, RuntimeError)):
        resolve_device("invalid")


@pytest.mark.parametrize(
    "threshold",
    [0, 0.25, 0.5, 0.75, 1],
)
def test_valid_threshold(threshold):

    assert validate_threshold(threshold) == threshold


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_threshold(threshold):

    with pytest.raises(ValueError):
        validate_threshold(threshold)


def test_load_rgb_image(tmp_path):

    path = tmp_path / "image.png"

    Image.new(
        "RGB",
        (100, 80),
        "white",
    ).save(path)

    image = load_rgb_image(path)

    assert image.mode == "RGB"
    assert image.size == (100, 80)


def test_grayscale_conversion():

    image = Image.new(
        "L",
        (100, 80),
    )

    converted = load_rgb_image(image)

    assert converted.mode == "RGB"


def test_missing_image():

    with pytest.raises(FileNotFoundError):
        load_rgb_image("nonexistent_image.png")


def test_confidence_filtering(sample_prediction):

    detections = format_predictions(
        sample_prediction,
        CATEGORIES,
        threshold=0.5,
    )

    assert len(detections) == 2

    assert detections[0]["class_name"] == "car"
    assert detections[1]["class_name"] == "person"


def test_high_confidence_threshold(sample_prediction):

    detections = format_predictions(
        sample_prediction,
        CATEGORIES,
        threshold=0.99,
    )

    assert detections == []


def test_bbox_format(sample_prediction):

    detections = format_predictions(
        sample_prediction,
        CATEGORIES,
    )

    assert detections[0]["bbox"] == [
        10.0,
        20.0,
        100.0,
        150.0,
    ]


def test_background_and_unused_labels():

    prediction = {
        "boxes": torch.tensor([
            [10, 10, 40, 40],
            [20, 20, 50, 50],
            [30, 30, 60, 60],
        ], dtype=torch.float32),

        "labels": torch.tensor([0, 4, 99]),

        "scores": torch.tensor([
            0.99,
            0.99,
            0.99,
        ]),
    }

    detections = format_predictions(
        prediction,
        CATEGORIES,
    )

    assert detections == []


def test_invalid_bbox():

    prediction = {
        "boxes": torch.tensor([
            [50, 50, 20, 20],
        ], dtype=torch.float32),

        "labels": torch.tensor([3]),

        "scores": torch.tensor([0.95]),
    }

    detections = format_predictions(
        prediction,
        CATEGORIES,
    )

    assert detections == []


def test_empty_predictions():

    prediction = {
        "boxes": torch.empty((0, 4)),
        "labels": torch.empty(
            (0,),
            dtype=torch.int64,
        ),
        "scores": torch.empty((0,)),
    }

    assert format_predictions(
        prediction,
        CATEGORIES,
    ) == []


def test_detection_summary(sample_prediction):

    detections = format_predictions(
        sample_prediction,
        CATEGORIES,
    )

    summary = summarize_detections(detections)

    assert summary["total_objects"] == 2

    assert summary["class_counts"] == {
        "car": 1,
        "person": 1,
    }


def test_empty_summary():

    summary = summarize_detections([])

    assert summary["total_objects"] == 0
    assert summary["class_counts"] == {}


def test_json_serialization(sample_prediction):

    detections = format_predictions(
        sample_prediction,
        CATEGORIES,
    )

    serialized = json.dumps(
        detections,
        allow_nan=False,
    )

    assert isinstance(serialized, str)


def test_draw_detections(sample_prediction):

    original = Image.new(
        "RGB",
        (200, 200),
        "white",
    )

    detections = format_predictions(
        sample_prediction,
        CATEGORIES,
    )

    annotated = draw_detections(
        original,
        detections,
    )

    assert annotated.size == original.size
    assert annotated.mode == "RGB"

    assert (
        annotated.tobytes()
        != original.tobytes()
    )


def test_draw_empty_detections():

    original = Image.new(
        "RGB",
        (100, 100),
        "white",
    )

    annotated = draw_detections(
        original,
        [],
    )

    assert (
        annotated.tobytes()
        == original.tobytes()
    )


def test_draw_does_not_modify_original(
    sample_prediction,
):

    original = Image.new(
        "RGB",
        (200, 200),
        "white",
    )

    before = original.tobytes()

    detections = format_predictions(
        sample_prediction,
        CATEGORIES,
    )

    draw_detections(original, detections)

    assert original.tobytes() == before


def test_detector_pipeline_with_mock_model(
    sample_prediction,
):

    class FakeModel:

        def __call__(self, images):

            assert len(images) == 1
            assert images[0].shape[0] == 3

            return [sample_prediction]

    # Construct an adapter without downloading weights.
    detector = SSDLiteDetector.__new__(
        SSDLiteDetector
    )

    detector.device = torch.device("cpu")
    detector.categories = CATEGORIES

    detector.model = FakeModel()

    detector.model_load_seconds = 0.0
    detector.warmed_up = False

    from torchvision.transforms.functional import (
        to_tensor,
    )

    detector.preprocess = to_tensor

    image = Image.new(
        "RGB",
        (200, 200),
        "white",
    )

    result, annotated = detector.detect(
        image,
        threshold=0.5,
    )

    assert result["total_objects"] == 2
    assert result["device"] == "cpu"
    assert result["image_size"] == [200, 200]

    assert result["inference_ms"] >= 0

    assert result["peak_gpu_allocated_mib"] is None

    assert annotated.size == image.size

    json.dumps(result, allow_nan=False)
