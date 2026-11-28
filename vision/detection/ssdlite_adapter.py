
"""
SSDLite320 MobileNetV3-Large object detection adapter.

Phase II - Adaptive Vision Intelligence
"""

import math
import time
from collections import Counter
from pathlib import Path

import torch

from PIL import Image, ImageOps, ImageDraw, ImageFont

from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)


MODEL_NAME = "SSDLite320 MobileNetV3-Large"
DEFAULT_THRESHOLD = 0.50


def resolve_device(device="auto"):
    """Resolve the requested CPU or CUDA device."""

    if device == "auto":
        device = (
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

    resolved = torch.device(device)

    if resolved.type not in {"cpu", "cuda"}:
        raise ValueError("Use auto, cpu or cuda.")

    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

        if resolved.index is None:
            resolved = torch.device(
                "cuda", torch.cuda.current_device()
            )

        if resolved.index >= torch.cuda.device_count():
            raise ValueError("Invalid CUDA device index.")

    return resolved


def load_rgb_image(source):
    """Load a file or PIL image as an RGB image."""

    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")

    source = Path(source)

    if not source.is_file():
        raise FileNotFoundError(
            f"Image not found: {source}"
        )

    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def validate_threshold(threshold):
    """Validate a detection confidence threshold."""

    threshold = float(threshold)

    if not math.isfinite(threshold):
        raise ValueError("Threshold must be finite.")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    return threshold


def format_predictions(
    prediction,
    categories,
    threshold=DEFAULT_THRESHOLD,
):
    """Convert model tensors into JSON-compatible detections."""

    threshold = validate_threshold(threshold)

    boxes = prediction["boxes"].detach().cpu()
    labels = prediction["labels"].detach().cpu()
    scores = prediction["scores"].detach().cpu()

    detections = []

    for box, label, score in zip(
        boxes, labels, scores
    ):
        confidence = float(score.item())

        if not math.isfinite(confidence):
            continue

        if confidence < threshold:
            continue

        label_id = int(label.item())

        if not 0 < label_id < len(categories):
            continue

        class_name = categories[label_id]

        if class_name in {
            "N/A",
            "__background__",
        }:
            continue

        coordinates = [
            float(value) for value in box.tolist()
        ]

        if not all(
            math.isfinite(value)
            for value in coordinates
        ):
            continue

        x1, y1, x2, y2 = coordinates

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "class_id": label_id,
            "class_name": class_name,
            "confidence": confidence,
            "bbox": coordinates,
        })

    detections.sort(
        key=lambda item: item["confidence"],
        reverse=True,
    )

    return detections


def summarize_detections(detections):
    """Generate an object-count summary."""

    counts = Counter(
        item["class_name"]
        for item in detections
    )

    return {
        "total_objects": len(detections),
        "class_counts": dict(sorted(counts.items())),
    }


def draw_detections(image, detections):
    """Draw object bounding boxes and confidence scores."""

    annotated = load_rgb_image(image)
    draw = ImageDraw.Draw(annotated)

    width, height = annotated.size

    line_width = max(
        2,
        round(min(width, height) / 250),
    )

    font_size = max(
        12,
        round(min(width, height) / 45),
    )

    try:
        font = ImageFont.truetype(
            "arial.ttf",
            font_size,
        )
    except OSError:
        font = ImageFont.load_default()

    colors = [
        "#22C55E",
        "#FACC15",
        "#38BDF8",
        "#F472B6",
        "#FB923C",
        "#A78BFA",
    ]

    for detection in detections:

        class_id = detection["class_id"]

        color = colors[
            class_id % len(colors)
        ]

        x1, y1, x2, y2 = [
            round(value)
            for value in detection["bbox"]
        ]

        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=line_width,
        )

        label = (
            f"{detection['class_name']} "
            f"{detection['confidence']:.2f}"
        )

        text_box = draw.textbbox(
            (0, 0),
            label,
            font=font,
        )

        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]

        label_width = text_width + 8
        label_height = text_height + 8

        label_x = max(
            0,
            min(x1, width - label_width),
        )

        label_y = max(0, y1 - label_height)

        draw.rectangle(
            (
                label_x,
                label_y,
                label_x + label_width,
                label_y + label_height,
            ),
            fill=color,
        )

        draw.text(
            (
                label_x + 4 - text_box[0],
                label_y + 4 - text_box[1],
            ),
            label,
            font=font,
            fill="black",
        )

    return annotated


class SSDLiteDetector:
    """Reusable pretrained object detector."""

    def __init__(self, device="auto"):

        self.device = resolve_device(device)

        self.weights = (
            SSDLite320_MobileNet_V3_Large_Weights
            .COCO_V1
        )

        self.categories = (
            self.weights.meta["categories"]
        )

        self.preprocess = self.weights.transforms()

        start = time.perf_counter()

        self.model = (
            ssdlite320_mobilenet_v3_large(
                weights=self.weights,
            )
            .to(self.device)
            .eval()
        )

        self._synchronize()

        self.model_load_seconds = (
            time.perf_counter() - start
        )

        self.warmed_up = False

    def _synchronize(self):
        """Wait for pending CUDA operations."""

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def warmup(self, iterations=3):

        if iterations < 1:
            raise ValueError(
                "Warmup iterations must be positive."
            )

        dummy = torch.zeros(
            (3, 320, 320),
            dtype=torch.float32,
            device=self.device,
        )

        for _ in range(iterations):
            self.model([dummy])

        self._synchronize()

        self.warmed_up = True

    @torch.inference_mode()
    def detect(
        self,
        source,
        threshold=DEFAULT_THRESHOLD,
    ):
        """Run detection on one image."""

        threshold = validate_threshold(threshold)

        total_start = time.perf_counter()

        # 1. Load and preprocess the image.
        image = load_rgb_image(source)

        tensor = self.preprocess(image).to(
            self.device
        )

        self._synchronize()

        peak_allocated_mib = None
        peak_reserved_mib = None

        # Reset CUDA memory counters before inference.
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(
                self.device
            )

        # 2. Perform object detection.
        inference_start = time.perf_counter()

        prediction = self.model([tensor])[0]

        self._synchronize()

        inference_seconds = (
            time.perf_counter() - inference_start
        )

        # 3. Record peak CUDA memory.
        if self.device.type == "cuda":

            peak_allocated_mib = (
                torch.cuda.max_memory_allocated(
                    self.device
                ) / 1024**2
            )

            peak_reserved_mib = (
                torch.cuda.max_memory_reserved(
                    self.device
                ) / 1024**2
            )

        # 4. Convert model predictions.
        detections = format_predictions(
            prediction,
            self.categories,
            threshold,
        )

        summary = summarize_detections(
            detections
        )

        # 5. Draw bounding boxes.
        annotated = draw_detections(
            image,
            detections,
        )

        total_seconds = (
            time.perf_counter() - total_start
        )

        result = {
            "model": MODEL_NAME,
            "weights": "COCO_V1",
            "device": str(self.device),

            "image_size": [
                image.width,
                image.height,
            ],

            "confidence_threshold": threshold,

            "model_load_seconds": round(
                self.model_load_seconds, 4
            ),

            "warmup_completed": self.warmed_up,

            "inference_seconds": round(
                inference_seconds, 6
            ),

            "inference_ms": round(
                inference_seconds * 1000, 3
            ),

            "inference_fps": round(
                1 / inference_seconds, 3
            ) if inference_seconds > 0 else None,

            "total_seconds": round(
                total_seconds, 6
            ),

            "total_fps": round(
                1 / total_seconds, 3
            ) if total_seconds > 0 else None,

            "peak_gpu_allocated_mib": (
                round(peak_allocated_mib, 3)
                if peak_allocated_mib is not None
                else None
            ),

            "peak_gpu_reserved_mib": (
                round(peak_reserved_mib, 3)
                if peak_reserved_mib is not None
                else None
            ),

            "total_objects": summary["total_objects"],
            "class_counts": summary["class_counts"],
            "detections": detections,
        }

        return result, annotated
