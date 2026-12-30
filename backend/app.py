
"""
Adaptive Vision Intelligence for Rainy Weather Environments

Flask backend:
- Automatic Light / Heavy rain classification
- Light rain -> PReNet6
- Heavy rain -> Fine-tuned Restormer
- Manual model selection
- PSNR and SSIM when a clean reference is supplied
- Original/restored image downloads and timings

Run from the project root:
    python -m backend.app
"""

import json
import math
import time
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge


PROJECT_ROOT = Path(__file__).resolve().parents[1]

UPLOAD_ROOT = PROJECT_ROOT / "outputs" / "web_restoration"

SEVERITY_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints" / "severity" / "best.pt"
)

RESTORMER_CHECKPOINT = (
    PROJECT_ROOT
    / "outputs"
    / "restormer"
    / "finetune"
    / "20261030_210003_966091"
    / "best.pt"
)

ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_SIZES = {128, 256, 384, 512}
ALLOWED_MODELS = {"auto", "prenet", "restormer"}

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_SOURCE_PIXELS = 20_000_000
MAX_HEAVY_PIXELS = 1_200_000

TILE_SIZE = 128
OVERLAP = 32


# ----------------------------------------------------------
# Restoration models
# ----------------------------------------------------------

def run_prenet(input_path, output_path, max_side):
    from vision.deraining.prenet_adapter import restore_image

    return restore_image(
        input_path=input_path,
        output_path=output_path,
        device="auto",
        max_side=max_side,
    )


def run_restormer(input_path, output_path):
    from vision.deraining.restormer_tiled import restore_image

    return restore_image(
        input_path=input_path,
        output_path=output_path,
        checkpoint_path=RESTORMER_CHECKPOINT,
        device_name="auto",
        tile_size=TILE_SIZE,
        overlap=OVERLAP,
    )


# ----------------------------------------------------------
# Severity classification
# ----------------------------------------------------------

def classify_rain(image_path):
    from vision.severity.predict import (
        DEFAULT_CONFIDENCE_THRESHOLD,
        DEFAULT_MARGIN_THRESHOLD,
        load_trained_model,
        predict_image,
    )

    start = time.perf_counter()

    classifier, device, metadata = load_trained_model(
        checkpoint_path=SEVERITY_CHECKPOINT,
        device="auto",
    )

    prediction_result = predict_image(
        image_path=image_path,
        model=classifier,
        device=device,
        metadata=metadata,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        margin_threshold=DEFAULT_MARGIN_THRESHOLD,
    )

    seconds = round(
        time.perf_counter() - start,
        4,
    )

    return prediction_result["prediction"], seconds


def choose_automatic_model(prediction):
    """
    Preserve the classifier's uncertainty gate.

    The original classifier was configured to suggest
    VDMamba for Heavy rain. Our current project routes
    accepted Heavy predictions to fine-tuned Restormer.
    """

    expected = {
        "Light": ("PReNet", "prenet"),
        "Heavy": ("VDMamba", "restormer"),
    }

    severity = prediction["predicted_class"]

    if severity not in expected:
        raise ValueError(
            "Unsupported rain-severity prediction."
        )

    expected_suggestion, selected_model = expected[severity]

    if (
        prediction["suggested_restoration_model"]
        != expected_suggestion
    ):
        raise ValueError(
            "Classifier prediction and suggested "
            "model are inconsistent."
        )

    uncertain = prediction["uncertain"]
    allowed = prediction["automatic_routing_allowed"]

    if type(uncertain) is not bool or type(allowed) is not bool:
        raise ValueError(
            "Invalid classifier uncertainty flags."
        )

    if uncertain or not allowed:
        return None

    return selected_model


# ----------------------------------------------------------
# Image validation
# ----------------------------------------------------------

def read_uploaded_image(uploaded):
    if uploaded is None or not uploaded.filename:
        raise ValueError("Please select an image.")

    suffix = Path(uploaded.filename).suffix.lower()

    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError(
            "Please upload PNG, JPG, JPEG or WEBP."
        )

    try:
        with Image.open(uploaded.stream) as opened:
            opened.verify()

        uploaded.stream.seek(0)

        with Image.open(uploaded.stream) as opened:
            if (
                opened.width * opened.height
                > MAX_SOURCE_PIXELS
            ):
                raise ValueError(
                    "Image exceeds the 20-megapixel limit."
                )

            image = ImageOps.exif_transpose(
                opened
            ).convert("RGB")

    except ValueError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
    ) as error:
        raise ValueError(
            "The uploaded file is not a readable image."
        ) from error

    return image


# ----------------------------------------------------------
# PSNR and SSIM
# ----------------------------------------------------------

def unavailable_quality(message, reference_used=False):
    return {
        "available": False,
        "reference_used": reference_used,
        "message": message,
    }


def calculate_quality(input_path, output_path, clean_path):
    """
    Compute image-specific PSNR and SSIM using a
    matching clean reference.

    For PReNet, rainy and clean images are resized to
    the restored image's dimensions for comparison.

    No-reference images do NOT receive made-up scores.
    """

    from skimage.metrics import structural_similarity

    with Image.open(input_path) as image:
        rainy = image.convert("RGB")

    with Image.open(output_path) as image:
        restored = image.convert("RGB")

    with Image.open(clean_path) as image:
        clean = image.convert("RGB")

    if rainy.size != clean.size:
        raise ValueError(
            "Rainy and clean reference dimensions differ."
        )

    target_size = restored.size

    rainy = rainy.resize(
        target_size,
        Image.Resampling.LANCZOS,
    )

    clean = clean.resize(
        target_size,
        Image.Resampling.LANCZOS,
    )

    def to_array(image):
        return (
            np.asarray(image, dtype=np.float32)
            .copy() / 255.0
        )

    rainy_array = to_array(rainy)
    restored_array = to_array(restored)
    clean_array = to_array(clean)

    def psnr(prediction):
        mse = float(
            np.mean(
                np.square(prediction - clean_array)
            )
        )

        if mse == 0:
            return None  # Perfect match, infinite PSNR.

        return -10 * math.log10(mse)

    def ssim(prediction):
        return float(
            structural_similarity(
                clean_array,
                prediction,
                data_range=1.0,
                channel_axis=2,
            )
        )

    rainy_psnr = psnr(rainy_array)
    restored_psnr = psnr(restored_array)

    rainy_ssim = ssim(rainy_array)
    restored_ssim = ssim(restored_array)

    if rainy_psnr is None and restored_psnr is None:
        psnr_gain = 0.0
    elif rainy_psnr is None or restored_psnr is None:
        psnr_gain = None
    else:
        psnr_gain = restored_psnr - rainy_psnr

    ssim_gain = restored_ssim - rainy_ssim

    return {
        "available": True,
        "reference_used": True,
        "evaluation_resolution": list(target_size),
        "rainy_psnr": (
            round(rainy_psnr, 4)
            if rainy_psnr is not None
            else None
        ),
        "restored_psnr": (
            round(restored_psnr, 4)
            if restored_psnr is not None
            else None
        ),
        "psnr_gain": (
            round(psnr_gain, 4)
            if psnr_gain is not None
            else None
        ),
        "rainy_ssim": round(rainy_ssim, 4),
        "restored_ssim": round(restored_ssim, 4),
        "ssim_gain": round(ssim_gain, 4),
        "interpretation": (
            "Higher PSNR indicates lower pixel error "
            "relative to the clean reference. "
            "SSIM closer to 1 indicates greater "
            "structural similarity."
        ),
    }


# ----------------------------------------------------------
# Flask application
# ----------------------------------------------------------

def create_app(test_config=None):
    app = Flask(__name__)

    app.config.update(
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
        UPLOAD_ROOT=str(UPLOAD_ROOT),
        JSON_SORT_KEYS=False,
    )

    if test_config:
        app.config.update(test_config)

    @app.errorhandler(RequestEntityTooLarge)
    def upload_too_large(error):
        return jsonify(
            error=(
                "Combined upload size exceeds the "
                "12 MB request limit."
            )
        ), 413

    @app.get("/api/health")
    def health():
        return jsonify(
            status="ok",
            mode="adaptive_restoration",
            automatic_routing_enabled=True,
            quality_metrics_enabled=True,
            models={
                "auto": "Automatic severity-based routing",
                "prenet": "PReNet6 (Light rain)",
                "restormer": "Fine-tuned Restormer (Heavy rain)",
            },
            severity_checkpoint_available=(
                SEVERITY_CHECKPOINT.is_file()
            ),
            restormer_checkpoint_available=(
                RESTORMER_CHECKPOINT.is_file()
            ),
        )

    @app.post("/api/restore")
    def restore():
        uploaded = request.files.get("image")
        clean_uploaded = request.files.get("clean_image")

        if uploaded is None or not uploaded.filename:
            return jsonify(
                error="Choose a rainy image to upload."
            ), 400

        selected_mode = request.form.get(
            "model", "auto"
        ).strip().lower()

        if selected_mode not in ALLOWED_MODELS:
            return jsonify(
                error="Choose auto, prenet or restormer."
            ), 400

        try:
            max_side = int(
                request.form.get("max_side", "256")
            )
        except (TypeError, ValueError):
            return jsonify(
                error="Invalid processing dimension."
            ), 400

        if max_side not in ALLOWED_SIZES:
            return jsonify(
                error="Choose 128, 256, 384 or 512 pixels."
            ), 400

        # Validate rainy and optional clean images.
        try:
            rgb = read_uploaded_image(uploaded)

            clean_rgb = None

            if (
                clean_uploaded is not None
                and clean_uploaded.filename
            ):
                clean_rgb = read_uploaded_image(
                    clean_uploaded
                )

                if clean_rgb.size != rgb.size:
                    return jsonify(
                        error=(
                            "The clean reference must match "
                            "the rainy image dimensions."
                        )
                    ), 400

        except ValueError as error:
            return jsonify(error=str(error)), 400

        width, height = rgb.size

        request_id = uuid.uuid4().hex

        job_dir = (
            Path(app.config["UPLOAD_ROOT"])
            / request_id
        )

        job_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        input_path = job_dir / "input.png"
        output_path = job_dir / "restored.png"

        rgb.save(input_path, format="PNG")

        clean_path = None

        if clean_rgb is not None:
            clean_path = job_dir / "clean_reference.png"
            clean_rgb.save(
                clean_path,
                format="PNG",
            )

        start = time.perf_counter()

        classification = None
        classification_seconds = None
        executed_model = selected_mode

        # --------------------------------------------------
        # Automatic classification
        # --------------------------------------------------

        if selected_mode == "auto":
            if not SEVERITY_CHECKPOINT.is_file():
                return jsonify(
                    error=(
                        "Severity classifier checkpoint "
                        "was not found."
                    )
                ), 503

            try:
                classification, classification_seconds = (
                    classify_rain(input_path)
                )

                executed_model = choose_automatic_model(
                    classification
                )

            except Exception:
                app.logger.exception(
                    "Classification failed for %s",
                    request_id,
                )

                return jsonify(
                    error="Rain severity classification failed."
                ), 500

            if executed_model is None:
                response = {
                    "request_id": request_id,
                    "mode": "automatic",
                    "status": "blocked_uncertain",
                    "severity_classification_performed": True,
                    "classification": classification,
                    "classification_seconds": (
                        classification_seconds
                    ),
                    "selected_model": None,
                    "restoration_executed": False,
                    "input_url": (
                        f"/api/results/{request_id}/input.png"
                    ),
                    "restored_url": None,
                    "quality_evaluated": False,
                    "quality": unavailable_quality(
                        "Restoration was not executed because "
                        "the severity prediction was uncertain.",
                        reference_used=(
                            clean_path is not None
                        ),
                    ),
                    "total_processing_seconds": round(
                        time.perf_counter() - start,
                        4,
                    ),
                    "message": (
                        "Rain severity is uncertain. "
                        "Select Light or Heavy manually."
                    ),
                }

                (job_dir / "result.json").write_text(
                    json.dumps(response, indent=2),
                    encoding="utf-8",
                )

                return jsonify(response)

        # --------------------------------------------------
        # Validate selected restoration model
        # --------------------------------------------------

        if executed_model == "restormer":
            if width * height > MAX_HEAVY_PIXELS:
                return jsonify(
                    error=(
                        "Heavy-rain restoration currently "
                        "supports images up to 1.2 megapixels."
                    )
                ), 400

            if not RESTORMER_CHECKPOINT.is_file():
                return jsonify(
                    error=(
                        "Fine-tuned Restormer checkpoint "
                        "was not found."
                    )
                ), 503

        # --------------------------------------------------
        # Restore image
        # --------------------------------------------------

        try:
            if executed_model == "prenet":
                result = run_prenet(
                    input_path,
                    output_path,
                    max_side,
                )
            else:
                result = run_restormer(
                    input_path,
                    output_path,
                )

            if not output_path.is_file():
                raise RuntimeError(
                    "Restoration did not create an image."
                )

        except Exception:
            app.logger.exception(
                "Restoration failed for job %s",
                request_id,
            )

            return jsonify(
                error=(
                    "Restoration failed. "
                    "Check the Flask terminal."
                )
            ), 500

        # --------------------------------------------------
        # Calculate optional quality metrics
        # --------------------------------------------------

        quality = unavailable_quality(
            "PSNR and SSIM require a matching "
            "clean reference image."
        )

        if clean_path is not None:
            try:
                quality = calculate_quality(
                    input_path=input_path,
                    output_path=output_path,
                    clean_path=clean_path,
                )
            except Exception:
                app.logger.exception(
                    "Quality evaluation failed for %s",
                    request_id,
                )

                quality = unavailable_quality(
                    "Quality calculation failed. "
                    "Check the Flask terminal.",
                    reference_used=True,
                )

        total_seconds = round(
            time.perf_counter() - start,
            4,
        )

        # --------------------------------------------------
        # Model-specific response details
        # --------------------------------------------------

        if executed_model == "prenet":
            model_name = "PReNet6 (Rain100L pretrained)"
            processed_size = result["processed_size"]
            stages = result["recurrent_stages"]
            tiles = None
            warning = None

        else:
            model_name = "Fine-tuned Restormer"
            processed_size = result["original_size"]
            stages = None
            tiles = result["tiles_processed"]
            warning = (
                "Restormer was fine-tuned on RealRain-1k "
                "Heavy-rain images. Effectiveness may "
                "vary on external photographs."
            )

        response = {
            "request_id": request_id,
            "mode": (
                "automatic"
                if selected_mode == "auto"
                else f"direct_{executed_model}"
            ),
            "status": "restoration_completed",
            "selected_model": executed_model,
            "model": model_name,
            "severity_classification_performed": (
                classification is not None
            ),
            "classification": classification,
            "classification_seconds": (
                classification_seconds
            ),
            "restoration_executed": True,
            "original_size": result["original_size"],
            "processed_size": processed_size,
            "output_size": result["output_size"],
            "device": result["device"],
            "recurrent_stages": stages,
            "tiles_processed": tiles,
            "inference_seconds": (
                result["inference_seconds"]
            ),
            "peak_gpu_allocated_mib": (
                result["peak_gpu_allocated_mib"]
            ),
            "total_processing_seconds": total_seconds,
            "input_url": (
                f"/api/results/{request_id}/input.png"
            ),
            "restored_url": (
                f"/api/results/{request_id}/restored.png"
            ),
            "quality_evaluated": quality["available"],
            "quality": quality,
            "warning": warning,
        }

        (job_dir / "result.json").write_text(
            json.dumps(response, indent=2),
            encoding="utf-8",
        )

        return jsonify(response)

    # ------------------------------------------------------
    # Serve saved images
    # ------------------------------------------------------

    @app.get("/api/results/<request_id>/<name>")
    def results(request_id, name):
        if (
            len(request_id) != 32
            or any(
                char not in "0123456789abcdef"
                for char in request_id
            )
        ):
            return jsonify(
                error="Invalid result identifier."
            ), 404

        if name not in {
            "input.png",
            "restored.png",
        }:
            return jsonify(
                error="File unavailable."
            ), 404

        job_dir = (
            Path(app.config["UPLOAD_ROOT"])
            / request_id
        )

        if not (job_dir / name).is_file():
            return jsonify(
                error="Image not found."
            ), 404

        return send_from_directory(
            job_dir,
            name,
            mimetype="image/png",
            as_attachment=False,
        )

    from backend.phase2_api import register_phase2
    register_phase2(app)

    return app


app = create_app()


if __name__ == "__main__":
    print(
        "Adaptive Vision API: "
        "http://127.0.0.1:5000/api/health"
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )
