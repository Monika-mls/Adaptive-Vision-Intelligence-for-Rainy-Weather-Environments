
"""
Phase II - Medium Rain Generation Pilot.

Generates intermediate rain-degradation candidates
from aligned RealRain-1k image triplets.

These are synthetic interpolated candidates,
not verified natural Medium Rain observations.

No existing dataset images are modified.
"""

import csv
import json
import random

from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

from PIL import Image, ImageOps, ImageDraw

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
)

from vision.severity_phase2.prepare_realrain import (
    ROOT,
    DATASET_ROOT,
    resolve_dataset_path,
    inspect_image,
)


MANIFEST = (
    DATASET_ROOT
    / "severity_phase2"
    / "realrain_deduplicated.csv"
)

AUDIT_PATH = (
    DATASET_ROOT
    / "severity_phase2"
    / "realrain_dedup_audit.json"
)

OUTPUT_ROOT = (
    ROOT
    / "outputs"
    / "medium_rain_pilot"
)

ALPHAS = (0.35, 0.50, 0.65)

NUM_SCENES = 20

SEED = 42

RESIDUAL_THRESHOLD = 5.0

LABEL = "Medium"

LABEL_SOURCE = (
    "RealRain-1k residual interpolation"
)

METADATA_FIELDS = [
    "scene_group_id",
    "image_id",
    "split",
    "severity",
    "label_source",
    "alpha",
    "light_path",
    "heavy_path",
    "clean_path",
    "generated_path",
    "width",
    "height",
    "light_mae",
    "medium_mae",
    "heavy_mae",
    "light_rms",
    "medium_rms",
    "heavy_rms",
    "light_psnr",
    "medium_psnr",
    "heavy_psnr",
    "light_ssim",
    "medium_ssim",
    "heavy_ssim",
    "light_coverage",
    "medium_coverage",
    "heavy_coverage",
    "pixel_sha256",
    "mae_order_valid",
    "rms_order_valid",
    "psnr_order_valid",
    "ssim_order_valid",
    "coverage_order_valid",
    "status",
]


def read_manifest():

    audit = json.loads(
        AUDIT_PATH.read_text(
            encoding="utf-8"
        )
    )

    if audit.get("status") != "candidate_prepared":
        raise RuntimeError(
            "RealRain deduplication audit did not pass."
        )

    corrected = audit["corrected_audit"]

    for key in (
        "cross_split_scene_groups",
        "cross_split_duplicate_images",
        "conflicting_image_labels",
        "duplicate_images",
    ):

        if corrected.get(key):
            raise RuntimeError(
                f"Unresolved dataset issue: {key}"
            )

    with MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        records = list(
            csv.DictReader(file)
        )

    if len(records) != audit["retained_records"]:

        raise RuntimeError(
            "Manifest record count does not "
            "match the audit."
        )

    return records


def find_complete_triplets(records):

    grouped = defaultdict(dict)

    # Use original image IDs inside linked groups.
    # This avoids mixing Light and Heavy images
    # from different original scene IDs.

    for record in records:

        if record["split"] != "train":
            continue

        key = (
            record["scene_group_id"],
            record["image_id"],
        )

        severity = record["severity"]

        if severity in grouped[key]:

            raise ValueError(
                f"Duplicate severity record: {key}"
            )

        grouped[key][severity] = record

    complete = []

    used_scene_groups = set()

    for key, group in sorted(
        grouped.items()
    ):

        required = {
            "No Rain",
            "Light",
            "Heavy",
        }

        if not required.issubset(group):
            continue

        scene_group_id = key[0]

        # Select at most one complete triplet
        # from each linked scene group.

        if scene_group_id in used_scene_groups:
            continue

        complete.append(group)

        used_scene_groups.add(
            scene_group_id
        )

    return complete


def load_rgb_array(path):

    with Image.open(path) as opened:

        image = ImageOps.exif_transpose(
            opened
        ).convert("RGB")

        return np.asarray(
            image,
            dtype=np.float32,
        )


def validate_triplet(light, heavy, clean):

    if (
        light.shape != heavy.shape
        or heavy.shape != clean.shape
    ):

        raise ValueError(
            "Triplet dimensions do not match."
        )

    if (
        light.ndim != 3
        or light.shape[2] != 3
    ):

        raise ValueError(
            "Expected RGB image arrays."
        )

    for image in (light, heavy, clean):

        if not np.isfinite(image).all():

            raise ValueError(
                "Non-finite image values."
            )

        if image.min() < 0 or image.max() > 255:

            raise ValueError(
                "Invalid image pixel range."
            )

    return True


def generate_medium(
    light,
    heavy,
    clean,
    alpha,
):

    validate_triplet(
        light,
        heavy,
        clean,
    )

    if not np.isfinite(alpha):

        raise ValueError(
            "Alpha must be finite."
        )

    if not 0.0 <= alpha <= 1.0:

        raise ValueError(
            "Alpha must be between 0 and 1."
        )

    # Use floating point arithmetic to
    # avoid unsigned integer overflow.

    light = light.astype(np.float32)

    heavy = heavy.astype(np.float32)

    clean = clean.astype(np.float32)

    light_residual = light - clean

    heavy_residual = heavy - clean

    medium_residual = (
        (1.0 - alpha) * light_residual
        + alpha * heavy_residual
    )

    medium = clean + medium_residual

    medium = np.clip(
        np.rint(medium),
        0,
        255,
    )

    return medium.astype(np.uint8)


def degradation_metrics(image, clean):

    image = image.astype(np.float32)

    clean = clean.astype(np.float32)

    residual = image - clean

    absolute = np.abs(residual)

    mae = float(
        np.mean(absolute)
    )

    rms = float(
        np.sqrt(
            np.mean(residual ** 2)
        )
    )

    # Percentage of pixels with mean
    # channel residual greater than 5.

    coverage = float(
        np.mean(
            np.mean(
                absolute,
                axis=2,
            ) > RESIDUAL_THRESHOLD
        ) * 100.0
    )

    if np.array_equal(image, clean):

        psnr = None

    else:

        psnr = float(
            peak_signal_noise_ratio(
                clean,
                image,
                data_range=255,
            )
        )

    ssim = float(
        structural_similarity(
            clean,
            image,
            data_range=255,
            channel_axis=2,
        )
    )

    return {
        "mae": mae,
        "rms": rms,
        "psnr": psnr,
        "ssim": ssim,
        "coverage": coverage,
    }


def validate_order(
    light_metrics,
    medium_metrics,
    heavy_metrics,
):

    l = light_metrics
    m = medium_metrics
    h = heavy_metrics

    mae_valid = bool(
        l["mae"] < m["mae"] < h["mae"]
    )

    rms_valid = bool(
        l["rms"] < m["rms"] < h["rms"]
    )

    psnr_valid = bool(
        l["psnr"] is not None
        and m["psnr"] is not None
        and h["psnr"] is not None
        and l["psnr"] > m["psnr"] > h["psnr"]
    )

    ssim_valid = bool(
        l["ssim"] > m["ssim"] > h["ssim"]
    )

    coverage_valid = bool(
        l["coverage"]
        <= m["coverage"]
        <= h["coverage"]
    )

    # RMS and PSNR are closely related.
    # These checks are screening measures,
    # not independent proof of severity.

    passed = (
        mae_valid
        and rms_valid
        and psnr_valid
    )

    return {
        "mae_order_valid": mae_valid,
        "rms_order_valid": rms_valid,
        "psnr_order_valid": psnr_valid,
        "ssim_order_valid": ssim_valid,
        "coverage_order_valid": coverage_valid,

        "status": (
            "numeric_screen_pass"
            if passed
            else "review_required"
        ),
    }


def save_comparison(
    images,
    labels,
    destination,
):

    thumb_width = 300
    thumb_height = 220

    caption_height = 30

    canvas = Image.new(
        "RGB",
        (
            thumb_width * len(images),
            thumb_height + caption_height,
        ),
        "white",
    )

    draw = ImageDraw.Draw(canvas)

    for index, (array, label) in enumerate(
        zip(images, labels)
    ):

        image = Image.fromarray(
            array.astype(np.uint8)
        )

        image.thumbnail(
            (thumb_width, thumb_height),
            Image.Resampling.LANCZOS,
        )

        x = (
            index * thumb_width
            + (thumb_width - image.width) // 2
        )

        y = (
            thumb_height - image.height
        ) // 2

        canvas.paste(image, (x, y))

        draw.text(
            (
                index * thumb_width + 10,
                thumb_height + 8,
            ),
            label,
            fill="black",
        )

    canvas.save(destination)


def process_scene(
    group,
    run_directory,
    known_hashes,
    generated_hashes,
):

    light_record = group["Light"]

    heavy_record = group["Heavy"]

    clean_record = group["No Rain"]

    image_id = light_record["image_id"]

    scene_group_id = light_record[
        "scene_group_id"
    ]

    light_path = resolve_dataset_path(
        light_record["image_path"]
    )

    heavy_path = resolve_dataset_path(
        heavy_record["image_path"]
    )

    clean_path = resolve_dataset_path(
        clean_record["image_path"]
    )

    # Verify selected files still match
    # their recorded pixel hashes.

    for record, path in (
        (light_record, light_path),
        (heavy_record, heavy_path),
        (clean_record, clean_path),
    ):

        actual = inspect_image(path)

        if (
            actual["pixel_sha256"]
            != record["pixel_sha256"]
        ):

            raise RuntimeError(
                f"Image changed after audit: {path}"
            )

    light = load_rgb_array(light_path)

    heavy = load_rgb_array(heavy_path)

    clean = load_rgb_array(clean_path)

    validate_triplet(
        light,
        heavy,
        clean,
    )

    light_metrics = degradation_metrics(
        light,
        clean,
    )

    heavy_metrics = degradation_metrics(
        heavy,
        clean,
    )

    scene_directory = (
        run_directory
        / f"scene_{image_id}"
    )

    scene_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    records = []

    comparison_images = [
        clean,
        light,
    ]

    comparison_labels = [
        "Clean",
        "Light",
    ]

    for alpha in ALPHAS:

        medium = generate_medium(
            light,
            heavy,
            clean,
            alpha,
        )

        metrics = degradation_metrics(
            medium,
            clean,
        )

        checks = validate_order(
            light_metrics,
            metrics,
            heavy_metrics,
        )

        filename = (
            f"medium_alpha_{alpha:.2f}.png"
        )

        destination = (
            scene_directory / filename
        )

        Image.fromarray(medium).save(
            destination
        )

        image_info = inspect_image(
            destination
        )

        pixel_hash = image_info[
            "pixel_sha256"
        ]

        if (
            pixel_hash in known_hashes
            or pixel_hash in generated_hashes
        ):

            checks["status"] = (
                "duplicate_rejected"
            )

        generated_hashes.add(pixel_hash)

        record = {

            "scene_group_id": scene_group_id,

            "image_id": image_id,

            "split": "train",

            "severity": LABEL,

            "label_source": LABEL_SOURCE,

            "alpha": alpha,

            "light_path": (
                light_record["image_path"]
            ),

            "heavy_path": (
                heavy_record["image_path"]
            ),

            "clean_path": (
                clean_record["image_path"]
            ),

            "generated_path": (
                destination
                .relative_to(ROOT)
                .as_posix()
            ),

            "width": image_info["width"],

            "height": image_info["height"],

            "pixel_sha256": pixel_hash,

            **checks,
        }

        for metric_name in (
            "mae",
            "rms",
            "psnr",
            "ssim",
            "coverage",
        ):

            record[
                f"light_{metric_name}"
            ] = light_metrics[metric_name]

            record[
                f"medium_{metric_name}"
            ] = metrics[metric_name]

            record[
                f"heavy_{metric_name}"
            ] = heavy_metrics[metric_name]

        records.append(record)

        comparison_images.append(medium)

        comparison_labels.append(
            f"Medium a={alpha:.2f}"
        )

    comparison_images.append(heavy)

    comparison_labels.append("Heavy")

    save_comparison(

        comparison_images,

        comparison_labels,

        scene_directory / "comparison.png",
    )

    return records


def main():

    from datetime import datetime

    print("=" * 70)

    print("PHASE II - MEDIUM RAIN GENERATION PILOT")

    print("=" * 70)

    source_records = read_manifest()

    triplets = find_complete_triplets(
        source_records
    )

    print(
        "Complete unique-group training triplets:",
        len(triplets),
    )

    if len(triplets) < NUM_SCENES:

        raise RuntimeError(
            "Insufficient complete triplets."
        )

    random_generator = random.Random(SEED)

    selected = random_generator.sample(
        triplets,
        NUM_SCENES,
    )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_directory = OUTPUT_ROOT / run_id

    run_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    known_hashes = {

        row["pixel_sha256"]

        for row in source_records
    }

    generated_hashes = set()

    records = []

    errors = []

    for index, group in enumerate(
        selected,
        start=1,
    ):

        image_id = group["Light"]["image_id"]

        try:

            scene_records = process_scene(
                group,
                run_directory,
                known_hashes,
                generated_hashes,
            )

            records.extend(scene_records)

            passed = sum(

                row["status"]
                == "numeric_screen_pass"

                for row in scene_records
            )

            print(
                f"Scene {index:02d}/"
                f"{NUM_SCENES}"
                f" | ID: {image_id}"
                f" | Numerical pass: "
                f"{passed}/{len(ALPHAS)}"
            )

        except Exception as error:

            errors.append({
                "image_id": image_id,
                "error": str(error),
            })

            print(
                f"[ERROR] Scene {image_id}: "
                f"{error}"
            )

    manifest_path = (
        run_directory
        / "pilot_candidates.csv"
    )

    with manifest_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=METADATA_FIELDS,
        )

        writer.writeheader()

        writer.writerows(records)

    counts = Counter(
        row["status"]
        for row in records
    )

    alpha_summary = {}

    for alpha in ALPHAS:

        candidates = [

            row

            for row in records

            if row["alpha"] == alpha
        ]

        passed = sum(

            row["status"]
            == "numeric_screen_pass"

            for row in candidates
        )

        alpha_summary[str(alpha)] = {

            "generated": len(candidates),

            "numeric_screen_pass": passed,

            "pass_rate": (
                passed / len(candidates)
                if candidates
                else 0.0
            ),
        }

    report = {

        "method": (
            "RealRain-1k residual interpolation"
        ),

        "status": (
            "incomplete"
            if errors
            else "pilot_completed"
        ),

        "seed": SEED,

        "alphas": list(ALPHAS),

        "selected_scenes": NUM_SCENES,

        "expected_candidates": (
            NUM_SCENES * len(ALPHAS)
        ),

        "generated_candidates": len(records),

        "status_counts": dict(counts),

        "alpha_summary": alpha_summary,

        "errors": errors,

        "limitations": [
            "Synthetic interpolated Medium candidates.",
            "Numerical ordering does not prove "
            "physical rain density.",
            "Visual review is required.",
            "No independent real Medium validation.",
            "Not approved for classifier training.",
        ],
    }

    report_path = (
        run_directory
        / "pilot_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)

    print("PILOT RESULTS")

    print("=" * 70)

    print(
        "Generated candidates:",
        len(records),
    )

    for status, count in counts.items():

        print(f"{status}: {count}")

    print("\nALPHA COMPARISON")

    for alpha, result in (
        alpha_summary.items()
    ):

        print(
            f"Alpha {alpha}: "
            f"{result['numeric_screen_pass']}/"
            f"{result['generated']} passed"
        )

    print("\nErrors:", len(errors))

    print("\nOutput directory:")

    print(run_directory)

    print("\nReport:", report_path)

    print("Manifest:", manifest_path)

    print(
        "\nVisual review is still required."
    )

    print("No original images were modified.")

    print("No model training was performed.")

    if errors:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
