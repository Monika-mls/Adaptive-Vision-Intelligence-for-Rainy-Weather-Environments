
"""
Phase II - Full Medium Rain candidate dataset generation.

Generates one synthetic Medium Rain candidate per
eligible scene group.

Preserves the original train/validation split.

No original images or Phase I checkpoints are modified.
"""

import argparse
import csv
import hashlib
import json
import random

from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from PIL import Image

from vision.severity_phase2.prepare_realrain import (
    ROOT,
    DATASET_ROOT,
    FIELDNAMES,
    CLASS_TO_INDEX,
    inspect_image,
    resolve_dataset_path,
    audit_records,
)

from vision.severity_phase2.generate_medium_pilot import (
    read_manifest,
    find_complete_triplets,
    load_rgb_array,
    validate_triplet,
    generate_medium,
    degradation_metrics,
    validate_order,
    save_comparison,
)


OUTPUT_ROOT = (
    DATASET_ROOT
    / "severity_phase2"
    / "generation_runs"
)

ALPHAS = (0.35, 0.50, 0.65)

SEED = 42

SPLITS = ("train", "validation")

CLASSES = (
    "No Rain",
    "Light",
    "Medium",
    "Heavy",
)

SOURCE_MANIFEST = (
    DATASET_ROOT
    / "severity_phase2"
    / "realrain_deduplicated.csv"
)

LABEL_SOURCE = (
    "Synthetic Medium - RealRain-1k "
    "residual interpolation"
)

PROVENANCE_FIELDS = [
    "scene_group_id",
    "image_id",
    "split",
    "alpha",
    "light_path",
    "heavy_path",
    "clean_path",
    "generated_path",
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
    "mae_order_valid",
    "rms_order_valid",
    "psnr_order_valid",
    "ssim_order_valid",
    "coverage_order_valid",
    "status",
]


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Generate four-class severity candidates"
        )
    )

    parser.add_argument(
        "--limit-per-split",
        type=int,
        default=None,
        help=(
            "Optional limit for a small smoke test"
        ),
    )

    parser.add_argument(
        "--preview-count",
        type=int,
        default=15,
        help=(
            "Number of visual comparisons per split"
        ),
    )

    return parser.parse_args()


def get_triplets_for_split(records, split):
    """
    Reuse the pilot's triplet grouping logic.

    Temporary copies are used because the pilot
    function only accepts training records.
    """

    if split not in SPLITS:

        raise ValueError(
            f"Unsupported split: {split}"
        )

    selected = []

    for record in records:

        if record["split"] != split:
            continue

        selected.append({
            **record,
            "split": "train",
        })

    groups = find_complete_triplets(selected)

    # Restore the actual split in the copied records.

    for group in groups:

        for record in group.values():

            record["split"] = split

    return groups


def assign_alphas(groups, seed=SEED):
    """
    Assign coefficients approximately equally
    across a deterministic shuffled scene order.
    """

    ordered = sorted(
        groups,
        key=lambda group: (
            group["Light"]["scene_group_id"],
            group["Light"]["image_id"],
        ),
    )

    generator = random.Random(seed)

    generator.shuffle(ordered)

    assignments = []

    for index, group in enumerate(ordered):

        alpha = ALPHAS[
            index % len(ALPHAS)
        ]

        assignments.append(
            (group, alpha)
        )

    return assignments


def verify_source(record):

    path = resolve_dataset_path(
        record["image_path"]
    )

    info = inspect_image(path)

    if (
        info["pixel_sha256"]
        != record["pixel_sha256"]
    ):

        raise RuntimeError(
            f"Source image changed: {path}"
        )

    return path


def write_csv(path, rows, fieldnames):

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(rows)


def process_candidate(
    group,
    alpha,
    run_directory,
    known_hashes,
    save_preview=False,
):

    light_record = group["Light"]

    heavy_record = group["Heavy"]

    clean_record = group["No Rain"]

    split = light_record["split"]

    image_id = light_record["image_id"]

    scene_group_id = light_record[
        "scene_group_id"
    ]

    # Every source must belong to
    # the same original image and split.

    for record in group.values():

        if record["split"] != split:

            raise ValueError(
                "Cross-split triplet detected."
            )

        if record["image_id"] != image_id:

            raise ValueError(
                "Triplet image IDs do not match."
            )

        if (
            record["scene_group_id"]
            != scene_group_id
        ):

            raise ValueError(
                "Scene group mismatch."
            )

    light_path = verify_source(light_record)

    heavy_path = verify_source(heavy_record)

    clean_path = verify_source(clean_record)

    light = load_rgb_array(light_path)

    heavy = load_rgb_array(heavy_path)

    clean = load_rgb_array(clean_path)

    validate_triplet(
        light,
        heavy,
        clean,
    )

    medium = generate_medium(
        light,
        heavy,
        clean,
        alpha,
    )

    light_metrics = degradation_metrics(
        light,
        clean,
    )

    medium_metrics = degradation_metrics(
        medium,
        clean,
    )

    heavy_metrics = degradation_metrics(
        heavy,
        clean,
    )

    checks = validate_order(
        light_metrics,
        medium_metrics,
        heavy_metrics,
    )

    height, width = medium.shape[:2]

    # Compute the same decoded RGB hash
    # used by the RealRain audit.

    hasher = hashlib.sha256()

    hasher.update(
        f"RGB:{width}:{height}:".encode()
    )

    hasher.update(
        medium.tobytes()
    )

    pixel_hash = hasher.hexdigest()

    if pixel_hash in known_hashes:

        checks["status"] = (
            "duplicate_rejected"
        )

    provenance = {

        "scene_group_id": scene_group_id,

        "image_id": image_id,

        "split": split,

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

        "generated_path": "",

        **checks,
    }

    for name in (
        "mae",
        "rms",
        "psnr",
        "ssim",
        "coverage",
    ):

        provenance[
            f"light_{name}"
        ] = light_metrics[name]

        provenance[
            f"medium_{name}"
        ] = medium_metrics[name]

        provenance[
            f"heavy_{name}"
        ] = heavy_metrics[name]

    if save_preview:

        preview_directory = (
            run_directory
            / "previews"
            / split
        )

        preview_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_comparison(

            [clean, light, medium, heavy],

            [
                "Clean",
                "Light",
                f"Medium a={alpha:.2f}",
                "Heavy",
            ],

            preview_directory
            / f"scene_{image_id}.png",
        )

    # Candidates failing numerical
    # screening are not included.

    if checks["status"] != "numeric_screen_pass":

        return None, provenance

    image_directory = (
        run_directory
        / "images"
        / split
        / "Medium"
    )

    image_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = (
        image_directory
        / f"medium_{image_id}.png"
    )

    if destination.exists():

        raise FileExistsError(destination)

    Image.fromarray(medium).save(
        destination
    )

    # Verify the saved image matches
    # the in-memory generated image.

    saved_info = inspect_image(destination)

    if saved_info["pixel_sha256"] != pixel_hash:

        raise RuntimeError(
            "Generated image hash mismatch."
        )

    known_hashes.add(pixel_hash)

    relative_path = (
        destination
        .relative_to(DATASET_ROOT)
        .as_posix()
    )

    provenance["generated_path"] = relative_path

    record = {

        "dataset": "RealRain-1k-Interpolated",

        "scene_group_id": scene_group_id,

        "image_id": (
            f"{image_id}_medium"
        ),

        "split": split,

        "severity": "Medium",

        "label_index": (
            CLASS_TO_INDEX["Medium"]
        ),

        "label_source": LABEL_SOURCE,

        "image_path": relative_path,

        "clean_path": (
            clean_record["image_path"]
        ),

        "width": width,

        "height": height,

        "pixel_sha256": pixel_hash,
    }

    return record, provenance


def main():

    args = parse_args()

    if (
        args.limit_per_split is not None
        and args.limit_per_split < 1
    ):

        raise ValueError(
            "Limit must be positive."
        )

    if args.preview_count < 0:

        raise ValueError(
            "Preview count cannot be negative."
        )

    print("=" * 70)

    print(
        "PHASE II - FULL MEDIUM RAIN GENERATION"
    )

    print("=" * 70)

    source_records = read_manifest()

    source_hash = hashlib.sha256(
        SOURCE_MANIFEST.read_bytes()
    ).hexdigest()

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_directory = OUTPUT_ROOT / run_id

    run_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    known_hashes = {

        record["pixel_sha256"]

        for record in source_records
    }

    medium_records = []

    provenance_records = []

    errors = []

    split_summary = {}

    for split in SPLITS:

        print(f"\nPROCESSING SPLIT: {split}")

        groups = get_triplets_for_split(
            source_records,
            split,
        )

        assignments = assign_alphas(
            groups,
            seed=SEED,
        )

        available = len(assignments)

        if args.limit_per_split is not None:

            assignments = assignments[
                :args.limit_per_split
            ]

        print(
            "Available unique scene triplets:",
            available,
        )

        print(
            "Selected scene triplets:",
            len(assignments),
        )

        accepted = 0

        rejected = 0

        alpha_counts = Counter()

        for index, (group, alpha) in enumerate(
            assignments,
            start=1,
        ):

            image_id = group["Light"][
                "image_id"
            ]

            try:

                record, provenance = (
                    process_candidate(
                        group,
                        alpha,
                        run_directory,
                        known_hashes,

                        save_preview=(
                            index
                            <= args.preview_count
                        ),
                    )
                )

                provenance_records.append(
                    provenance
                )

                if record is not None:

                    medium_records.append(
                        record
                    )

                    alpha_counts[
                        str(alpha)
                    ] += 1

                    accepted += 1

                else:

                    rejected += 1

                    print(
                        f"[REVIEW] {split}/"
                        f"{image_id}: "
                        f"{provenance['status']}"
                    )

            except Exception as error:

                errors.append({

                    "split": split,

                    "image_id": image_id,

                    "error": str(error),
                })

                print(
                    f"[ERROR] {split}/"
                    f"{image_id}: {error}"
                )

            if (
                index % 25 == 0

                or index == len(assignments)
            ):

                print(
                    f"{split}: "
                    f"{index}/{len(assignments)}"
                    f" | Accepted: {accepted}"
                    f" | Rejected: {rejected}"
                )

        split_summary[split] = {

            "available_triplets": available,

            "selected_triplets": (
                len(assignments)
            ),

            "accepted_candidates": accepted,

            "rejected_candidates": rejected,

            "alpha_counts": dict(
                alpha_counts
            ),
        }

    combined = (
        source_records + medium_records
    )

    combined_audit = audit_records(
        combined
    )

    missing_classes = []

    for split in SPLITS:

        available_classes = {

            record["severity"]

            for record in combined

            if record["split"] == split
        }

        for severity in CLASSES:

            if severity not in available_classes:

                missing_classes.append(
                    f"{split}/{severity}"
                )

    blocked = bool(

        errors

        or missing_classes

        or combined_audit[
            "cross_split_scene_groups"
        ]

        or combined_audit[
            "cross_split_duplicate_images"
        ]

        or combined_audit[
            "conflicting_image_labels"
        ]

        or combined_audit[
            "duplicate_images"
        ]
    )

    smoke_test = (
        args.limit_per_split is not None
    )

    if blocked:

        status = "blocked"

    elif smoke_test:

        status = "smoke_test_passed"

    else:

        status = "candidate_prepared"

    report = {

        "status": status,

        "smoke_test": smoke_test,

        "method": (
            "RealRain residual interpolation"
        ),

        "source_manifest_sha256": source_hash,

        "seed": SEED,

        "alphas": list(ALPHAS),

        "original_records": len(
            source_records
        ),

        "generated_medium_records": len(
            medium_records
        ),

        "combined_records": len(combined),

        "split_summary": split_summary,

        "screening_status_counts": dict(
            Counter(
                row["status"]
                for row in provenance_records
            )
        ),

        "missing_classes": missing_classes,

        "errors": errors,

        "class_to_index": CLASS_TO_INDEX,

        "audit": combined_audit,

        "limitations": [

            "Medium Rain is synthetic.",

            "Numerical degradation ordering "
            "does not establish physical "
            "rainfall intensity.",

            "Independent real Medium Rain "
            "validation is required.",

            "Exact hashes do not detect all "
            "near-duplicate scenes.",

            "Visual review is required before "
            "training approval.",
        ],
    }

    write_csv(

        run_directory
        / "medium_provenance.csv",

        provenance_records,

        PROVENANCE_FIELDS,
    )

    report_path = (
        run_directory
        / "generation_report.json"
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

    print("COMBINED DATASET RESULTS")

    print("=" * 70)

    for category, count in (
        combined_audit["counts"].items()
    ):

        print(f"{category}: {count}")

    print(
        "\nGenerated Medium images:",
        len(medium_records),
    )

    print(
        "Total combined records:",
        len(combined),
    )

    print("Errors:", len(errors))

    for key in (

        "cross_split_scene_groups",

        "cross_split_duplicate_images",

        "conflicting_image_labels",

        "duplicate_images",

    ):

        print(
            f"{key}:",
            len(combined_audit[key]),
        )

    print("\nReport:", report_path)

    if blocked:

        print(
            "[BLOCKED] Combined audit failed."
        )

        raise SystemExit(1)

    # Smoke-test manifests are kept separate
    # from full-dataset candidates.

    filename = (

        "smoke_test_candidates.csv"

        if smoke_test

        else "severity_phase2_candidates.csv"
    )

    manifest_path = (
        run_directory / filename
    )

    write_csv(

        manifest_path,

        combined,

        FIELDNAMES,
    )

    print("\nManifest:", manifest_path)

    print("Status:", status)

    print("\n[PASS] Generation completed.")

    print(
        "Original Phase I data was not modified."
    )

    print(
        "Visual review remains required."
    )

    print(
        "No model training was performed."
    )


if __name__ == "__main__":

    main()
