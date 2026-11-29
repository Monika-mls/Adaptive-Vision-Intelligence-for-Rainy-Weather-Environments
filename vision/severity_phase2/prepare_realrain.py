
"""
Prepare RealRain-1k for Phase II severity classification.

Creates a separate candidate manifest containing:
    No Rain
    Light
    Heavy

Medium Rain will be added separately.

Existing Phase I files are not modified.
"""

import csv
import hashlib
import json

from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = ROOT / "datasets"

SOURCE_MANIFEST = (
    ROOT / "docs" / "severity_labels.csv"
)

OUTPUT_ROOT = (
    DATASET_ROOT / "severity_phase2"
)

OUTPUT_MANIFEST = (
    OUTPUT_ROOT / "realrain_candidates.csv"
)

OUTPUT_REPORT = (
    OUTPUT_ROOT / "realrain_audit.json"
)

CLASSES = (
    "No Rain",
    "Light",
    "Medium",
    "Heavy",
)

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASSES)
}

FIELDNAMES = [
    "dataset",
    "scene_group_id",
    "image_id",
    "split",
    "severity",
    "label_index",
    "label_source",
    "image_path",
    "clean_path",
    "width",
    "height",
    "pixel_sha256",
]


def read_source_manifest():

    with SOURCE_MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(
            "Source manifest is empty."
        )

    return rows


def resolve_dataset_path(relative_path):

    path = (
        DATASET_ROOT / relative_path
    ).resolve()

    if not path.is_relative_to(
        DATASET_ROOT.resolve()
    ):
        raise ValueError(
            f"Invalid dataset path: {path}"
        )

    return path


def inspect_image(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    with Image.open(path) as opened:

        opened.verify()

    with Image.open(path) as opened:

        image = ImageOps.exif_transpose(
            opened
        ).convert("RGB")

        width, height = image.size

        # Hash dimensions and decoded RGB pixels.
        # Identical image content receives
        # the same hash even if file metadata differs.

        hasher = hashlib.sha256()

        hasher.update(
            f"RGB:{width}:{height}:".encode()
        )

        hasher.update(image.tobytes())

        return {
            "width": width,
            "height": height,
            "pixel_sha256": hasher.hexdigest(),
        }


def create_record(
    source_row,
    severity,
    relative_path,
    clean_path,
    label_source,
    image_info,
):

    return {
        "dataset": "RealRain-1k",

        "scene_group_id": (
            "RealRain-1k:"
            + source_row["scene_group_id"]
        ),

        "image_id": source_row["image_id"],

        "split": source_row["split"],

        "severity": severity,

        "label_index": CLASS_TO_INDEX[severity],

        "label_source": label_source,

        "image_path": relative_path,

        "clean_path": clean_path,

        "width": image_info["width"],

        "height": image_info["height"],

        "pixel_sha256": (
            image_info["pixel_sha256"]
        ),
    }


def prepare_records(rows):

    groups = defaultdict(dict)

    errors = []

    records = []

    skipped_test_rows = 0

    clean_target_differences = []

    # Group Light and Heavy images by scene.

    for row in rows:

        split = row["split"]

        if split == "test":

            skipped_test_rows += 1
            continue

        if split not in {
            "train",
            "validation",
        }:

            errors.append(
                f"Unsupported split: {split}"
            )

            continue

        key = (
            split,
            row["scene_group_id"],
        )

        severity = row["severity"]

        if severity not in {
            "Light",
            "Heavy",
        }:

            errors.append(
                f"Unexpected severity: {severity}"
            )

            continue

        if severity in groups[key]:

            errors.append(
                f"Duplicate label: {key}, "
                f"{severity}"
            )

            continue

        groups[key][severity] = row

    print("Candidate scene groups:", len(groups))

    # Process each scene independently.

    for index, (key, group) in enumerate(
        sorted(groups.items()),
        start=1,
    ):

        if set(group) != {"Light", "Heavy"}:

            errors.append(
                f"Incomplete scene group: {key}"
            )

            continue

        light = group["Light"]
        heavy = group["Heavy"]

        try:

            light_info = inspect_image(
                resolve_dataset_path(
                    light["rainy_path"]
                )
            )

            heavy_info = inspect_image(
                resolve_dataset_path(
                    heavy["rainy_path"]
                )
            )

            clean_info = inspect_image(
                resolve_dataset_path(
                    heavy["clean_path"]
                )
            )

            sizes = {
                (
                    light_info["width"],
                    light_info["height"],
                ),
                (
                    heavy_info["width"],
                    heavy_info["height"],
                ),
                (
                    clean_info["width"],
                    clean_info["height"],
                ),
            }

            if len(sizes) != 1:

                raise ValueError(
                    "Scene image dimensions differ."
                )

            # Compare Light and Heavy clean targets
            # wherever both are available locally.

            light_clean_path = (
                resolve_dataset_path(
                    light["clean_path"]
                )
            )

            if light_clean_path.is_file():

                light_clean_info = inspect_image(
                    light_clean_path
                )

                if (
                    light_clean_info["pixel_sha256"]
                    != clean_info["pixel_sha256"]
                ):

                    clean_target_differences.append(
                        str(key)
                    )

            scene_records = [

                create_record(
                    light,
                    "Light",
                    light["rainy_path"],
                    light["clean_path"]
                    if light_clean_path.is_file()
                    else "",
                    "RealRain-1k original track",
                    light_info,
                ),

                create_record(
                    heavy,
                    "Heavy",
                    heavy["rainy_path"],
                    heavy["clean_path"],
                    "RealRain-1k original track",
                    heavy_info,
                ),

                create_record(
                    heavy,
                    "No Rain",
                    heavy["clean_path"],
                    heavy["clean_path"],
                    "RealRain-1k clean target",
                    clean_info,
                ),
            ]

            records.extend(scene_records)

        except Exception as error:

            errors.append(
                f"{key}: {error}"
            )

        if (
            index % 100 == 0
            or index == len(groups)
        ):

            print(
                f"Inspected {index}/"
                f"{len(groups)} scenes"
            )

    return (
        records,
        errors,
        skipped_test_rows,
        clean_target_differences,
    )


def audit_records(records):

    scene_splits = defaultdict(set)

    hash_splits = defaultdict(set)

    hash_labels = defaultdict(set)

    hash_records = defaultdict(list)

    counts = Counter()

    for record in records:

        scene = record["scene_group_id"]

        pixel_hash = record["pixel_sha256"]

        split = record["split"]

        severity = record["severity"]

        scene_splits[scene].add(split)

        hash_splits[pixel_hash].add(split)

        hash_labels[pixel_hash].add(severity)

        hash_records[pixel_hash].append(
            record["image_path"]
        )

        counts[f"{split}/{severity}"] += 1

    cross_split_scenes = {
        scene: sorted(splits)
        for scene, splits
        in scene_splits.items()
        if len(splits) > 1
    }

    cross_split_images = {
        pixel_hash: paths
        for pixel_hash, paths
        in hash_records.items()
        if len(hash_splits[pixel_hash]) > 1
    }

    conflicting_labels = {
        pixel_hash: {
            "labels": sorted(
                hash_labels[pixel_hash]
            ),
            "paths": paths,
        }
        for pixel_hash, paths
        in hash_records.items()
        if len(hash_labels[pixel_hash]) > 1
    }

    duplicate_images = {
        pixel_hash: paths
        for pixel_hash, paths
        in hash_records.items()
        if len(paths) > 1
    }

    return {
        "total_records": len(records),

        "unique_scene_groups": len(
            scene_splits
        ),

        "unique_pixel_hashes": len(
            hash_records
        ),

        "counts": dict(sorted(counts.items())),

        "cross_split_scene_groups": (
            cross_split_scenes
        ),

        "cross_split_duplicate_images": (
            cross_split_images
        ),

        "conflicting_image_labels": (
            conflicting_labels
        ),

        "duplicate_images": duplicate_images,
    }


def main():

    print("=" * 70)
    print("PHASE II - REALRAIN DATASET PREPARATION")
    print("=" * 70)

    rows = read_source_manifest()

    print("Original manifest rows:", len(rows))

    (
        records,
        errors,
        skipped_test_rows,
        target_differences,
    ) = prepare_records(rows)

    audit = audit_records(records)

    blocked = bool(
        not records
        or errors
        or audit["cross_split_scene_groups"]
        or audit["cross_split_duplicate_images"]
        or audit["conflicting_image_labels"]
    )

    report = {
        "dataset": "RealRain-1k",

        "classes_planned": list(CLASSES),

        "classes_present": sorted({
            row["severity"]
            for row in records
        }),

        "class_to_index": CLASS_TO_INDEX,

        "skipped_test_rows": skipped_test_rows,

        "errors": errors,

        "different_light_heavy_clean_targets": (
            target_differences
        ),

        **audit,

        "status": (
            "blocked"
            if blocked
            else "candidate_prepared"
        ),

        "limitations": [
            "Medium Rain has not been added.",
            "Exact pixel hashes do not detect "
            "near-duplicate scenes.",
            "Scene grouping relies on original IDs.",
            "Clean targets require visual review.",
            "This is not a finalized training manifest.",
        ],
    }

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nDATASET COUNTS")

    for name, count in audit["counts"].items():

        print(f"{name}: {count}")

    print("\nAUDIT SUMMARY")

    print("Total records:", len(records))

    print(
        "Unique scene groups:",
        audit["unique_scene_groups"],
    )

    print(
        "Duplicate image groups:",
        len(audit["duplicate_images"]),
    )

    print(
        "Cross-split image duplicates:",
        len(
            audit["cross_split_duplicate_images"]
        ),
    )

    print(
        "Conflicting labels:",
        len(
            audit["conflicting_image_labels"]
        ),
    )

    print(
        "Different clean target pairs:",
        len(target_differences),
    )

    print("Errors:", len(errors))

    print("Skipped test rows:", skipped_test_rows)

    print("Audit report:", OUTPUT_REPORT)

    if blocked:

        print(
            "\n[BLOCKED] Dataset audit failed."
        )

        print(
            "No new candidate manifest was written."
        )

        print(
            "Do not use any previous manifest "
            "until these issues are resolved."
        )

        raise SystemExit(1)

    with OUTPUT_MANIFEST.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
        )

        writer.writeheader()
        writer.writerows(records)

    print("\nManifest:", OUTPUT_MANIFEST)

    print(
        "[PASS] RealRain candidate manifest prepared."
    )

    print("Existing Phase I data was not modified.")

    print("No model training was performed.")


if __name__ == "__main__":

    main()
