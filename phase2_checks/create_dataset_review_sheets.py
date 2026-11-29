
"""
Create visual review sheets for Phase II dataset.

Read-only operation on original images.
Does not modify dataset files or manifests.
"""

import argparse
import csv
import json
import hashlib

from pathlib import Path
from datetime import datetime
from collections import Counter

from PIL import Image, ImageOps, ImageDraw

from vision.severity_phase2.prepare_realrain import (
    ROOT,
    resolve_dataset_path,
)


COLUMNS = 5
ROWS = 5

THUMB_WIDTH = 240
THUMB_HEIGHT = 160

CAPTION_HEIGHT = 35

IMAGES_PER_PAGE = COLUMNS * ROWS


def parse_args():

    parser = argparse.ArgumentParser(
        description="Create dataset review sheets"
    )

    parser.add_argument(
        "--manifest",
        required=True,
    )

    return parser.parse_args()


def read_manifest(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        records = list(csv.DictReader(file))

    if not records:
        raise ValueError("Manifest is empty.")

    return records


def create_sheet(records, destination):

    cell_height = (
        THUMB_HEIGHT + CAPTION_HEIGHT
    )

    canvas = Image.new(
        "RGB",
        (
            COLUMNS * THUMB_WIDTH,
            ROWS * cell_height,
        ),
        "white",
    )

    draw = ImageDraw.Draw(canvas)

    for index, record in enumerate(records):

        column = index % COLUMNS
        row = index // COLUMNS

        cell_x = column * THUMB_WIDTH
        cell_y = row * cell_height

        path = resolve_dataset_path(
            record["image_path"]
        )

        with Image.open(path) as opened:

            image = ImageOps.exif_transpose(
                opened
            ).convert("RGB")

        image.thumbnail(
            (
                THUMB_WIDTH - 10,
                THUMB_HEIGHT - 10,
            ),
            Image.Resampling.LANCZOS,
        )

        x = (
            cell_x
            + (THUMB_WIDTH - image.width) // 2
        )

        y = (
            cell_y
            + (THUMB_HEIGHT - image.height) // 2
        )

        canvas.paste(image, (x, y))

        caption = (
            f"ID: {record['image_id']} | "
            f"{record['split']}"
        )

        draw.text(
            (
                cell_x + 8,
                cell_y + THUMB_HEIGHT,
            ),
            caption,
            fill="black",
        )

        draw.text(
            (
                cell_x + 8,
                cell_y + THUMB_HEIGHT + 15,
            ),
            record["scene_group_id"],
            fill="black",
        )

        draw.rectangle(
            (
                cell_x,
                cell_y,
                cell_x + THUMB_WIDTH - 1,
                cell_y + cell_height - 1,
            ),
            outline="#DDDDDD",
        )

    canvas.save(destination)


def main():

    args = parse_args()

    manifest = Path(args.manifest).resolve()

    records = read_manifest(manifest)

    clean_records = [

        record

        for record in records

        if record["severity"] == "No Rain"
    ]

    clean_records.sort(
        key=lambda record: (
            record["split"],
            record["scene_group_id"],
        )
    )

    print("=" * 65)
    print("PHASE II - VISUAL DATASET REVIEW")
    print("=" * 65)

    print("Total records:", len(records))
    print("Clean references:", len(clean_records))

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = (
        ROOT
        / "outputs"
        / "dataset_visual_review"
        / run_id
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    page_counts = {}

    for split in ("train", "validation"):

        selected = [

            record

            for record in clean_records

            if record["split"] == split
        ]

        directory = output / split

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        pages = 0

        for start in range(
            0,
            len(selected),
            IMAGES_PER_PAGE,
        ):

            page = selected[
                start:start + IMAGES_PER_PAGE
            ]

            pages += 1

            filename = (
                directory
                / f"review_{pages:03d}.png"
            )

            create_sheet(
                page,
                filename,
            )

            print(
                f"{split}: "
                f"Page {pages:03d} generated"
            )

        page_counts[split] = pages

    # Review decisions remain manual.
    # Scene 432 is initially quarantined because
    # a stock-image watermark was observed.

    exclusions = [
        {
            "scene_group_id": "RealRain-1k:432",
            "reason": "Visible iStock watermark",
        }
    ]

    exclusion_path = (
        output / "excluded_scenes.csv"
    )

    with exclusion_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "scene_group_id",
                "reason",
            ],
        )

        writer.writeheader()
        writer.writerows(exclusions)

    report = {

        "manifest": str(manifest),

        "manifest_sha256": hashlib.sha256(
            manifest.read_bytes()
        ).hexdigest(),

        "clean_reference_count": len(
            clean_records
        ),

        "counts": dict(
            Counter(
                row["split"]
                for row in clean_records
            )
        ),

        "review_pages": page_counts,

        "status": "manual_review_required",

        "limitations": [
            "Clean reference thumbnails only.",
            "Rain variants require separate review.",
            "Small watermarks may not be visible.",
            "Does not establish dataset licensing.",
        ],
    }

    (output / "review_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nREVIEW SUMMARY")

    print("Training pages:", page_counts["train"])

    print(
        "Validation pages:",
        page_counts["validation"],
    )

    print("Output:", output)

    print("Exclusion list:", exclusion_path)

    print(
        "\n[PASS] Visual review sheets generated."
    )

    print("Manual inspection is still required.")
    print("No original images were modified.")


if __name__ == "__main__":
    main()
