
"""
Phase II Restormer checkpoint, tile-size and overlap investigation.

Supports:
- Official pretrained Restormer
- Phase I output-layer fine-tuned Restormer
- Multiple tile sizes
- Custom tile overlap
- Selective checkpoint evaluation
- CUDA out-of-memory reporting
- Native-resolution restoration
- PSNR and SSIM evaluation
- GPU memory and inference timing measurements

No training, checkpoint modification, image resizing,
or test split access is performed.
"""

import argparse
import csv
import gc
import json
import statistics

from datetime import datetime
from pathlib import Path

import torch

from vision.deraining.phase2_adapters import LegacyRestorer
from vision.deraining import restormer_adapter

from phase2_checks.evaluate_cross_severity import (
    read_rgb,
    metrics,
    digest,
    resolve,
    EXPECTED_MANIFEST,
)

from vision.severity_phase2.dataset import DEFAULT_MANIFEST


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


CHECKPOINTS = {
    "official": Path(restormer_adapter.CHECKPOINT),

    "finetuned": ROOT / (
        "outputs/restormer/finetune/"
        "20261030_210003_966091/best.pt"
    ),
}


EXPECTED_HASHES = {
    "official": (
        "225ed9acf80b3527d7080e5182918f642"
        "a23a78ef8593ad700b7e924bd660681"
    ),

    "finetuned": (
        "cc43ddf709a61d28c10b8cdda9dcdfed1"
        "ef9bdd3c487a49f5c7e6f609e4f6d7f"
    ),
}


# ============================================================
# FILE WRITING UTILITIES
# ============================================================

def write_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def write_csv(path, rows):

    if not rows:
        return

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# CHECKPOINT AND MANIFEST VERIFICATION
# ============================================================

def verify_inputs():

    print(
        "\nVerifying experimental inputs...",
        flush=True,
    )

    manifest_path = Path(DEFAULT_MANIFEST)

    if not manifest_path.is_file():

        raise FileNotFoundError(
            manifest_path
        )

    actual_manifest_hash = digest(
        manifest_path
    )

    if actual_manifest_hash != EXPECTED_MANIFEST:

        raise RuntimeError(
            "Finalized manifest fingerprint mismatch."
        )

    print(
        "[PASS] Finalized manifest verified",
        flush=True,
    )

    for name, path in CHECKPOINTS.items():

        if not path.is_file():

            raise FileNotFoundError(path)

        actual = digest(path)

        if actual != EXPECTED_HASHES[name]:

            raise RuntimeError(
                f"{name} checkpoint fingerprint mismatch."
            )

        print(
            f"[PASS] {name} checkpoint verified",
            flush=True,
        )


# ============================================================
# VALIDATION SCENE LOADING
# ============================================================

def load_scene_pairs(scene_ids):

    groups = {}

    with Path(DEFAULT_MANIFEST).open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        for row in csv.DictReader(file):

            # Development validation data only.
            if row["split"] != "validation":
                continue

            severity = row["severity"]

            # Only Heavy Rain and corresponding clean images.
            if severity not in ("Heavy", "No Rain"):
                continue

            group_id = row["scene_group_id"]

            group = groups.setdefault(
                group_id,
                {},
            )

            if severity in group:

                raise RuntimeError(
                    f"Duplicate severity: {group_id}"
                )

            group[severity] = resolve(
                row["image_path"]
            )

    pairs = []

    for scene_id in scene_ids:

        group_id = f"RealRain-1k:{scene_id}"

        if group_id not in groups:

            raise ValueError(
                f"Validation scene not found: {group_id}"
            )

        group = groups[group_id]

        if set(group) != {"Heavy", "No Rain"}:

            raise RuntimeError(
                f"Incomplete image pair: {group_id}"
            )

        rainy = read_rgb(
            group["Heavy"]
        )

        clean = read_rgb(
            group["No Rain"]
        )

        if rainy.size != clean.size:

            raise RuntimeError(
                f"Image dimensions differ: {group_id}"
            )

        pairs.append({
            "scene_id": scene_id,
            "scene_group_id": group_id,
            "rainy_path": str(group["Heavy"]),
            "reference_path": str(group["No Rain"]),
            "width": rainy.width,
            "height": rainy.height,
        })

    return pairs


# ============================================================
# GPU MEMORY MANAGEMENT
# ============================================================

def clear_memory(device):

    gc.collect()

    if device == "cuda":

        torch.cuda.empty_cache()

        torch.cuda.synchronize()


# ============================================================
# STATISTICAL UTILITIES
# ============================================================

def mean_valid(values):

    values = [
        value
        for value in values
        if value is not None
    ]

    return (
        statistics.mean(values)
        if values
        else None
    )


def median_valid(values):

    values = [
        value
        for value in values
        if value is not None
    ]

    return (
        statistics.median(values)
        if values
        else None
    )


# ============================================================
# EXPERIMENT SUMMARY
# ============================================================

def summarize(rows):

    summaries = []

    # Include overlap in the configuration identity.
    configurations = sorted({
        (
            row["checkpoint"],
            row["tile_size"],
            row["overlap"],
        )
        for row in rows
    })

    for checkpoint, tile_size, overlap in configurations:

        subset = [
            row
            for row in rows

            if row["checkpoint"] == checkpoint
            and row["tile_size"] == tile_size
            and row["overlap"] == overlap
        ]

        successful = [
            row
            for row in subset

            if row["status"] == "completed"
        ]

        summaries.append({

            "checkpoint": checkpoint,

            "tile_size": tile_size,

            "overlap": overlap,

            "stride": tile_size - overlap,

            "attempted": len(subset),

            "completed": len(successful),

            "oom_count": sum(
                row["status"] == "cuda_oom"
                for row in subset
            ),

            "mean_psnr": mean_valid([
                row["restored_psnr"]
                for row in successful
            ]),

            "mean_ssim": mean_valid([
                row["restored_ssim"]
                for row in successful
            ]),

            "mean_psnr_gain": mean_valid([
                row["delta_psnr"]
                for row in successful
            ]),

            "mean_ssim_gain": mean_valid([
                row["delta_ssim"]
                for row in successful
            ]),

            "psnr_improved_count": sum(
                row["restored_mse"]
                < row["original_mse"]

                for row in successful
            ),

            "psnr_degraded_count": sum(
                row["restored_mse"]
                > row["original_mse"]

                for row in successful
            ),

            "ssim_improved_count": sum(
                row["delta_ssim"] is not None
                and row["delta_ssim"] > 0

                for row in successful
            ),

            "ssim_degraded_count": sum(
                row["delta_ssim"] is not None
                and row["delta_ssim"] < 0

                for row in successful
            ),

            "both_improved_count": sum(
                row["restored_mse"]
                < row["original_mse"]

                and row["delta_ssim"] is not None
                and row["delta_ssim"] > 0

                for row in successful
            ),

            "mean_inference_seconds": mean_valid([
                row["inference_seconds"]
                for row in successful
            ]),

            "median_inference_seconds": median_valid([
                row["inference_seconds"]
                for row in successful
            ]),

            "min_inference_seconds": min(
                [
                    row["inference_seconds"]

                    for row in successful

                    if row["inference_seconds"] is not None
                ],
                default=None,
            ),

            "max_inference_seconds": max(
                [
                    row["inference_seconds"]

                    for row in successful

                    if row["inference_seconds"] is not None
                ],
                default=None,
            ),

            "max_gpu_allocated_mib": max(
                [
                    row["peak_gpu_allocated_mib"]

                    for row in successful

                    if row["peak_gpu_allocated_mib"]
                    is not None
                ],
                default=None,
            ),

            "max_gpu_reserved_mib": max(
                [
                    row["peak_gpu_reserved_mib"]

                    for row in successful

                    if row["peak_gpu_reserved_mib"]
                    is not None
                ],
                default=None,
            ),

            "mean_tile_count": mean_valid([
                row["tile_count"]
                for row in successful
            ]),

        })

    return summaries


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compare Restormer checkpoints, "
            "tile sizes and tile overlap."
        )
    )

    # --------------------------------------------------------
    # Command-line arguments
    # --------------------------------------------------------

    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["831"],
        help="Validation scene IDs.",
    )

    parser.add_argument(
        "--tiles",
        nargs="+",
        type=int,
        default=[128, 256, 384],
        help="Tile sizes to evaluate.",
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
        help="Inference device.",
    )

    parser.add_argument(
        "--checkpoints",
        nargs="+",
        choices=["official", "finetuned"],
        default=["official", "finetuned"],
        help="Restormer checkpoints to evaluate.",
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=None,
        help=(
            "Override the default 25 percent tile overlap."
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Argument validation
    # --------------------------------------------------------

    if len(set(args.scenes)) != len(args.scenes):

        parser.error(
            "Duplicate scene IDs."
        )

    if len(set(args.tiles)) != len(args.tiles):

        parser.error(
            "Duplicate tile sizes."
        )

    if any(
        size < 128 or size % 32
        for size in args.tiles
    ):

        parser.error(
            "Tile sizes must be >=128 "
            "and divisible by 32."
        )

    if args.overlap is not None:

        if args.overlap < 24:

            parser.error(
                "Overlap must be at least 24 pixels."
            )

        if any(
            args.overlap >= size
            for size in args.tiles
        ):

            parser.error(
                "Overlap must be smaller "
                "than every tile size."
            )

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA unavailable."
        )

    selected_checkpoints = list(
        dict.fromkeys(args.checkpoints)
    )

    # Preserve the same inference configuration.
    torch.manual_seed(42)

    torch.backends.cudnn.benchmark = False

    # --------------------------------------------------------
    # Verify existing experimental assets
    # --------------------------------------------------------

    verify_inputs()

    pairs = load_scene_pairs(
        args.scenes
    )

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    output = (

        Path(
            "outputs/restormer/configuration_comparison"
        )

        / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    # Protect both checkpoints and the finalized manifest.
    protected = {

        str(path): digest(path)

        for path in [

            Path(DEFAULT_MANIFEST),

            *CHECKPOINTS.values(),
        ]
    }

    write_json(
        output / "selected_scenes.json",
        pairs,
    )

    expected_configurations = (
        len(args.scenes)
        * len(args.tiles)
        * len(selected_checkpoints)
    )

    # --------------------------------------------------------
    # Display experiment settings
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print(
        "RESTORMER CONFIGURATION COMPARISON"
    )

    print("=" * 65)

    print("Device:", args.device)

    print("Scenes:", args.scenes)

    print("Tile sizes:", args.tiles)

    print(
        "Checkpoints:",
        selected_checkpoints,
    )

    print(
        "Overlap:",
        (
            args.overlap
            if args.overlap is not None
            else "25 percent of tile size"
        ),
    )

    print(
        "Expected configurations:",
        expected_configurations,
    )

    print(
        "Precision: FP32"
    )

    print(
        "Native resolution: Yes"
    )

    print(
        "Training performed: No"
    )

    print(
        "Test split used: No"
    )

    if args.device == "cuda":

        free, total = torch.cuda.mem_get_info()

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

        print(
            "Free GPU memory:",
            round(free / 2**20, 2),
            "MiB",
        )

        print(
            "Total GPU memory:",
            round(total / 2**20, 2),
            "MiB",
        )

    print("=" * 65, flush=True)

    # --------------------------------------------------------
    # Experiment state
    # --------------------------------------------------------

    rows = []

    status = "failed"

    error = None

    # --------------------------------------------------------
    # Run restoration experiments
    # --------------------------------------------------------

    try:

        for name in selected_checkpoints:

            checkpoint = CHECKPOINTS[name]

            restorer = LegacyRestorer(
                kind="restormer",
                device=args.device,
                checkpoint_path=checkpoint,
            )

            try:

                load_seconds = restorer.load()

                print(
                    f"\nCheckpoint: {name} | "
                    f"Load: {load_seconds:.3f}s",
                    flush=True,
                )

                for tile_size in sorted(args.tiles):

                    # Select tile size.
                    restorer.tile_size = tile_size

                    # Select custom overlap or default 25%.
                    restorer.overlap = (

                        args.overlap

                        if args.overlap is not None

                        else tile_size // 4
                    )

                    print(
                        f"\nTile size: {tile_size} | "
                        f"Overlap: {restorer.overlap} | "
                        f"Stride: "
                        f"{tile_size - restorer.overlap}",
                        flush=True,
                    )

                    for pair in pairs:

                        scene_id = pair["scene_id"]

                        rainy = read_rgb(
                            pair["rainy_path"]
                        )

                        clean = read_rgb(
                            pair["reference_path"]
                        )

                        # Original rainy image metrics.
                        base = metrics(
                            rainy,
                            clean,
                        )

                        # Unique directory for each configuration.
                        case_dir = (

                            output

                            / f"scene_{scene_id}"

                            / (
                                f"{name}_{tile_size}"
                                f"_overlap_{restorer.overlap}"
                            )
                        )

                        case_dir.mkdir(
                            parents=True,
                            exist_ok=False,
                        )

                        row = {

                            "scene_id": scene_id,

                            "checkpoint": name,

                            "tile_size": tile_size,

                            "overlap": restorer.overlap,

                            "status": "pending",

                            "original_psnr": base["psnr"],

                            "original_ssim": base["ssim"],

                            "restored_psnr": None,

                            "restored_ssim": None,

                            "delta_psnr": None,

                            "delta_ssim": None,

                            "inference_seconds": None,

                            "peak_gpu_allocated_mib": None,

                            "peak_gpu_reserved_mib": None,

                            "tile_count": None,

                            "error": None,

                            "original_mse": base["mse"],

                            "restored_mse": None,
                        }

                        result = None

                        clear_memory(
                            args.device
                        )

                        try:

                            # Execute restoration.
                            result = restorer.restore(
                                rainy
                            )

                            restored = result["image"]

                            meta = result["metadata"]

                            # Verify resolution preservation.
                            if restored.size != rainy.size:

                                raise RuntimeError(
                                    "Resolution changed."
                                )

                            # Verify the actual tile settings.
                            if meta["tile_size"] != tile_size:

                                raise RuntimeError(
                                    "Unexpected tile size."
                                )

                            if (
                                meta["tile_overlap"]
                                != restorer.overlap
                            ):

                                raise RuntimeError(
                                    "Unexpected tile overlap."
                                )

                            # Evaluate restored image.
                            quality = metrics(
                                restored,
                                clean,
                            )

                            row.update({

                                "status": "completed",

                                "restored_psnr":
                                    quality["psnr"],

                                "restored_ssim":
                                    quality["ssim"],

                                "restored_mse":
                                    quality["mse"],

                                "delta_psnr": (

                                    quality["psnr"]

                                    - base["psnr"]

                                    if quality["psnr"]
                                    is not None

                                    and base["psnr"]
                                    is not None

                                    else None
                                ),

                                "delta_ssim": (

                                    quality["ssim"]

                                    - base["ssim"]
                                ),

                                "inference_seconds":
                                    meta["inference_seconds"],

                                "peak_gpu_allocated_mib":
                                    meta[
                                        "peak_gpu_allocated_mib"
                                    ],

                                "peak_gpu_reserved_mib":
                                    meta[
                                        "peak_gpu_reserved_mib"
                                    ],

                                "tile_count":
                                    meta["tile_count"],
                            })

                            # Save restored native-resolution image.
                            restored.save(
                                case_dir / "restored.png"
                            )

                            # Save complete restoration metadata.
                            write_json(
                                case_dir / "metadata.json",
                                meta,
                            )

                        except torch.OutOfMemoryError as exc:

                            if args.device != "cuda":
                                raise

                            # Record CUDA OOM without silently
                            # changing the experimental settings.
                            row["status"] = "cuda_oom"

                            row["error"] = str(exc)

                            print(
                                "[OOM] Configuration exceeded "
                                "available CUDA memory.",
                                flush=True,
                            )

                        finally:

                            del result

                            clear_memory(
                                args.device
                            )

                        # Preserve every completed or OOM result.
                        rows.append(row)

                        write_csv(
                            output / "per_image.csv",
                            rows,
                        )

                        write_json(
                            case_dir / "result.json",
                            row,
                        )

                        print(

                            f"[{len(rows)}/"
                            f"{expected_configurations}] "

                            f"Scene {scene_id} | "

                            f"{name} | "

                            f"Tile {tile_size} | "

                            f"Overlap {restorer.overlap} | "

                            f"{row['status']} | "

                            f"PSNR={row['restored_psnr']} | "

                            f"SSIM={row['restored_ssim']} | "

                            f"Time={row['inference_seconds']} | "

                            f"VRAM="
                            f"{row['peak_gpu_allocated_mib']}",

                            flush=True,
                        )

            finally:

                # Unload the current checkpoint before
                # loading another model.
                restorer.unload()

                clear_memory(
                    args.device
                )

        if len(rows) != expected_configurations:

            raise RuntimeError(
                "Unexpected number of recorded configurations."
            )

        status = "completed"

    except Exception as exc:

        error = repr(exc)

        raise

    finally:

        # ----------------------------------------------------
        # Verify protected files remain unchanged
        # ----------------------------------------------------

        preserved = all(

            digest(path) == expected

            for path, expected in protected.items()
        )

        if not preserved:

            status = "integrity_failure"

        # ----------------------------------------------------
        # Generate experimental summary
        # ----------------------------------------------------

        summaries = summarize(
            rows
        )

        write_csv(

            output / "summary.csv",

            summaries,
        )

        write_json(

            output / "report.json",

            {

                "status": status,

                "error": error,

                "device": args.device,

                "scene_ids": args.scenes,

                "tile_sizes": args.tiles,

                "overlap_override": args.overlap,

                "evaluated_checkpoints":
                    selected_checkpoints,

                "checkpoint_hashes":
                    EXPECTED_HASHES,

                "manifest_sha256":
                    EXPECTED_MANIFEST,

                "expected_configurations":
                    expected_configurations,

                "recorded_configurations":
                    len(rows),

                "successful_configurations": sum(

                    row["status"] == "completed"

                    for row in rows
                ),

                "oom_configurations": sum(

                    row["status"] == "cuda_oom"

                    for row in rows
                ),

                "protected_files_preserved":
                    preserved,

                "training_performed": False,

                "test_split_used": False,

                "precision": "float32",

                "resizing_performed": False,

                "independent_test_validated": False,

                "timing_protocol": (
                    "Single measured restoration per "
                    "configuration; model loading excluded; "
                    "no explicit warmup."
                ),

                "limitations": [

                    "Development validation scenes only.",

                    "Selected diagnostic scenes are not "
                    "an independent test sample.",

                    "Existing fixed-width feathering "
                    "function is unchanged.",

                    "Inference timing may vary because "
                    "of system-level GPU conditions.",

                    "PSNR values involving zero MSE "
                    "are represented as null.",

                ],

                "summaries": summaries,
            },
        )

        # ----------------------------------------------------
        # Display final results
        # ----------------------------------------------------

        print("\n" + "=" * 65)

        print(
            "RESTORMER CONFIGURATION COMPARISON COMPLETE"
        )

        print("=" * 65)

        print(
            "Expected configurations:",
            expected_configurations,
        )

        print(
            "Recorded configurations:",
            len(rows),
        )

        print(
            "Successful configurations:",
            sum(
                row["status"] == "completed"
                for row in rows
            ),
        )

        print(
            "CUDA OOM configurations:",
            sum(
                row["status"] == "cuda_oom"
                for row in rows
            ),
        )

        print(
            "Protected files preserved:",
            preserved,
        )

        print(
            "Training performed: No"
        )

        print(
            "Test split used: No"
        )

        print(
            "Output:",
            output,
        )

        print(
            "Status:",
            status,
        )

        print(
            "=" * 65,
            flush=True,
        )

    if status != "completed":

        raise SystemExit(1)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
