
"""Compare pretrained SWAL checkpoints across paired Medium Rain scenes."""

import argparse
import csv
import gc
import json
import random
import statistics
import time


from datetime import datetime
from pathlib import Path

import torch

from torchvision.transforms.functional import (
    to_tensor,
    to_pil_image,
)

from vision.deraining.swal_compat import (
    load_swal_model,
    forward_restoration,
    sha256_file,
    repository_information,
)

from phase2_checks.check_swal_full_resolution import (
    read_rgb,
    calculate_metrics,
    create_comparison,
)

from vision.severity_phase2.dataset import (
    DEFAULT_MANIFEST,
)

from vision.deraining.swal_tiled import (
    adaptive_restoration,
    padded_megapixels,
    DEFAULT_TILE_SIZE,
    DEFAULT_OVERLAP,
)

CHECKPOINT_DIR = Path("checkpoints/swal")

OUTPUT_ROOT = Path("outputs/swal_checkpoint_evaluation")

CONFIRMATION_OUTPUT_ROOT = Path(
    "outputs/swal_medium_confirmation"
)

SELECTED_CHECKPOINT = "rain100h_best.pth"

SELECTED_CHECKPOINT_SHA256 = (
    "93bc2d7d8d75c352b168f901a0d0ecf334c5b88c905b40ce28fe6e3f2d626d1c"
)

CHECKPOINT_NAMES = (
    "agan_best.pth",
    "ddn_best.pth",
    "did_best.pth",
    "rain100l_best.pth",
    "rain100h_best.pth",
)

SEED = 42


def resolve_path(value):

    path = Path(value)

    if path.is_file():
        return path.resolve()

    path = Path("datasets") / path

    if path.is_file():
        return path.resolve()

    raise FileNotFoundError(value)


def select_samples(count):

    with DEFAULT_MANIFEST.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        rows = list(csv.DictReader(file))

    groups = {}

    for row in rows:

        if row["split"] != "validation":
            continue

        group_id = row["scene_group_id"]
        severity = row["severity"]

        if severity not in ("Medium", "No Rain"):
            continue

        group = groups.setdefault(group_id, {})

        if severity in group:
            raise RuntimeError(
                f"Duplicate severity in group {group_id}"
            )

        group[severity] = row

    candidates = []

    for group_id, group in sorted(groups.items()):

        if not all(
            severity in group
            for severity in ("Medium", "No Rain")
        ):
            continue

        medium = group["Medium"]
        clean = group["No Rain"]

        # Exclude the previously investigated scene.

        if Path(medium["image_path"]).stem == "medium_804":
            continue

        candidates.append({
            "scene_group_id": group_id,
            "image_path": str(
                resolve_path(medium["image_path"])
            ),
            "reference_path": str(
                resolve_path(clean["image_path"])
            ),
        })

    if count > len(candidates):

        raise ValueError(
            f"Requested {count} scenes but only "
            f"{len(candidates)} are available."
        )

    rng = random.Random(SEED)

    return rng.sample(candidates, count)


def select_confirmation_samples(selection_report):

    selection_report = Path(selection_report)

    with selection_report.open(
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    if (
        report["status"] != "completed"
        or report["sample_count"] != 20
        or report["checkpoint_count"] != 5
        or report["completed_restorations"] != 100
    ):

        raise RuntimeError(
            "Expected completed 20-scene "
            "checkpoint selection experiment."
        )

    if report["test_split_used"]:

        raise RuntimeError(
            "Unexpected test split access."
        )

    if not report["protected_files_preserved"]:

        raise RuntimeError(
            "Original experiment integrity failed."
        )

    if not report["repository_preserved"]:

        raise RuntimeError(
            "Original repository integrity failed."
        )

    samples_path = (
        selection_report.parent
        / "selected_samples.json"
    )

    with samples_path.open(
        encoding="utf-8"
    ) as file:

        selection_samples = json.load(file)

    excluded_groups = {
        sample["scene_group_id"]
        for sample in selection_samples
    }

    if (
        len(selection_samples) != 20
        or len(excluded_groups) != 20
    ):

        raise RuntimeError(
            "Expected 20 distinct selection scenes."
        )

    # select_samples already excludes medium_804.
    # Retrieve all other 109 validation scenes.

    all_candidates = select_samples(109)

    candidate_groups = {
        sample["scene_group_id"]
        for sample in all_candidates
    }

    if not excluded_groups.issubset(
        candidate_groups
    ):

        raise RuntimeError(
            "Selection scenes do not match "
            "the current validation manifest."
        )

    confirmation_samples = [
        sample
        for sample in all_candidates
        if sample["scene_group_id"]
        not in excluded_groups
    ]

    if len(confirmation_samples) != 89:

        raise RuntimeError(
            f"Expected 89 confirmation scenes, "
            f"found {len(confirmation_samples)}."
        )

    print("[PASS] Original selection scenes excluded.")

    print(
        "[PASS] Preliminary scene 804 excluded."
    )

    print(
        "[PASS] 89 confirmation scenes selected."
    )

    return confirmation_samples

def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)



def evaluate_sample(
    model,
    sample,
    device,
    max_mp,
    allow_tiled=False,
):

    image = read_rgb(sample["image_path"])

    reference = read_rgb(
        sample["reference_path"]
    )

    if image.size != reference.size:

        raise RuntimeError(
            "Image and reference dimensions differ."
        )

    width, height = image.size

    padded_mp = padded_megapixels(
        height,
        width,
    )

    if padded_mp > max_mp and not allow_tiled:

        raise ValueError(
            f"Image exceeds configured size limit: "
            f"{width}x{height}"
        )

    original_metrics = calculate_metrics(
        image,
        reference,
    )

    # Store original tensor on CPU initially.

    tensor = to_tensor(
        image
    ).unsqueeze(0)

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )

    synchronize(device)

    start = time.perf_counter()

    if allow_tiled:

        restored, inference_info = (
            adaptive_restoration(
                model=model,
                images=tensor,
                device=device,
                max_direct_megapixels=max_mp,
                tile_size=DEFAULT_TILE_SIZE,
                overlap=DEFAULT_OVERLAP,
            )
        )

    else:

        restored = forward_restoration(
            model,
            tensor.to(device),
        ).cpu()

        inference_info = {
            "inference_mode": "direct",

            "tile_size": None,

            "tile_overlap": None,

            "tile_count": 1,

            "fallback_reason": None,

            "direct_oom": False,
        }

    synchronize(device)

    seconds = (
        time.perf_counter() - start
    )

    restored_image = to_pil_image(
        restored[0].cpu()
    )

    if restored_image.size != image.size:

        raise RuntimeError(
            "Original image dimensions not preserved."
        )

    restored_metrics = calculate_metrics(
        restored_image,
        reference,
    )

    original_psnr = (
        original_metrics["psnr_db"]
    )

    restored_psnr = (
        restored_metrics["psnr_db"]
    )

    if (
        original_psnr is None
        or restored_psnr is None
    ):

        raise RuntimeError(
            "Infinite PSNR requires separate reporting."
        )

    result = {
        "scene_group_id":
            sample["scene_group_id"],

        "image_path":
            sample["image_path"],

        "reference_path":
            sample["reference_path"],

        "width": width,

        "height": height,

        "padded_megapixels": padded_mp,

        "original_psnr": original_psnr,

        "restored_psnr": restored_psnr,

        "delta_psnr": (
            restored_psnr - original_psnr
        ),

        "original_ssim":
            original_metrics["ssim"],

        "restored_ssim":
            restored_metrics["ssim"],

        "delta_ssim": (
            restored_metrics["ssim"]
            - original_metrics["ssim"]
        ),

        "inference_seconds": seconds,

        "peak_gpu_allocated_mib": (
            torch.cuda.max_memory_allocated(
                device
            ) / 1024**2

            if device.type == "cuda"
            else None
        ),

        "peak_gpu_reserved_mib": (
            torch.cuda.max_memory_reserved(
                device
            ) / 1024**2

            if device.type == "cuda"
            else None
        ),

        "inference_mode":
            inference_info["inference_mode"],

        "tile_size":
            inference_info["tile_size"],

        "tile_overlap":
            inference_info["tile_overlap"],

        "tile_count":
            inference_info["tile_count"],

        "fallback_reason":
            inference_info["fallback_reason"],

        "direct_oom":
            inference_info["direct_oom"],

        "original_resolution_preserved": True,
    }

    return (
        result,
        image,
        restored_image,
        reference,
    )


def summarize(rows):

    count = len(rows)

    def mean(key):

        return statistics.mean(
            row[key] for row in rows
        )

    def stdev(key):

        if count < 2:
            return 0.0

        return statistics.stdev(
            row[key] for row in rows
        )

    memory_values = [
        row["peak_gpu_allocated_mib"]
        for row in rows
        if row["peak_gpu_allocated_mib"] is not None
    ]

    return {
        "images": count,

        "mean_original_psnr": mean("original_psnr"),

        "mean_restored_psnr": mean("restored_psnr"),

        "mean_delta_psnr": mean("delta_psnr"),

        "std_delta_psnr": stdev("delta_psnr"),

        "mean_original_ssim": mean("original_ssim"),

        "mean_restored_ssim": mean("restored_ssim"),

        "mean_delta_ssim": mean("delta_ssim"),

        "std_delta_ssim": stdev("delta_ssim"),

        "psnr_improved_count": sum(
            row["delta_psnr"] > 0 for row in rows
        ),

        "psnr_degraded_count": sum(
            row["delta_psnr"] < 0 for row in rows
        ),

        "ssim_improved_count": sum(
            row["delta_ssim"] > 0 for row in rows
        ),

        "ssim_degraded_count": sum(
            row["delta_ssim"] < 0 for row in rows
        ),

        "both_improved_count": sum(
            row["delta_psnr"] > 0
            and row["delta_ssim"] > 0
            for row in rows
        ),

        "mean_inference_seconds": mean(
            "inference_seconds"
        ),

        "maximum_gpu_allocated_mib": (
            max(memory_values)
            if memory_values else None
        ),

        "best_scene": max(
            rows,
            key=lambda row: row["delta_psnr"],
        )["scene_group_id"],

        "worst_scene": min(
            rows,
            key=lambda row: row["delta_psnr"],
        )["scene_group_id"],
    }


def write_json(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def write_csv(path, rows):

    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
    )

    parser.add_argument(
        "--max-megapixels",
        type=float,
        default=2.2,
    )

    parser.add_argument(
    "--confirm-rain100h",
    action="store_true",
    )

    parser.add_argument(
        "--selection-report",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    if args.samples < 1:

        raise ValueError(
            "At least one sample is required."
        )

    if args.max_megapixels <= 0:

        raise ValueError(
            "Invalid megapixel limit."
        )

    device = torch.device(args.device)

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError("CUDA unavailable.")

    torch.manual_seed(SEED)

    torch.backends.cudnn.benchmark = False

   
    repo_info = repository_information()

    if args.confirm_rain100h:

        if args.selection_report is None:

            raise ValueError(
                "--selection-report is required "
                "for the confirmation experiment."
            )

        samples = select_confirmation_samples(
            args.selection_report
        )

        checkpoints = [
            CHECKPOINT_DIR / SELECTED_CHECKPOINT
        ]

        if sha256_file(checkpoints[0]) != (
            SELECTED_CHECKPOINT_SHA256
        ):

            raise RuntimeError(
                "Selected checkpoint fingerprint mismatch."
            )

        selection_report = json.loads(
            args.selection_report.read_text(
                encoding="utf-8"
            )
        )

        original_hashes = (
            selection_report["protected_hashes"]
        )

        if original_hashes[str(DEFAULT_MANIFEST)] != (
            sha256_file(DEFAULT_MANIFEST)
        ):

            raise RuntimeError(
                "Dataset manifest changed since "
                "checkpoint selection."
            )

        if selection_report["repository"] != repo_info:

            raise RuntimeError(
                "SWAL repository differs from "
                "the original selection experiment."
            )

        experiment_output_root = (
            CONFIRMATION_OUTPUT_ROOT
        )

    else:

        samples = select_samples(args.samples)

        checkpoints = [
            CHECKPOINT_DIR / name
            for name in CHECKPOINT_NAMES
        ]

        experiment_output_root = OUTPUT_ROOT


    protected_files = [
        DEFAULT_MANIFEST,
        *checkpoints,
    ]

    if args.confirm_rain100h:

        protected_files.extend([
            args.selection_report,

            args.selection_report.parent
            / "selected_samples.json",
        ])

    protected_hashes = {
        str(path): sha256_file(path)
        for path in protected_files
    }

    # Verify all sample sizes before running any models.

    for sample in samples:

        image = read_rgb(sample["image_path"])

        reference = read_rgb(sample["reference_path"])

        if image.size != reference.size:

            raise RuntimeError(
                "Reference dimensions do not match."
            )

        width, height = image.size

        padded_width = ((width + 31) // 32) * 32

        padded_height = ((height + 31) // 32) * 32

        if (
            padded_width * padded_height
            / 1_000_000
            > args.max_megapixels
        ):

            if args.confirm_rain100h:

                print(
                    f"[PREFLIGHT] "
                    f"{sample['scene_group_id']} | "
                    f"{width}x{height} | "
                    f"Tiled inference required.",
                    flush=True,
                )

            else:

                raise RuntimeError(
                    f"Scene exceeds direct inference limit: "
                    f"{sample['scene_group_id']}"
                )

    output = experiment_output_root / datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
    )
    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_json(
        output / "selected_samples.json",
        samples,
    )

    all_results = []

    summaries = []

    report = {
        "status": "in_progress",

        "device": str(device),

        "seed": SEED,

        "sample_count": len(samples),

        "checkpoint_count": len(checkpoints),

        "repository": repo_info,

        "protected_hashes": protected_hashes,

        "training_performed": False,

        "test_split_used": False,

        "full_resolution": True,

        "excluded_preliminary_scene": "medium_804",
    }

    start_total = time.perf_counter()

    print("=" * 65)

    print("PHASE II - SWAL CHECKPOINT COMPARISON")

    print("=" * 65)

    print("Device:", device)

    print("Validation scenes:", len(samples))

    print("Checkpoints:", len(checkpoints))

    print(
        "Total restoration operations:",
        len(samples) * len(checkpoints),
    )

    print("Training: DISABLED")

    try:

        for checkpoint in checkpoints:

            name = checkpoint.stem

            print(f"\nCHECKPOINT: {name}")

            model = load_swal_model(
                checkpoint,
                device=device,
                expected_sha256=protected_hashes[
                    str(checkpoint)
                ],
            )

            # Warm-up excluded from measured results.

            warmup = torch.rand(
                1, 3, 128, 128,
                device=device,
            )

            forward_restoration(model, warmup)

            synchronize(device)

            del warmup

            rows = []

            best_score = float("-inf")

            worst_score = float("inf")

            model_output = output / name

            model_output.mkdir()

            for index, sample in enumerate(
                samples,
                start=1,
            ):

                row, image, restored, reference = (
                    evaluate_sample(
                        model,
                        sample,
                        device,
                        args.max_megapixels,
                        allow_tiled=args.confirm_rain100h,
                    )
                )

                row = {
                    "checkpoint": name,
                    **row,
                }

                rows.append(row)

                all_results.append(row)

                score = row["delta_psnr"]

                if score > best_score:

                    best_score = score

                    create_comparison(
                        image,
                        restored,
                        reference,
                    ).save(
                        model_output / "best_comparison.png"
                    )

                if score < worst_score:

                    worst_score = score

                    create_comparison(
                        image,
                        restored,
                        reference,
                    ).save(
                        model_output / "worst_comparison.png"
                    )

                print(
                    f"[{index}/{len(samples)}] "
                    f"{sample['scene_group_id']} | "
                    f"Mode={row['inference_mode']} | "
                    f"Tiles={row['tile_count']} | "
                    f"PSNR={row['restored_psnr']:.3f} | "
                    f"Delta={row['delta_psnr']:+.3f} | "
                    f"SSIM={row['restored_ssim']:.4f}",
                    flush=True,
                )

                write_csv(
                    output / "per_image_results.csv",
                    all_results,
                )

            direct_rows = [
                row for row in rows
                if row["inference_mode"] == "direct"
            ]

            tiled_rows = [
                row for row in rows
                if row["inference_mode"] == "tiled"
            ]

            summary = {
                "checkpoint": name,

                **summarize(rows),

                "direct_images": len(direct_rows),

                "tiled_images": len(tiled_rows),

                "cuda_oom_fallbacks": sum(
                    row["direct_oom"]
                    for row in rows
                ),

                "total_forward_passes": sum(
                    row["tile_count"]
                    for row in rows
                ),

                "mean_direct_seconds": (
                    statistics.mean(
                        row["inference_seconds"]
                        for row in direct_rows
                    )
                    if direct_rows else None
                ),

                "mean_tiled_seconds": (
                    statistics.mean(
                        row["inference_seconds"]
                        for row in tiled_rows
                    )
                    if tiled_rows else None
                ),

                "mean_direct_delta_psnr": (
                    statistics.mean(
                        row["delta_psnr"]
                        for row in direct_rows
                    )
                    if direct_rows else None
                ),

                "mean_tiled_delta_psnr": (
                    statistics.mean(
                        row["delta_psnr"]
                        for row in tiled_rows
                    )
                    if tiled_rows else None
                ),
            }

            summaries.append(summary)

            write_json(
                model_output / "summary.json",
                summary,
            )

            write_csv(
                output / "checkpoint_comparison.csv",
                summaries,
            )

            print(
                json.dumps(summary, indent=2)
            )

            # Release this model before loading the next.

            del model

            gc.collect()

            if device.type == "cuda":

                torch.cuda.empty_cache()

        report["status"] = "completed"

    except Exception as error:

        report["status"] = "failed"

        report["error"] = str(error)

        raise

    finally:

        report["completed_restorations"] = len(
            all_results
        )

        report["summaries"] = summaries

        report["elapsed_seconds"] = (
            time.perf_counter() - start_total
        )

        report["protected_files_preserved"] = all(
            sha256_file(path) == expected_hash

            for path, expected_hash
            in protected_hashes.items()
        )

        report["repository_preserved"] = (
            repository_information() == repo_info
        )

        if not (
            report["protected_files_preserved"]
            and report["repository_preserved"]
        ):

            report["status"] = "integrity_failure"

        report["limitations"] = [
            "Development validation scenes only.",

            "Medium Rain images are synthetically interpolated.",

            "No independent final test evaluation.",

            (
                "Adaptive direct or tiled inference "
                "at original resolution."
                if args.confirm_rain100h
                else "Direct inference only."
            ),

            "Tiled predictions may differ from direct "
            "full-image predictions.",

            "Tile configuration requires comparative "
            "restoration quality evaluation.",

            "New inference timings include tensor transfers "
            "and adaptive reconstruction overhead, but "
            "exclude model loading and reference metrics.",

            "Direct and tiled subsets contain different "
            "scenes and are not a controlled quality comparison.",
        ]

        report["experiment_type"] = (
            "medium_confirmation"
            if args.confirm_rain100h
            else "checkpoint_selection"
        )

        report["selection_report"] = (
            str(args.selection_report.resolve())
            if args.selection_report is not None
            else None
        )

        report["excluded_selection_scenes"] = (
            20 if args.confirm_rain100h else 0
        )

        report["independent_test_evaluation"] = False

        report["restoration_strategy"] = (
            "adaptive_direct_or_tiled"
            if args.confirm_rain100h
            else "direct_only"
        )

        report["max_direct_megapixels"] = (
            args.max_megapixels
        )

        report["tile_size"] = DEFAULT_TILE_SIZE

        report["tile_overlap"] = DEFAULT_OVERLAP

        report["resizing_performed"] = False

        report["original_resolution_preserved"] = True

        write_json(
            output / "evaluation_report.json",
            report,
        )

        print("\nOutput directory:", output)

        print(
            "Completed restorations:",
            len(all_results),
        )

        print("Status:", report["status"])

    if report["status"] != "completed":

        raise SystemExit(1)


if __name__ == "__main__":

    main()
