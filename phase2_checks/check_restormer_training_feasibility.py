
"""
Phase II Restormer selective fine-tuning feasibility.

Measures:
- Trainable parameter counts
- Forward propagation
- L1 loss calculation
- Backward propagation
- AdamW optimizer updates
- GPU allocated and reserved memory
- Frozen parameter integrity

Uses synthetic tensors only.

No trained checkpoint is saved.
Existing checkpoints are never modified.
"""

import argparse
import gc
import hashlib
import json
import math
import statistics
import time

from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from vision.deraining.restormer_adapter import (
    load_model,
    CHECKPOINT,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FINETUNED_CHECKPOINT = ROOT / (
    "outputs/restormer/finetune/"
    "20261030_210003_966091/best.pt"
)

EXPECTED_OFFICIAL_HASH = (
    "225ed9acf80b3527d7080e5182918f642"
    "a23a78ef8593ad700b7e924bd660681"
)

EXPECTED_FINETUNED_HASH = (
    "cc43ddf709a61d28c10b8cdda9dcdfed1"
    "ef9bdd3c487a49f5c7e6f609e4f6d7f"
)

EXPECTED_TOTAL = 26_126_644

EXPECTED_TRAINABLE = {
    "FT1": 2_592,
    "FT2": 120_463,
    "FT3": 238_334,
}


# ============================================================
# FILE INTEGRITY
# ============================================================

def sha256_file(path):

    with Path(path).open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def verify_checkpoints():

    protected = {
        str(CHECKPOINT): EXPECTED_OFFICIAL_HASH,
        str(FINETUNED_CHECKPOINT):
            EXPECTED_FINETUNED_HASH,
    }

    for path, expected in protected.items():

        actual = sha256_file(path)

        if actual != expected:

            raise RuntimeError(
                f"Checkpoint fingerprint mismatch: {path}"
            )

        print(
            f"[PASS] Checkpoint verified: {path}",
            flush=True,
        )

    return protected


# ============================================================
# MEMORY UTILITIES
# ============================================================

def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize(device)


def clear_memory(device):

    gc.collect()

    if device.type == "cuda":

        torch.cuda.empty_cache()

        synchronize(device)


def memory_statistics(device):

    if device.type != "cuda":

        return {
            "peak_allocated_mib": None,
            "peak_reserved_mib": None,
            "allocated_mib": None,
            "reserved_mib": None,
        }

    return {
        "peak_allocated_mib":
            torch.cuda.max_memory_allocated(
                device
            ) / 2**20,

        "peak_reserved_mib":
            torch.cuda.max_memory_reserved(
                device
            ) / 2**20,

        "allocated_mib":
            torch.cuda.memory_allocated(
                device
            ) / 2**20,

        "reserved_mib":
            torch.cuda.memory_reserved(
                device
            ) / 2**20,
    }


# ============================================================
# MODEL LOADING
# ============================================================

def load_starting_model(device):

    # Load the architecture on CPU first.
    model = load_model(
        torch.device("cpu")
    )

    checkpoint = torch.load(
        FINETUNED_CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["params"],
        strict=True,
    )

    del checkpoint

    # Keep the same module behaviour as Phase I.
    # eval() does not disable gradient calculation.
    model.eval()

    return model.to(
        device=device,
        dtype=torch.float32,
    )


# ============================================================
# SELECTIVE LAYER UNFREEZING
# ============================================================

def configure_trainable_layers(
    model,
    configuration,
):

    for parameter in model.parameters():

        parameter.requires_grad_(False)

    blocks = list(
        model.refinement.children()
    )

    if len(blocks) != 4:

        raise RuntimeError(
            "Unexpected refinement architecture."
        )

    selected_modules = [model.output]

    if configuration == "FT2":

        selected_modules.append(
            blocks[-1]
        )

    elif configuration == "FT3":

        selected_modules.extend(
            blocks[-2:]
        )

    elif configuration != "FT1":

        raise ValueError(
            f"Unknown configuration: {configuration}"
        )

    for module in selected_modules:

        for parameter in module.parameters():

            parameter.requires_grad_(True)

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()

        for parameter in model.parameters()

        if parameter.requires_grad
    )

    if total != EXPECTED_TOTAL:

        raise RuntimeError(
            "Unexpected total parameter count."
        )

    if trainable != EXPECTED_TRAINABLE[
        configuration
    ]:

        raise RuntimeError(
            "Unexpected trainable parameter count."
        )

    return {
        "total_parameters": total,

        "trainable_parameters": trainable,

        "frozen_parameters": total - trainable,

        "trainable_percentage":
            100 * trainable / total,

        "trainable_names": [

            name

            for name, parameter
            in model.named_parameters()

            if parameter.requires_grad
        ],
    }


# ============================================================
# PARAMETER INTEGRITY CHECKS
# ============================================================

def parameter_fingerprint(
    model,
    trainable,
):

    digest = hashlib.sha256()

    with torch.no_grad():

        for name, parameter in (
            model.named_parameters()
        ):

            if parameter.requires_grad != trainable:

                continue

            digest.update(
                name.encode("utf-8")
            )

            values = (
                parameter.detach()
                .cpu()
                .contiguous()
                .numpy()
            )

            digest.update(
                values.tobytes()
            )

    return digest.hexdigest()


# ============================================================
# SYNTHETIC TRAINING INPUT
# ============================================================

def create_synthetic_pair(
    patch_size,
    batch_size,
    device,
    seed,
):

    generator = torch.Generator(
        device="cpu"
    )

    generator.manual_seed(seed)

    clean = torch.rand(
        batch_size,
        3,
        patch_size,
        patch_size,
        generator=generator,
    )

    noise = torch.randn(
        clean.shape,
        generator=generator,
    )

    rainy = (
        clean + 0.08 * noise
    ).clamp(0, 1)

    return (
        rainy.to(device),
        clean.to(device),
    )


# ============================================================
# SINGLE FEASIBILITY EXPERIMENT
# ============================================================

def run_experiment(
    configuration,
    patch_size,
    batch_size,
    steps,
    device,
    learning_rate,
):

    clear_memory(device)

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )

    model = None
    optimizer = None
    rainy = None
    clean = None
    prediction = None
    loss = None
    trainable_parameters = None

    row = {
        "configuration": configuration,
        "patch_size": patch_size,
        "batch_size": batch_size,
        "requested_steps": steps,
        "completed_steps": 0,
        "status": "pending",
        "device": str(device),
        "precision": "float32",
        "learning_rate": learning_rate,
        "parameters": None,
        "step_results": [],
        "mean_step_seconds": None,
        "median_step_seconds": None,
        "peak_allocated_mib": None,
        "peak_reserved_mib": None,
        "frozen_parameters_preserved": None,
        "trainable_parameters_changed": None,
        "checkpoint_saved": False,
        "error": None,
    }

    try:

        model = load_starting_model(
            device
        )

        row["parameters"] = (
            configure_trainable_layers(
                model,
                configuration,
            )
        )

        frozen_before = parameter_fingerprint(
            model,
            trainable=False,
        )

        trainable_before = parameter_fingerprint(
            model,
            trainable=True,
        )

        trainable_parameters = [

            parameter

            for parameter in model.parameters()

            if parameter.requires_grad
        ]

        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=learning_rate,
            weight_decay=1e-4,
            foreach=False,
        )

        rainy, clean = create_synthetic_pair(
            patch_size,
            batch_size,
            device,
            seed=42,
        )

        synchronize(device)

        if device.type == "cuda":

            torch.cuda.reset_peak_memory_stats(
                device
            )

        for step in range(1, steps + 1):

            optimizer.zero_grad(
                set_to_none=True
            )

            synchronize(device)

            step_start = time.perf_counter()

            # Forward propagation.
            forward_start = time.perf_counter()

            prediction = model(rainy)

            synchronize(device)

            forward_seconds = (
                time.perf_counter()
                - forward_start
            )

            if prediction.shape != clean.shape:

                raise RuntimeError(
                    "Output shape does not match target."
                )

            if not torch.isfinite(
                prediction
            ).all().item():

                raise RuntimeError(
                    "Non-finite model output."
                )

            # L1 restoration loss.
            loss = F.l1_loss(
                prediction,
                clean,
            )

            loss_value = float(
                loss.detach().item()
            )

            if not math.isfinite(
                loss_value
            ):

                raise RuntimeError(
                    "Non-finite training loss."
                )

            # Backward propagation.
            synchronize(device)

            backward_start = time.perf_counter()

            loss.backward()

            synchronize(device)

            backward_seconds = (
                time.perf_counter()
                - backward_start
            )

            # Verify gradient behaviour.
            for name, parameter in (
                model.named_parameters()
            ):

                if parameter.requires_grad:

                    if parameter.grad is None:

                        raise RuntimeError(
                            f"Missing gradient: {name}"
                        )

                    if not torch.isfinite(
                        parameter.grad
                    ).all().item():

                        raise RuntimeError(
                            f"Non-finite gradient: {name}"
                        )

                elif parameter.grad is not None:

                    raise RuntimeError(
                        f"Frozen parameter has gradient: {name}"
                    )

            gradient_norm = float(

                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    max_norm=1.0,
                    error_if_nonfinite=True,
                ).item()
            )

            # Optimizer update.
            synchronize(device)

            optimizer_start = time.perf_counter()

            optimizer.step()

            synchronize(device)

            optimizer_seconds = (
                time.perf_counter()
                - optimizer_start
            )

            step_seconds = (
                time.perf_counter()
                - step_start
            )

            current_memory = (
                memory_statistics(device)
            )

            step_result = {
                "step": step,

                "loss": loss_value,

                "gradient_norm":
                    gradient_norm,

                "forward_seconds":
                    forward_seconds,

                "backward_seconds":
                    backward_seconds,

                "optimizer_seconds":
                    optimizer_seconds,

                "step_seconds":
                    step_seconds,

                **current_memory,
            }

            row["step_results"].append(
                step_result
            )

            row["completed_steps"] = step

            print(
                f"{configuration} | "
                f"Patch {patch_size} | "
                f"Step {step}/{steps} | "
                f"Loss={loss_value:.6f} | "
                f"Time={step_seconds:.3f}s | "
                f"Peak VRAM="
                f"{current_memory['peak_allocated_mib']}",
                flush=True,
            )

            # Release this step's graph.
            prediction = None
            loss = None

        # Verify that frozen parameters did not change.
        frozen_after = parameter_fingerprint(
            model,
            trainable=False,
        )

        trainable_after = parameter_fingerprint(
            model,
            trainable=True,
        )

        row["frozen_parameters_preserved"] = (
            frozen_before == frozen_after
        )

        row["trainable_parameters_changed"] = (
            trainable_before != trainable_after
        )

        if not row[
            "frozen_parameters_preserved"
        ]:

            raise RuntimeError(
                "Frozen parameters were modified."
            )

        if not row[
            "trainable_parameters_changed"
        ]:

            raise RuntimeError(
                "Trainable parameters did not update."
            )

        timings = [

            result["step_seconds"]

            for result in row["step_results"]
        ]

        row["mean_step_seconds"] = (
            statistics.mean(timings)
        )

        row["median_step_seconds"] = (
            statistics.median(timings)
        )

        final_memory = memory_statistics(
            device
        )

        row["peak_allocated_mib"] = (
            final_memory["peak_allocated_mib"]
        )

        row["peak_reserved_mib"] = (
            final_memory["peak_reserved_mib"]
        )

        row["status"] = "completed"

    except torch.OutOfMemoryError as exc:

        if device.type != "cuda":

            raise

        row["status"] = "cuda_oom"

        row["error"] = str(exc)

        current_memory = memory_statistics(
            device
        )

        row["peak_allocated_mib"] = (
            current_memory["peak_allocated_mib"]
        )

        row["peak_reserved_mib"] = (
            current_memory["peak_reserved_mib"]
        )

        print(
            f"[OOM] {configuration} "
            f"with patch {patch_size}",
            flush=True,
        )

    finally:

        # Discard all temporary updates.
        prediction = None
        loss = None
        optimizer = None
        trainable_parameters = None
        rainy = None
        clean = None
        model = None

        clear_memory(device)

    return row


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--configs",
        nargs="+",
        choices=["FT1", "FT2", "FT3"],
        default=["FT1", "FT2", "FT3"],
    )

    parser.add_argument(
        "--patches",
        nargs="+",
        type=int,
        default=[64, 128],
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
    )

    args = parser.parse_args()

    if any(
        size < 32 or size % 8
        for size in args.patches
    ):

        parser.error(
            "Patch sizes must be >=32 "
            "and divisible by 8."
        )

    if args.batch_size < 1:

        parser.error(
            "Batch size must be positive."
        )

    if args.steps < 1:

        parser.error(
            "Steps must be positive."
        )

    if not math.isfinite(args.lr) or not (
        0 < args.lr <= 1e-3
    ):

        parser.error(
            "Invalid learning rate."
        )

    device = torch.device(
        args.device
    )

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA is unavailable."
        )

    torch.manual_seed(42)

    torch.backends.cudnn.benchmark = False

    protected = verify_checkpoints()

    configurations = list(
        dict.fromkeys(args.configs)
    )

    patches = sorted(
        set(args.patches)
    )

    output = (

        ROOT

        / "outputs"

        / "restormer"

        / "training_feasibility"

        / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    rows = []

    status = "failed"

    error = None

    expected = (
        len(configurations)
        * len(patches)
    )

    print("\n" + "=" * 65)

    print(
        "RESTORMER TRAINING FEASIBILITY"
    )

    print("=" * 65)

    print("Device:", device)

    print(
        "Configurations:",
        configurations,
    )

    print("Patch sizes:", patches)

    print(
        "Batch size:",
        args.batch_size,
    )

    print(
        "Steps per configuration:",
        args.steps,
    )

    print(
        "Expected experiments:",
        expected,
    )

    print(
        "Synthetic tensors only: Yes"
    )

    if device.type == "cuda":

        free, total = torch.cuda.mem_get_info(
            device
        )

        print(
            "GPU:",
            torch.cuda.get_device_name(device),
        )

        print(
            "Free GPU memory MiB:",
            round(free / 2**20, 2),
        )

        print(
            "Total GPU memory MiB:",
            round(total / 2**20, 2),
        )

    print("=" * 65, flush=True)

    try:

        for patch_size in patches:

            for configuration in configurations:

                result = run_experiment(
                    configuration=configuration,
                    patch_size=patch_size,
                    batch_size=args.batch_size,
                    steps=args.steps,
                    device=device,
                    learning_rate=args.lr,
                )

                rows.append(result)

                result_path = output / (

                    f"{configuration}"

                    f"_patch_{patch_size}.json"
                )

                result_path.write_text(

                    json.dumps(
                        result,
                        indent=2,
                        allow_nan=False,
                    ),

                    encoding="utf-8",
                )

                print(
                    f"[{len(rows)}/{expected}] "
                    f"{configuration} | "
                    f"Patch {patch_size} | "
                    f"Status={result['status']} | "
                    f"Peak allocated="
                    f"{result['peak_allocated_mib']} MiB",
                    flush=True,
                )

        status = "completed"

    except Exception as exc:

        error = repr(exc)

        raise

    finally:

        preserved = all(

            sha256_file(path) == expected_hash

            for path, expected_hash
            in protected.items()
        )

        if not preserved:

            status = "integrity_failure"

        report = {
            "status": status,
            "error": error,
            "device": str(device),
            "torch_version": str(torch.__version__),
            "configurations": configurations,
            "patch_sizes": patches,
            "batch_size": args.batch_size,
            "steps_per_configuration": args.steps,
            "learning_rate": args.lr,
            "expected_experiments": expected,
            "recorded_experiments": len(rows),
            "successful_experiments": sum(
                row["status"] == "completed"
                for row in rows
            ),
            "oom_experiments": sum(
                row["status"] == "cuda_oom"
                for row in rows
            ),
            "protected_checkpoints_preserved":
                preserved,
            "checkpoint_hashes": protected,
            "synthetic_data_only": True,
            "optimizer_updates_performed": any(
                row["completed_steps"] > 0
                for row in rows
            ),
            "dataset_training_performed": False,
            "validation_data_used": False,
            "test_data_used": False,
            "checkpoint_saved": False,
            "results": rows,
        }

        report_path = output / "report.json"

        report_path.write_text(

            json.dumps(
                report,
                indent=2,
                allow_nan=False,
            ),

            encoding="utf-8",
        )

        print("\n" + "=" * 65)

        print(
            "TRAINING FEASIBILITY COMPLETE"
        )

        print("=" * 65)

        print(
            "Successful experiments:",
            report["successful_experiments"],
        )

        print(
            "OOM experiments:",
            report["oom_experiments"],
        )

        print(
            "Checkpoints preserved:",
            preserved,
        )

        print(
            "Checkpoint saved: No"
        )

        print("Output:", output)

        print("Status:", status)

        print("=" * 65, flush=True)

    if status != "completed":

        raise SystemExit(1)


if __name__ == "__main__":

    main()
