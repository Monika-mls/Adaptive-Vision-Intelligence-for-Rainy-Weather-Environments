
import sys
import platform
import shutil
import importlib
from pathlib import Path

import torch
import torchvision


def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def check_system():
    print_section("1. SYSTEM INFORMATION")

    print("Operating System:", platform.system())
    print("Platform:", platform.platform())
    print("Python Version:", sys.version)
    print("Python Executable:", sys.executable)

    total, used, free = shutil.disk_usage(Path.cwd())

    print(f"Total Disk Space: {total / 1024**3:.2f} GB")
    print(f"Free Disk Space: {free / 1024**3:.2f} GB")


def check_pytorch():
    print_section("2. PYTORCH ENVIRONMENT")

    print("PyTorch Version:", torch.__version__)
    print("Torchvision Version:", torchvision.__version__)
    print("CUDA Available:", torch.cuda.is_available())
    print("PyTorch CUDA Version:", torch.version.cuda)

    if torch.cuda.is_available():
        print("GPU Count:", torch.cuda.device_count())

        for i in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(i)

            print(f"\nGPU {i}: {properties.name}")
            print(
                f"Total VRAM: "
                f"{properties.total_memory / 1024**2:.2f} MiB"
            )

        free, total = torch.cuda.mem_get_info()

        print(f"\nCurrent Free VRAM: {free / 1024**2:.2f} MiB")
        print(f"Current Total VRAM: {total / 1024**2:.2f} MiB")

    else:
        print("WARNING: CUDA is unavailable.")


def check_dependencies():
    print_section("3. DEPENDENCY CHECK")

    packages = [
        "torch",
        "torchvision",
        "flask",
        "flask_cors",
        "cv2",
        "PIL",
        "numpy",
        "pandas",
        "skimage",
        "pytest",
        "einops",
        "yaml",
        "torchmetrics",
        "pycocotools",
    ]

    for package in packages:
        try:
            module = importlib.import_module(package)
            version = getattr(module, "__version__", "Available")

            print(f"[OK] {package}: {version}")

        except Exception as error:
            print(f"[CHECK] {package}: {error}")


def check_detection_support():
    print_section("4. OBJECT DETECTION SUPPORT")

    try:
        from torchvision.models.detection import (
            ssdlite320_mobilenet_v3_large,
            SSDLite320_MobileNet_V3_Large_Weights,
            fasterrcnn_mobilenet_v3_large_fpn,
            FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        )

        print("[OK] SSDLite320 is available.")
        print("[OK] Faster R-CNN MobileNetV3 is available.")

        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT

        print("SSDLite Default Weights:", weights)
        print(
            "Category Entries:",
            len(weights.meta["categories"])
        )

        print("No model weights downloaded during this check.")

    except Exception as error:
        print("[FAILED] Detection import check:", error)


def check_nms():
    print_section("5. NON-MAXIMUM SUPPRESSION CHECK")

    from torchvision.ops import nms

    devices = ["cpu"]

    if torch.cuda.is_available():
        devices.append("cuda")

    for device in devices:
        try:
            boxes = torch.tensor(
                [
                    [10, 10, 100, 100],
                    [12, 12, 98, 98],
                    [150, 150, 220, 220],
                ],
                dtype=torch.float32,
                device=device,
            )

            scores = torch.tensor(
                [0.95, 0.85, 0.90],
                dtype=torch.float32,
                device=device,
            )

            result = nms(boxes, scores, 0.5)
            indices = result.cpu().tolist()

            if indices == [0, 2]:
                print(f"[PASS] NMS on {device}: {indices}")
            else:
                print(f"[FAIL] Unexpected output on {device}: {indices}")

        except Exception as error:
            print(f"[FAILED] NMS on {device}: {error}")


def check_checkpoints():
    print_section("6. EXISTING MODEL CHECKPOINTS")

    root = Path.cwd()

    excluded = {
        ".venv",
        "venv",
        ".git",
        "node_modules",
        "__pycache__",
    }

    import os

    count = 0

    for directory, subdirs, files in os.walk(root):
        subdirs[:] = [
            name for name in subdirs
            if name not in excluded
        ]

        for filename in files:
            path = Path(directory) / filename

            if path.suffix.lower() in {
                ".pt", ".pth", ".ckpt", ".safetensors"
            }:
                size = path.stat().st_size / 1024**2

                print(
                    f"{path.relative_to(root)}"
                    f" | {size:.2f} MiB"
                )

                count += 1

    print(f"\nTotal checkpoint files found: {count}")


def main():
    print_section("ADAPTIVE VISION INTELLIGENCE - PHASE II")

    check_system()
    check_pytorch()
    check_dependencies()
    check_detection_support()
    check_nms()
    check_checkpoints()

    print_section("INSPECTION COMPLETE")

    print("Review the results before proceeding.")
    print("No model training was performed.")
    print("No pretrained weights were downloaded.")
    print("No existing checkpoints were modified.")


if __name__ == "__main__":
    main()
