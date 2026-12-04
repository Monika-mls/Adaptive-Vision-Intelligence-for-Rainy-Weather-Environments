
"""Reusable pretrained SWAL restoration adapter."""

import gc
import time

from pathlib import Path
from threading import RLock

import torch

from PIL import Image, ImageOps

from torchvision.transforms.functional import (
    to_tensor,
    to_pil_image,
)

from vision.deraining.swal_compat import (
    load_swal_model,
)

from vision.deraining.swal_tiled import (
    adaptive_restoration,
)


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CHECKPOINT = (
    ROOT / "checkpoints" / "swal" / "rain100h_best.pth"
)

EXPECTED_SHA256 = (
    "93bc2d7d8d75c352b168f901a0d0ecf334"
    "c5b88c905b40ce28fe6e3f2d626d1c"
)

MAX_DIRECT_MEGAPIXELS = 2.2

PRIMARY_TILE_SIZE = 768
PRIMARY_OVERLAP = 192

FALLBACK_TILE_SIZE = 512
FALLBACK_OVERLAP = 128


class SWALRestorer:

    def __init__(
        self,
        device=None,
        checkpoint_path=DEFAULT_CHECKPOINT,
        expected_sha256=EXPECTED_SHA256,
    ):

        if device is None:

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        if (
            self.device.type == "cuda"
            and not torch.cuda.is_available()
        ):

            raise RuntimeError(
                "CUDA requested but unavailable."
            )

        self.checkpoint_path = Path(
            checkpoint_path
        ).resolve()

        self.expected_sha256 = expected_sha256

        self.model = None

        self._lock = RLock()

    @property
    def is_loaded(self):

        return self.model is not None

    def _synchronize(self):

        if self.device.type == "cuda":

            torch.cuda.synchronize(
                self.device
            )

    def _clear_unused_memory(self):

        gc.collect()

        if self.device.type == "cuda":

            with torch.cuda.device(self.device):

                torch.cuda.empty_cache()

    def load(self):

        with self._lock:

            if self.model is not None:

                return 0.0

            start = time.perf_counter()

            self.model = load_swal_model(
                checkpoint_path=self.checkpoint_path,
                device=self.device,
                expected_sha256=self.expected_sha256,
            )

            self._synchronize()

            return time.perf_counter() - start

    def unload(self):

        with self._lock:

            if self.model is not None:

                self.model = None

            self._clear_unused_memory()

    def __enter__(self):

        self.load()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.unload()

        return False

    def _restore_tensor(
        self,
        tensor,
        force_tiled=False,
    ):

        fallback_required = False

        try:

            restored, metadata = (
                adaptive_restoration(
                    model=self.model,
                    images=tensor,
                    device=self.device,
                    max_direct_megapixels=(
                        MAX_DIRECT_MEGAPIXELS
                    ),
                    tile_size=PRIMARY_TILE_SIZE,
                    overlap=PRIMARY_OVERLAP,
                    force_tiled=force_tiled,
                )
            )

        except torch.OutOfMemoryError:

            if self.device.type != "cuda":

                raise

            fallback_required = True

        # Retry outside the exception block
        # so traceback-held tensors are released.

        if fallback_required:

            self._clear_unused_memory()

            restored, metadata = (
                adaptive_restoration(
                    model=self.model,
                    images=tensor,
                    device=self.device,
                    max_direct_megapixels=(
                        MAX_DIRECT_MEGAPIXELS
                    ),
                    tile_size=FALLBACK_TILE_SIZE,
                    overlap=FALLBACK_OVERLAP,
                    force_tiled=True,
                )
            )

            metadata["fallback_reason"] = (
                "cuda_oom_retry_smaller_tiles"
            )

        metadata["smaller_tile_retry"] = (
            fallback_required
        )

        return restored, metadata

    def restore(
        self,
        image,
        force_tiled=False,
    ):

        if not isinstance(image, Image.Image):

            raise TypeError(
                "Expected a PIL image."
            )

        with self._lock:

            total_start = time.perf_counter()

            image = ImageOps.exif_transpose(
                image
            ).convert("RGB")

            original_size = image.size

            was_loaded = self.is_loaded

            load_seconds = self.load()

            if self.device.type == "cuda":

                torch.cuda.reset_peak_memory_stats(
                    self.device
                )

            tensor = to_tensor(
                image
            ).unsqueeze(0)

            self._synchronize()

            start = time.perf_counter()

            restored, metadata = (
                self._restore_tensor(
                    tensor,
                    force_tiled=force_tiled,
                )
            )

            self._synchronize()

            inference_seconds = (
                time.perf_counter() - start
            )

            if restored.shape != tensor.shape:

                raise RuntimeError(
                    "Restored tensor dimensions changed."
                )

            if not torch.isfinite(restored).all():

                raise RuntimeError(
                    "Non-finite restoration output."
                )

            restored_image = to_pil_image(
                restored[0].cpu().clamp(0, 1)
            )

            if restored_image.size != original_size:

                raise RuntimeError(
                    "Restored image dimensions changed."
                )

            peak_allocated = None
            peak_reserved = None

            if self.device.type == "cuda":

                peak_allocated = (
                    torch.cuda.max_memory_allocated(
                        self.device
                    ) / 1024**2
                )

                peak_reserved = (
                    torch.cuda.max_memory_reserved(
                        self.device
                    ) / 1024**2
                )

            metadata.update({

                "model": "swal",

                "architecture": "SWAL Generator",

                "checkpoint": str(
                    self.checkpoint_path
                ),

                "checkpoint_sha256":
                    self.expected_sha256,

                "device": str(self.device),

                "precision": "float32",

                "original_size": list(
                    original_size
                ),

                "restored_size": list(
                    restored_image.size
                ),

                "model_already_loaded":
                    was_loaded,

                "model_load_seconds":
                    load_seconds,

                "inference_seconds":
                    inference_seconds,

                "peak_gpu_allocated_mib":
                    peak_allocated,

                "peak_gpu_reserved_mib":
                    peak_reserved,

                "resizing_performed": False,

                "reference_metrics_computed":
                    False,

                "training_performed": False,
            })

            metadata["total_seconds"] = (
                time.perf_counter() - total_start
            )

            return {
                "image": restored_image,
                "metadata": metadata,
            }
