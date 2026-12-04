
"""Pretrained SWAL generator loading and inference compatibility."""

import hashlib
import importlib.util
import subprocess

from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import scipy.io as sio


ROOT = Path(__file__).resolve().parents[2]

REPOSITORY = ROOT / "external_models" / "SWAL"

NETWORK_SOURCE = REPOSITORY / "networks.py"

WAVELET_FILE = REPOSITORY / "model" / "wavelet.mat"

DEFAULT_CHECKPOINT_DIR = ROOT / "checkpoints" / "swal"

ALIGNMENT = 32

DEFAULT_NGF = 16


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def repository_information():

    if not NETWORK_SOURCE.is_file():

        raise FileNotFoundError(
            f"SWAL architecture not found: {NETWORK_SOURCE}"
        )

    if not WAVELET_FILE.is_file():

        raise FileNotFoundError(
            f"SWAL wavelet filters not found: {WAVELET_FILE}"
        )

    commit = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPOSITORY),
            "rev-parse",
            "HEAD",
        ],
        text=True,
    ).strip()

    status = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPOSITORY),
            "status",
            "--short",
            "--untracked-files=no",
        ],
        text=True,
    ).strip()

    if status:

        raise RuntimeError(
            "SWAL tracked source files have been modified."
        )

    return {
        "repository": str(REPOSITORY),

        "commit": commit,

        "working_tree": "clean",

        "network_source_sha256":
            sha256_file(NETWORK_SOURCE),

        "wavelet_file_sha256":
            sha256_file(WAVELET_FILE),
    }


def verify_wavelet_file():

    if not WAVELET_FILE.is_file():

        raise FileNotFoundError(
            WAVELET_FILE
        )

    coefficients = sio.loadmat(
        str(WAVELET_FILE)
    )

    if "rec2" not in coefficients:

        raise RuntimeError(
            "Required rec2 wavelet coefficients missing."
        )

    filters = torch.as_tensor(
        coefficients["rec2"]
    )

    if (
        filters.ndim != 4
        or filters.shape[0] < 4
        or tuple(filters.shape[1:]) != (1, 2, 2)
    ):

        raise RuntimeError(
            f"Unexpected wavelet filter shape: "
            f"{tuple(filters.shape)}"
        )

    if not torch.isfinite(filters).all():

        raise RuntimeError(
            "Wavelet filters contain non-finite values."
        )

    return {
        "path": str(WAVELET_FILE),

        "rec2_shape": list(filters.shape),

        "dtype": str(filters.dtype),

        "sha256": sha256_file(WAVELET_FILE),
    }


def load_upstream_module():

    repository_information()

    verify_wavelet_file()

    # Import the upstream source under a unique name.
    spec = importlib.util.spec_from_file_location(
        "adaptive_vision_swal_networks",
        NETWORK_SOURCE,
    )

    if spec is None or spec.loader is None:

        raise RuntimeError(
            "Unable to import SWAL architecture."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(module)

    for name in (
        "Generator",
        "WaveletTransform",
    ):

        if not hasattr(module, name):

            raise RuntimeError(
                f"Missing upstream class: {name}"
            )

    # Preserve the original class identity.
    original_transform = module.WaveletTransform

    # Save the original constructor.
    original_init = original_transform.__init__

    def absolute_path_init(
        self,
        scale=1,
        dec=True,
        params_path="model/wavelet.mat",
        transpose=True,
        cdim=3,
    ):

        # Replace the relative path with the
        # absolute path to the official filter file.
        if params_path == "model/wavelet.mat":

            params_path = str(
                WAVELET_FILE.resolve()
            )

        # Invoke the original constructor directly.
        original_init(
            self,
            scale=scale,
            dec=dec,
            params_path=params_path,
            transpose=transpose,
            cdim=cdim,
        )

    # Replace only the constructor.
    # Do NOT replace the WaveletTransform class.
    original_transform.__init__ = absolute_path_init

    return module

def extract_generator_state(checkpoint):

    if not isinstance(checkpoint, Mapping):

        raise TypeError(
            "Checkpoint must contain a state dictionary."
        )

    if "G" in checkpoint:

        state = checkpoint["G"]

    elif "state_dict" in checkpoint:

        state = checkpoint["state_dict"]

    elif "model_state_dict" in checkpoint:

        state = checkpoint["model_state_dict"]

    else:

        state = checkpoint

    if not isinstance(state, Mapping) or not state:

        raise ValueError(
            "Empty or invalid generator state dictionary."
        )

    if not all(
        isinstance(key, str)
        and torch.is_tensor(value)

        for key, value in state.items()
    ):

        raise ValueError(
            "Generator state must contain named tensors."
        )

    state = dict(state)

    # Support uniform prefixes produced by
    # DataParallel or generator wrappers.

    for _ in range(3):

        removed_prefix = False

        for prefix in ("module.", "G."):

            if all(
                key.startswith(prefix)
                for key in state
            ):

                state = {
                    key[len(prefix):]: value

                    for key, value in state.items()
                }

                removed_prefix = True

                break

        if not removed_prefix:

            break

    for name, value in state.items():

        if not torch.isfinite(value).all():

            raise RuntimeError(
                f"Non-finite checkpoint tensor: {name}"
            )

    return state


def load_swal_model(
    checkpoint_path,
    device="cpu",
    ngf=DEFAULT_NGF,
    expected_sha256=None,
):

    checkpoint_path = Path(
        checkpoint_path
    ).resolve()

    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            checkpoint_path
        )

    device = torch.device(device)

    if device.type == "cuda":

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA unavailable."
            )

    if not isinstance(ngf, int) or ngf < 1:

        raise ValueError(
            "Invalid generator channel configuration."
        )

    original_hash = sha256_file(
        checkpoint_path
    )

    if (
        expected_sha256 is not None
        and original_hash.lower()
        != expected_sha256.lower()
    ):

        raise RuntimeError(
            "Checkpoint SHA-256 mismatch."
        )

    module = load_upstream_module()

    # Instantiate the generator only.
    # No discriminator is required.

    model = module.Generator(
        ngf=ngf
    )

    checkpoint = torch.load(
        checkpoint_path,

        map_location="cpu",

        weights_only=True,
    )

    state = extract_generator_state(
        checkpoint
    )

    # Never silently accept missing weights.

    model.load_state_dict(
        state,
        strict=True,
    )

    for parameter in model.parameters():

        parameter.requires_grad_(False)

    model = model.to(
        device=device,
        dtype=torch.float32,
    ).eval()

    if sha256_file(checkpoint_path) != original_hash:

        raise RuntimeError(
            "Checkpoint changed during loading."
        )

    return model


def validate_image_tensor(images):

    if not torch.is_tensor(images):

        raise TypeError(
            "Expected a PyTorch tensor."
        )

    if (
        images.ndim != 4
        or images.shape[0] < 1
        or images.shape[1] != 3
    ):

        raise ValueError(
            "Expected RGB tensor [N, 3, H, W]."
        )

    if min(images.shape[-2:]) < 1:

        raise ValueError(
            "Invalid image dimensions."
        )

    if not torch.is_floating_point(images):

        raise ValueError(
            "Image tensor must be floating point."
        )

    if not torch.isfinite(images).all():

        raise ValueError(
            "Image contains non-finite values."
        )

    if (
        (images < 0).any()
        or (images > 1).any()
    ):

        raise ValueError(
            "Expected image values in [0, 1]."
        )


def pad_to_alignment(
    images,
    alignment=ALIGNMENT,
):

    validate_image_tensor(
        images
    )

    if (
        not isinstance(alignment, int)
        or alignment < 1
    ):

        raise ValueError(
            "Invalid alignment."
        )

    height, width = images.shape[-2:]

    pad_height = (
        -height
    ) % alignment

    pad_width = (
        -width
    ) % alignment

    # Reflection padding is preferred.
    # Replication supports extremely small inputs.

    if pad_height or pad_width:

        mode = (
            "reflect"

            if (
                pad_height < height
                and pad_width < width
            )

            else "replicate"
        )

        images = F.pad(
            images,

            (
                0,
                pad_width,
                0,
                pad_height,
            ),

            mode=mode,
        )

    return images, (height, width)


def extract_restoration(
    outputs,
    expected_shape,
):

    if not isinstance(
        outputs,
        (tuple, list),
    ):

        raise TypeError(
            "Expected SWAL output sequence."
        )

    if len(outputs) != 3:

        raise ValueError(
            "Expected image, attention maps and features."
        )

    restored = outputs[0]

    if not torch.is_tensor(restored):

        raise TypeError(
            "Restoration output is not a tensor."
        )

    if tuple(restored.shape) != tuple(expected_shape):

        raise RuntimeError(
            f"Unexpected output shape: "
            f"{tuple(restored.shape)}"
        )

    if not torch.isfinite(restored).all():

        raise RuntimeError(
            "Restoration contains non-finite values."
        )

    if (
        (restored < -1e-6).any()
        or (restored > 1.0 + 1e-6).any()
    ):

        raise RuntimeError(
            "Restoration outside expected [0, 1] range."
        )

    return restored


@torch.inference_mode()
def forward_restoration(model, images):

    if model.training:

        raise RuntimeError(
            "SWAL must be in evaluation mode."
        )

    padded, original_size = (
        pad_to_alignment(images)
    )

    outputs = model(padded)

    restored = extract_restoration(
        outputs,
        padded.shape,
    )

    if restored.device != images.device:

        raise RuntimeError(
            "Output device differs from input device."
        )

    height, width = original_size

    restored = restored[
        :, :, :height, :width
    ]

    return restored.clamp(0, 1)


def parameter_summary(model):

    total = sum(
        parameter.numel()

        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()

        for parameter in model.parameters()

        if parameter.requires_grad
    )

    storage = sum(
        parameter.numel()
        * parameter.element_size()

        for parameter in model.parameters()
    )

    return {
        "total_parameters": total,

        "trainable_parameters": trainable,

        "parameter_storage_mib":
            storage / 1024**2,
    }
