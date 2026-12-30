"""Phase II deployment adapter; historical LegacyRestorer remains unchanged."""
import gc
import hashlib
import time
from pathlib import Path

import torch
from vision.deraining.phase2_adapters import LegacyRestorer

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "outputs/restormer/phase2_extended/20261213_232439_873560/best.pt"
SHA256 = "d56ba9213445a6377cfd6f967ab3bdaac189fa630bdbbc0c45b2664eda954120"
PRIMARY = (192, 24)
FALLBACK = (128, 32)


class ProductionRestormer(LegacyRestorer):
    def __init__(self, device="cuda"):
        super().__init__("restormer", device=device, checkpoint_path=CHECKPOINT)
        self.tile_size, self.overlap = PRIMARY

    def load(self):
        with self._lock:
            if self.is_loaded:
                return 0.0
            with self.checkpoint_path.open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != SHA256:
                raise RuntimeError("Production Restormer checkpoint fingerprint mismatch")
            return super().load()

    def restore(self, image):
        with self._lock:
            start = time.perf_counter()
            # Loading errors are not tile-size errors: let them propagate.
            load_seconds = self.load()
            self.tile_size, self.overlap = PRIMARY
            failed_alloc = failed_reserved = 0.0
            retry = False
            try:
                try:
                    result = super().restore(image)
                except torch.OutOfMemoryError:
                    if self.device.type != "cuda":
                        raise
                    failed_alloc = torch.cuda.max_memory_allocated(self.device) / 2**20
                    failed_reserved = torch.cuda.max_memory_reserved(self.device) / 2**20
                    retry = True
                # Outside except: release the failed attempt's traceback/tensors.
                if retry:
                    gc.collect()
                    torch.cuda.empty_cache()
                    self.tile_size, self.overlap = FALLBACK
                    result = super().restore(image)
                meta = result["metadata"]
                meta.update(
                    checkpoint_sha256=SHA256,
                    checkpoint_variant="FT2 Extended",
                    requested_tile_size=PRIMARY[0],
                    requested_tile_overlap=PRIMARY[1],
                    cuda_oom_fallback=retry,
                    fallback_reason="cuda_out_of_memory" if retry else None,
                    model_load_seconds=load_seconds,
                    total_seconds=time.perf_counter()-start,
                    failed_attempt_peak_allocated_mib=failed_alloc if retry else None,
                    failed_attempt_peak_reserved_mib=failed_reserved if retry else None,
                )
                if retry:
                    meta["peak_gpu_allocated_mib"] = max(failed_alloc, meta["peak_gpu_allocated_mib"])
                    meta["peak_gpu_reserved_mib"] = max(failed_reserved, meta["peak_gpu_reserved_mib"])
                return result
            finally:
                self.tile_size, self.overlap = PRIMARY
