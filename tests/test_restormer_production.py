from unittest.mock import patch
from threading import RLock
import torch
import pytest
from vision.deraining.restormer_production import ProductionRestormer, PRIMARY, FALLBACK
from vision.deraining.phase2_adapters import LegacyRestorer


def instance(device):
    # No real checkpoints or CUDA calls required.
    obj = ProductionRestormer.__new__(ProductionRestormer)
    obj._lock = RLock()
    obj.device = torch.device(device)
    obj.tile_size, obj.overlap = PRIMARY
    return obj


def fake_result(obj, image):
    return {"image": image, "metadata": {
        "tile_size": obj.tile_size, "tile_overlap": obj.overlap,
        "peak_gpu_allocated_mib": 100.0, "peak_gpu_reserved_mib": 120.0}}


def test_primary():
    obj = instance("cpu")
    with patch.object(ProductionRestormer, "load", return_value=0.2), \
         patch.object(LegacyRestorer, "restore", fake_result):
        r = obj.restore("image")
    assert r["image"] == "image"
    assert r["metadata"]["tile_size"] == 192
    assert not r["metadata"]["cuda_oom_fallback"]
    assert r["metadata"]["model_load_seconds"] == 0.2


def test_cuda_fallback():
    obj = instance("cuda")
    calls = []
    def attempt(self, image):
        calls.append((self.tile_size, self.overlap))
        if len(calls) == 1:
            raise torch.OutOfMemoryError("simulated")
        return fake_result(self, image)
    with patch.object(ProductionRestormer, "load", return_value=0), \
         patch.object(LegacyRestorer, "restore", attempt), \
         patch("torch.cuda.max_memory_allocated", return_value=400*2**20), \
         patch("torch.cuda.max_memory_reserved", return_value=500*2**20), \
         patch("torch.cuda.empty_cache"):
        r = obj.restore("image")
    assert calls == [PRIMARY, FALLBACK]
    assert r["metadata"]["cuda_oom_fallback"]
    assert r["metadata"]["tile_size"] == 128
    assert r["metadata"]["peak_gpu_allocated_mib"] == 400
    assert (obj.tile_size, obj.overlap) == PRIMARY


@pytest.mark.parametrize("device,exception", [
    ("cpu", torch.OutOfMemoryError), ("cuda", ValueError)])
def test_unrelated_errors_propagate(device, exception):
    obj = instance(device)
    with patch.object(ProductionRestormer, "load", return_value=0), \
         patch.object(LegacyRestorer, "restore", side_effect=exception("test")) as f:
        with pytest.raises(exception):
            obj.restore("image")
    assert f.call_count == 1
    assert (obj.tile_size, obj.overlap) == PRIMARY


def test_second_oom_propagates():
    obj = instance("cuda")
    with patch.object(ProductionRestormer, "load", return_value=0), \
         patch.object(LegacyRestorer, "restore", side_effect=torch.OutOfMemoryError("test")) as f, \
         patch("torch.cuda.max_memory_allocated", return_value=0), \
         patch("torch.cuda.max_memory_reserved", return_value=0), \
         patch("torch.cuda.empty_cache"):
        with pytest.raises(torch.OutOfMemoryError):
            obj.restore("image")
    assert f.call_count == 2
    assert (obj.tile_size, obj.overlap) == PRIMARY
