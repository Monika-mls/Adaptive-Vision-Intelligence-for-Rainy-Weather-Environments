"""Live E3 severity inference using the original validation preprocessing."""
import gc
import time
from pathlib import Path
from threading import RLock

import torch


class SeverityPredictor:
    def __init__(self, device='auto'):
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Use CPU or CUDA.')
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable.')
        self.model = None
        self.checkpoint = None
        self._lock = RLock()

    def _sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def load(self):
        from vision.severity_phase2.cache_finetuned_features import load_finetuned_model
        with self._lock:
            if self.model is not None:
                return 0.0
            start = time.perf_counter()
            self.model, self.checkpoint = load_finetuned_model(self.device)
            self._sync()
            return time.perf_counter() - start

    def unload(self):
        with self._lock:
            self.model = None
            self.checkpoint = None
            gc.collect()
            if self.device.type == 'cuda':
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, *args):
        self.unload()
        return False

    @torch.inference_mode()
    def predict(self, image_path, policy='original', manual_model=None):
        from vision.severity.predict import preprocess_image
        from vision.deraining.phase2_policy import select_restoration_policy
        with self._lock:
            start = time.perf_counter()
            batch, _ = preprocess_image(Path(image_path))
            if tuple(batch.shape) != (1, 3, 224, 224) or not torch.isfinite(batch).all():
                raise ValueError('Invalid classifier input tensor.')
            load_seconds = self.load()
            batch = batch.to(self.device)
            self._sync()
            if self.device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(self.device)
            inference_start = time.perf_counter()
            logits = self.model(batch)
            if tuple(logits.shape) != (1, 4) or not torch.isfinite(logits).all():
                raise RuntimeError('Invalid classifier logits.')
            probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
            self._sync()
            inference_seconds = time.perf_counter() - inference_start
            decision = select_restoration_policy(probabilities, policy=policy, manual_model=manual_model)
            return {'decision': decision, 'logits': logits[0].cpu().tolist(),
                    'device': str(self.device), 'model_load_seconds': load_seconds,
                    'inference_seconds': inference_seconds,
                    'total_seconds': time.perf_counter()-start,
                    'peak_gpu_allocated_mib': torch.cuda.max_memory_allocated(self.device)/1024**2 if self.device.type=='cuda' else None,
                    'training_performed': False}
