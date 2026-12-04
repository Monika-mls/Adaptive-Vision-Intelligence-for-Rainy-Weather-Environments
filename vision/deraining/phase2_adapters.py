"""Reusable native-resolution PReNet and fine-tuned Restormer adapters."""
import gc
import time
from pathlib import Path
from threading import RLock

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor
from vision.deraining import prenet_adapter, restormer_adapter, restormer_tiled

ROOT = Path(__file__).resolve().parents[2]
RESTORMER_CHECKPOINT = ROOT / restormer_tiled.DEFAULT_CHECKPOINT

@torch.inference_mode()
def restore_tiles(model, tensor, device, kind, tile_size, overlap):
    if kind not in ('prenet', 'restormer'):
        raise ValueError('Unknown model')
    if tile_size < 32 or tile_size % 8 or not 24 <= overlap < tile_size:
        raise ValueError('Invalid tile configuration')
    if tensor.ndim != 4 or tensor.shape[:2] != (1, 3):
        raise ValueError('Expected one RGB image')
    if model.training:
        raise ValueError('Model must be in evaluation mode')
    if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 1:
        raise ValueError('Invalid input range')
    tensor = tensor.cpu().float()
    h, w = tensor.shape[-2:]
    ys = restormer_tiled.tile_starts(h, tile_size, overlap)
    xs = restormer_tiled.tile_starts(w, tile_size, overlap)
    acc = torch.zeros((3,h,w), dtype=torch.float32)
    weights = torch.zeros((1,h,w), dtype=torch.float32)
    for y in ys:
        for x in xs:
            tile = tensor[:,:,y:y+tile_size,x:x+tile_size].contiguous().to(device)
            th, tw = tile.shape[-2:]
            if kind == 'restormer':
                tile = F.pad(tile,(0,(-tw)%8,0,(-th)%8),mode='replicate')
                pred = model(tile)[...,:th,:tw]
            else:
                pred, stages = model(tile)
                del stages
            if pred.shape != (1,3,th,tw) or not torch.isfinite(pred).all():
                raise RuntimeError('Invalid model output')
            weight = restormer_tiled.blend_weights(th,tw,y,x,h,w,device='cpu')
            acc[:,y:y+th,x:x+tw] += pred[0].clamp(0,1).cpu()*weight
            weights[:,y:y+th,x:x+tw] += weight
            del tile, pred
    if (weights <= 0).any():
        raise RuntimeError('Incomplete tile coverage')
    return (acc/weights).unsqueeze(0).clamp(0,1), len(ys)*len(xs)

class LegacyRestorer:
    def __init__(self, kind, device='cuda', checkpoint_path=None):
        if kind not in ('prenet','restormer'):
            raise ValueError('Unknown model')
        self.kind = kind
        self.device = prenet_adapter.get_device(str(device))
        self.checkpoint_path = Path(checkpoint_path or (prenet_adapter.DEFAULT_CHECKPOINT if kind=='prenet' else RESTORMER_CHECKPOINT)).resolve()
        self.tile_size, self.overlap = (256,64) if kind=='prenet' else (128,32)
        self.model = None
        self._lock = RLock()
    @property
    def is_loaded(self):
        return self.model is not None
    def sync(self):
        if self.device.type=='cuda':
            torch.cuda.synchronize(self.device)
    def load(self):
        with self._lock:
            if self.is_loaded:
                return 0.0
            start = time.perf_counter()
            if self.kind=='prenet':
                model, _ = prenet_adapter.load_prenet(self.checkpoint_path, str(self.device))
            else:
                model = restormer_adapter.load_model(self.device)
                state = torch.load(self.checkpoint_path,map_location='cpu',weights_only=True)
                model.load_state_dict(state['params'],strict=True)
            model.eval().requires_grad_(False)
            self.sync()
            self.model = model
            return time.perf_counter()-start
    def unload(self):
        with self._lock:
            self.model = None
            gc.collect()
            if self.device.type=='cuda':
                torch.cuda.empty_cache()
    def __enter__(self):
        self.load()
        return self
    def __exit__(self,*args):
        self.unload()
    def restore(self,image):
        with self._lock:
            start = time.perf_counter()
            image = ImageOps.exif_transpose(image).convert('RGB')
            load_seconds = self.load()
            tensor = to_tensor(image).unsqueeze(0)
            self.sync()
            if self.device.type=='cuda':
                torch.cuda.reset_peak_memory_stats(self.device)
            t = time.perf_counter()
            result, count = restore_tiles(self.model,tensor,self.device,self.kind,self.tile_size,self.overlap)
            self.sync()
            seconds = time.perf_counter()-t
            # Match the rounding used in the original Phase I adapters.
            pixels = np.rint(result[0].permute(1,2,0).numpy()*255).astype(np.uint8)
            restored = Image.fromarray(pixels)
            assert restored.size == image.size
            return {'image':restored,'metadata':{'model':self.kind,'device':str(self.device),'checkpoint':str(self.checkpoint_path),'original_size':list(image.size),'restored_size':list(restored.size),'inference_mode':'tiled' if count>1 else 'single_tile','tile_size':self.tile_size,'tile_overlap':self.overlap,'tile_count':count,'model_load_seconds':load_seconds,'inference_seconds':seconds,'total_seconds':time.perf_counter()-start,'peak_gpu_allocated_mib':torch.cuda.max_memory_allocated(self.device)/2**20 if self.device.type=='cuda' else None,'peak_gpu_reserved_mib':torch.cuda.max_memory_reserved(self.device)/2**20 if self.device.type=='cuda' else None,'resizing_performed':False,'training_performed':False}}
