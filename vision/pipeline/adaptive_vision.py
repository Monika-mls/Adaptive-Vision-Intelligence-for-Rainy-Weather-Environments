"""Sequential, original-resolution Phase II inference pipeline."""
import gc
import math
import tempfile
import time
from pathlib import Path
from threading import RLock

import torch
from PIL import Image, ImageOps

# Serialize calls within this process, including different pipeline instances.
_PIPELINE_LOCK = RLock()
POLICIES = ('balanced', 'performance', 'assisted', 'original', 'manual')
MODELS = ('bypass', 'prenet', 'swal', 'restormer')


def read_rgb(path):
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert('RGB')


def make_predictor(device):
    from vision.severity_phase2.inference import SeverityPredictor
    return SeverityPredictor(device=device)


def make_restorer(kind, device):

    if kind == "swal":

        from vision.deraining.swal_adapter import (
            SWALRestorer,
        )

        return SWALRestorer(device=device)

    if kind == "restormer":

        from vision.deraining.restormer_production import (
            ProductionRestormer,
        )

        return ProductionRestormer(device=device)

    if kind == "prenet":

        from vision.deraining.phase2_adapters import (
            LegacyRestorer,
        )

        return LegacyRestorer(
            kind="prenet",
            device=device,
        )

    raise ValueError(
        f"Unknown restoration model: {kind}"
    )

def make_detector(variant, device):
    if variant == 'high_tiled':
        from vision.detection.enhanced_detection import make_enhanced_detector
        return make_enhanced_detector(device)
    if variant == 'ssdlite':
        from vision.detection.ssdlite_adapter import SSDLiteDetector
        return SSDLiteDetector(device=device)
    from vision.detection.faster_rcnn_adapter import FasterRCNNDetector
    return FasterRCNNDetector(device=device, variant=variant)


def compare_pair(detector, original, restored, threshold, iou_threshold):
    from vision.detection.detection_comparison import compare_images
    return compare_images(detector, original, restored, threshold, iou_threshold)


def clear_memory(device):
    gc.collect()
    if torch.device(device).type == 'cuda':
        torch.cuda.empty_cache()


def reference_metrics(original, restored, reference):
    # Reuse the paired RGB metric definition from the SWAL experiments.
    from phase2_checks.check_swal_full_resolution import calculate_metrics
    before = calculate_metrics(original, reference)
    after = calculate_metrics(restored, reference)
    a, b = before['psnr_db'], after['psnr_db']
    return {'original': before, 'restored': after,
            'delta_psnr': b-a if a is not None and b is not None else None,
            'delta_ssim': after['ssim']-before['ssim']}


def run_pipeline(image_path, *, reference_path=None, device='cuda',
                 policy='original', manual_model=None, detection=True,
                 detector_variant='high', threshold=0.5, iou_threshold=0.5):
    """Return PIL images separately from a JSON-compatible report."""
    if policy not in POLICIES:
        raise ValueError('Invalid policy')
    if (policy == 'manual' and manual_model not in MODELS) or (policy != 'manual' and manual_model is not None):
        raise ValueError('Select a valid manual model only in manual mode')
    if detector_variant not in ('high','320','ssdlite', 'high_tiled'):
        raise ValueError('Invalid detector variant')
    if any(not math.isfinite(v) or not 0 < v <= 1 for v in (threshold,iou_threshold)):
        raise ValueError('Thresholds must be in (0,1]')
    if device not in ('cpu','cuda'):
        raise ValueError('Expected cpu or cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    with _PIPELINE_LOCK:
        start = time.perf_counter()
        original = read_rgb(image_path)
        reference = read_rgb(reference_path) if reference_path is not None else None
        if reference is not None and reference.size != original.size:
            raise ValueError('Reference dimensions must match input; no automatic resizing')
        report = {'status':'in_progress','source_image':str(Path(image_path).resolve()),
                  'reference_image':str(Path(reference_path).resolve()) if reference_path is not None else None,
                  'device':device,'policy':policy,'image_size':list(original.size),
                  'severity':None,'restoration':None,'detection':None,'reference_metrics':None,
                  'training_performed':False,'independent_test_validated':False,
                  'classifier_settings':{'batch_size':1,'torch_version':str(torch.__version__),
                      'matmul_precision':torch.get_float32_matmul_precision(),
                      'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
                      'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
                      'cudnn_benchmark':torch.backends.cudnn.benchmark,
                      'cudnn_deterministic':torch.backends.cudnn.deterministic}}
        images = {'original':original}
        if reference is not None:
            images['reference'] = reference
        # The path-based classifier ignores EXIF orientation. Feed a lossless
        # normalized RGB copy so every stage sees the same oriented pixels.
        with tempfile.TemporaryDirectory(prefix='avi_severity_') as directory:
            normalized = Path(directory)/'input.png'
            original.save(normalized)
            predictor = make_predictor(device)
            try:
                report['severity'] = predictor.predict(normalized, policy=policy, manual_model=manual_model)
            finally:
                predictor.unload()
                del predictor
                clear_memory(device)
        decision = report['severity']['decision']
        selected = decision['selected_model']
        if decision['status'] == 'manual_required':
            if selected is not None:
                raise RuntimeError('Invalid blocked policy result')
            report.update(status='manual_required', total_seconds=time.perf_counter()-start)
            return {'report':report,'images':images}
        if selected not in MODELS:
            raise RuntimeError('Invalid restoration decision')
        if selected == 'bypass':
            restored = original.copy()
            report['restoration'] = {'model':'bypass','inference_mode':'bypass',
                'original_size':list(original.size),'restored_size':list(restored.size),
                'model_load_seconds':0.0,'inference_seconds':0.0,'resizing_performed':False}
        else:
            restorer = make_restorer(selected,device)
            try:
                result = restorer.restore(original)
                restored = result['image']
                report['restoration'] = result['metadata']
            finally:
                restorer.unload()
                del restorer
                clear_memory(device)
        if not isinstance(restored,Image.Image) or restored.size != original.size or restored.mode != 'RGB':
            raise RuntimeError('Restoration must preserve RGB dimensions')
        images['restored'] = restored
        if reference is not None:
            report['reference_metrics'] = reference_metrics(original,restored,reference)
        if detection:
            detector = make_detector(detector_variant,device)
            try:
                detector.warmup(iterations=2)
                report['detection'], images['original_annotated'], images['restored_annotated'] = compare_pair(
                    detector,original,restored,threshold,iou_threshold)
            finally:
                # Existing detectors have no unload() method.
                detector.model = None
                del detector
                clear_memory(device)
        report.update(status='completed',total_seconds=time.perf_counter()-start)
        return {'report':report,'images':images}
