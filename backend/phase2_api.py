"""Local Phase II HTTP interface. Models are loaded lazily by the pipeline."""
import math
import re
import shutil
import time
import uuid
from pathlib import Path
from threading import Lock

from flask import Blueprint, current_app, g, jsonify, request, send_from_directory
from PIL import Image, ImageOps

bp = Blueprint('phase2', __name__, url_prefix='/api/v2')
LOCK = Lock()
MODELS = {'bypass': 'Identity bypass', 'prenet': 'PReNet6', 'swal': 'SWAL', 'restormer': 'Restormer FT2 Extended'}
MODES = {'automatic': 'original', 'assisted': 'assisted', 'manual': 'manual'}
FILES = {'original': 'input.png', 'restored': 'restored.png', 'reference': 'clean_reference.png', 'original_annotated': 'original_annotated.png', 'restored_annotated': 'restored_annotated.png'}
ROOT = Path(__file__).resolve().parents[1]


def run_pipeline(*args, **kwargs):
    from vision.pipeline.adaptive_vision import run_pipeline as run
    return run(*args, **kwargs)


def register_phase2(app):
    app.config.setdefault('PHASE2_DEVICE', 'cuda')
    app.config.setdefault('PHASE2_MAX_PIXELS', 20_000_000)
    app.register_blueprint(bp)
    # Serialize legacy and v2 processing within a single Flask process.
    @app.before_request
    def acquire_processing_lock():
        if request.method == 'POST' and request.path in ('/api/restore', '/api/v2/restore'):
            if not LOCK.acquire(blocking=False):
                return jsonify(error='Another image is being processed. Try again when it finishes.'), 409
            g.avi_processing_lock = True

    @app.teardown_request
    def release_processing_lock(error):
        if g.pop('avi_processing_lock', False):
            LOCK.release()


def read_image(upload):
    if upload is None or not upload.filename:
        raise ValueError('Choose an input image.')
    if Path(upload.filename).suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp'):
        raise ValueError('Use PNG, JPEG or WEBP images.')
    try:
        with Image.open(upload.stream) as im:
            if im.format not in ('PNG', 'JPEG', 'WEBP') or getattr(im, 'n_frames', 1) != 1:
                raise ValueError('Use a supported single-frame image.')
            if im.width * im.height > current_app.config['PHASE2_MAX_PIXELS']:
                raise ValueError('Image exceeds the configured pixel limit.')
            im.verify()
        upload.stream.seek(0)
        with Image.open(upload.stream) as im:
            return ImageOps.exif_transpose(im).convert('RGB')
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError('Unreadable image.') from exc


def boolean(name, default):
    value = request.form.get(name, str(default)).strip().lower()
    if value not in ('true', 'false', '1', '0'):
        raise ValueError(f'{name} must be true or false.')
    return value in ('true', '1')


def threshold(name):
    try:
        value = float(request.form.get(name, '0.5'))
    except ValueError as exc:
        raise ValueError(f'{name} must be numeric.') from exc
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f'{name} must be in (0, 1].')
    return value


def result_root():
    return Path(current_app.config['UPLOAD_ROOT']) / 'phase2'


@bp.get('/health')
def health():
    paths = {
        'severity': 'checkpoints/severity_phase2/finetune_run_01/best.pt',
        'prenet': 'external_models/PReNet/logs/Rain100L/PReNet6/net_latest.pth',
        'swal': 'checkpoints/swal/rain100h_best.pth',
        'restormer': 'outputs/restormer/phase2_extended/20261213_232439_873560/best.pt',
        'restormer_base': 'external_models/Restormer/Deraining/pretrained_models/deraining.pth',
    }
    return jsonify(status='ok', api_version=2, mode='adaptive_restoration', modes=list(MODES), models=MODELS,
                   classes=['No Rain','Light','Medium','Heavy'], detector_variants=['high','320','ssdlite', 'high_tiled'],
                   device=current_app.config['PHASE2_DEVICE'], reference_metrics_enabled=True,
                   checkpoint_files_present={k:(ROOT/v).is_file() for k,v in paths.items()},
                   readiness_verified=False, max_request_bytes=current_app.config['MAX_CONTENT_LENGTH'],
                   max_image_pixels=current_app.config['PHASE2_MAX_PIXELS'])


@bp.post('/restore')
def restore():
    started = time.perf_counter()
    try:
        mode = request.form.get('mode', 'automatic').strip().lower()
        manual = request.form.get('manual_model', '').strip().lower() or None
        if mode not in MODES:
            raise ValueError('Choose automatic, assisted or manual.')
        if (mode == 'manual' and manual not in MODELS) or (mode != 'manual' and manual is not None):
            raise ValueError('Choose a valid manual_model only in manual mode.')
        detection = boolean('detection', False)
        variant = request.form.get('detector_variant', 'high').strip().lower()
        if variant not in ('high','320','ssdlite', 'high_tiled'):
            raise ValueError('Invalid detector_variant.')
        confidence, iou = threshold('threshold'), threshold('iou_threshold')
        original = read_image(request.files.get('image'))
        ref_file = request.files.get('reference')
        reference = read_image(ref_file) if ref_file is not None else None
        if reference is not None and reference.size != original.size:
            raise ValueError('Reference dimensions must match the input image.')
        if reference is not None and min(original.size) < 7:
            raise ValueError('Reference metrics require both image dimensions to be at least 7 pixels.')
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    job_id = uuid.uuid4().hex
    job = result_root() / job_id
    try:
        job.mkdir(parents=True, exist_ok=False)
        original.save(job / FILES['original'])
        if reference is not None:
            reference.save(job / FILES['reference'])
        result = run_pipeline(job / FILES['original'], reference_path=job / FILES['reference'] if reference is not None else None,
                              device=current_app.config['PHASE2_DEVICE'], policy=MODES[mode], manual_model=manual,
                              detection=detection, detector_variant=variant, threshold=confidence, iou_threshold=iou)
        report = dict(result['report'])
        status = report['status']
        if status not in ('completed','manual_required'):
            raise RuntimeError('Unexpected pipeline status')
        images = result['images']
        required = {'original'} | ({'reference'} if reference is not None else set())
        if status == 'completed':
            required.add('restored')
            if detection:
                required.update(('original_annotated','restored_annotated'))
        if set(images) != required:
            raise RuntimeError('Unexpected pipeline image set')
        urls = {}
        for key, image in images.items():
            if not isinstance(image, Image.Image) or image.size != original.size:
                raise RuntimeError('Unexpected pipeline image dimensions')
            image.save(job / FILES[key], format='PNG')
            urls[key] = f'/api/v2/results/{job_id}/{FILES[key]}'
        report.pop('source_image', None)
        report.pop('reference_image', None)
        decision = report['severity']['decision']
        if mode == 'manual' and decision['selected_model'] != manual:
            raise RuntimeError('Manual override not respected')
        if status == 'manual_required' and (mode != 'assisted' or decision['selected_model'] is not None or any(report.get(k) is not None for k in ('restoration','detection','reference_metrics'))):
            raise RuntimeError('Invalid assisted result')
        response = dict(report, api_version=2, request_id=job_id, mode=mode, routing=decision, images=urls,
                        performance={'pipeline_seconds': report.get('total_seconds'), 'http_processing_seconds': time.perf_counter()-started},
                        reference_metrics_available=report.get('reference_metrics') is not None,
                        detection_requested=detection)
        # Reject non-finite values instead of sending invalid JSON.
        import json
        payload = json.dumps(response, allow_nan=False)
        (job / 'result.json').write_text(payload, encoding='utf-8')
        return current_app.response_class(payload, mimetype='application/json')
    except Exception:
        current_app.logger.exception('Phase II processing failed for %s', job_id)
        shutil.rmtree(job, ignore_errors=True)
        return jsonify(error='Image processing failed. Check the Flask terminal.', request_id=job_id), 500


@bp.get('/results/<job_id>/<name>')
def results(job_id, name):
    if not re.fullmatch('[0-9a-f]{32}', job_id) or name not in FILES.values():
        return jsonify(error='Image not found.'), 404
    job = result_root() / job_id
    if not (job / 'result.json').is_file() or not (job / name).is_file():
        return jsonify(error='Image not found.'), 404
    response = send_from_directory(job, name, mimetype='image/png', as_attachment=request.args.get('download') == '1', max_age=0)
    response.headers['Cache-Control'] = 'no-store'
    return response
