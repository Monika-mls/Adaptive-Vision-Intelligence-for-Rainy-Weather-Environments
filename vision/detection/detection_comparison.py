"""Run the same detector on two aligned PIL images."""
from PIL import Image, ImageOps
from vision.detection.detection_matching import compare_predictions


def compare_images(detector, original, restored, threshold=0.5, iou_threshold=0.5):
    if not isinstance(original, Image.Image) or not isinstance(restored, Image.Image):
        raise TypeError('Expected PIL images')
    original = ImageOps.exif_transpose(original).convert('RGB')
    restored = ImageOps.exif_transpose(restored).convert('RGB')
    if original.size != restored.size:
        raise ValueError('Comparison requires equal image dimensions; no silent resizing')
    before, annotated_before = detector.detect(original, threshold=threshold)
    after, annotated_after = detector.detect(restored, threshold=threshold)
    for result in (before, after):
        if result['image_size'] != list(original.size):
            raise RuntimeError('Unexpected detector coordinate space')
        if result['total_objects'] != len(result['detections']):
            raise RuntimeError('Detection count mismatch')
    for key in ('model', 'weights', 'device', 'confidence_threshold', 'variant'):
        if before.get(key) != after.get(key):
            raise RuntimeError(f'Detector settings changed: {key}')
    comparison = compare_predictions(before['detections'], after['detections'], iou_threshold)
    return {'before': before, 'after': after, 'comparison': comparison}, annotated_before, annotated_after
