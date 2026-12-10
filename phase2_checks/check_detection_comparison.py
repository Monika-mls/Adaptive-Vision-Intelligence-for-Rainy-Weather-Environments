"""Real detector check on existing aligned original/restored images."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from vision.detection.detection_comparison import compare_images


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--restored', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    parser.add_argument('--detector', choices=('high','320','ssdlite'), default='high')
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error('Threshold must be in [0,1]')
    original, restored = read_rgb(args.original), read_rgb(args.restored)
    if original.size != restored.size:
        parser.error('Original and restored dimensions differ')
    if args.detector == 'ssdlite':
        from vision.detection.ssdlite_adapter import SSDLiteDetector
        detector = SSDLiteDetector(device=args.device)
    else:
        from vision.detection.faster_rcnn_adapter import FasterRCNNDetector
        detector = FasterRCNNDetector(device=args.device, variant=args.detector)
    detector.warmup(iterations=2)
    report, before, after = compare_images(detector, original, restored, args.threshold)
    report.update(status='completed', original_path=str(args.original.resolve()), restored_path=str(args.restored.resolve()), training_performed=False, limitations=['Prediction agreement only; no object annotations supplied.', 'Equal dimensions do not establish spatial alignment; use known paired images.', 'Fixed before/after execution order; timing is descriptive.'])
    output = Path('outputs/detection_comparison') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    before.save(output/'original_annotated.png')
    after.save(output/'restored_annotated.png')
    w,h = before.size
    canvas = Image.new('RGB',(2*w,h+32),'white')
    canvas.paste(before,(0,32)); canvas.paste(after,(w,32))
    draw=ImageDraw.Draw(canvas)
    draw.text((8,8),'Original',fill='black'); draw.text((w+8,8),'Restored',fill='black')
    canvas.save(output/'comparison.png')
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report['comparison'],indent=2,allow_nan=False))
    print('[PASS] Detection comparison completed.')
    print('Output:',output)


if __name__ == '__main__':
    main()
