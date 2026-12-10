"""Run the integrated Phase II pipeline and save artifacts."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageDraw
from vision.pipeline.adaptive_vision import run_pipeline, POLICIES, MODELS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--policy',choices=POLICIES,default='original')
    p.add_argument('--manual-model',choices=MODELS)
    p.add_argument('--detector',choices=('high','320','ssdlite'),default='high')
    p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--iou-threshold',type=float,default=.5)
    p.add_argument('--no-detection',action='store_true')
    a=p.parse_args()
    output=Path('outputs/adaptive_vision_checks')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True,exist_ok=False)
    try:
        result=run_pipeline(a.image,reference_path=a.reference,device=a.device,policy=a.policy,
            manual_model=a.manual_model,detection=not a.no_detection,detector_variant=a.detector,
            threshold=a.threshold,iou_threshold=a.iou_threshold)
        report,images=result['report'],result['images']
        for name,image in images.items():
            image.save(output/f'{name}.png')
        if 'restored' in images:
            before=images.get('original_annotated',images['original'])
            after=images.get('restored_annotated',images['restored'])
            w,h=before.size
            canvas=Image.new('RGB',(w*2,h+32),'white')
            canvas.paste(before,(0,32));canvas.paste(after,(w,32))
            draw=ImageDraw.Draw(canvas);draw.text((8,8),'Original',fill='black');draw.text((w+8,8),'Restored',fill='black')
            canvas.save(output/'comparison.png')
        (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps(report,indent=2,allow_nan=False))
        print('Status:',report['status'])
    except Exception as error:
        (output/'failure.json').write_text(json.dumps({'status':'failed','error':str(error)},indent=2),encoding='utf-8')
        raise
    finally:
        print('Output:',output)

if __name__=='__main__':
    main()
