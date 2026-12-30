"""Offline D14: compare original projection and conservative original-first fusion.

Reads only the archived D6 annotations and D7 validation predictions.
No checkpoint, GPU, image pixels, masks or holdout predictions are needed.
Strict all-box evaluation matches D7's pre-existing sensitivity protocol.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import zipfile

from phase2_checks import aau_detection_d7 as d7
from vision.detection.restoration_fusion import fuse_original_first

D7_HASH = 'd6b12db79b670ccfb6b63098d60a8f95b4aee5bafe61159b2c2ab892c9467234'

def load(d6, d7zip):
    with zipfile.ZipFile(d6) as archive:
        annotation_bytes = archive.read('annotations.json')
        annotations = json.loads(annotation_bytes)
    with zipfile.ZipFile(d7zip) as archive:
        prediction_bytes = archive.read('predictions.jsonl')
        baseline = json.loads(archive.read('summary.json'))
        plan = json.loads(archive.read('plan.json'))
    assert hashlib.sha256(prediction_bytes).hexdigest() == D7_HASH, 'D7 predictions changed'
    ids = set(plan['image_ids'])
    images = {i['id']:i for i in annotations['images'] if i['split']=='validation'}
    assert len(ids)==90 and ids==set(images)
    names = {c['id']:d7.canonical(c['name']) for c in annotations['categories']}
    items = {iid:{'id':iid,'width':i['width'],'height':i['height'],'boxes':[]} for iid,i in images.items()}
    for a in annotations['annotations']:
        iid = a['image_id']
        if iid not in ids:
            continue
        if a['bbox']==[1000,1000,-1000,-1000] and a['area']==0 and not a['segmentation']:
            continue
        x,y,w,h = a['bbox']; item=items[iid]
        assert x>=0 and y>=0 and w>0 and h>0 and x+w<=item['width'] and y+h<=item['height']
        label=names[a['category_id']]
        assert label in d7.CLASSES
        item['boxes'].append({'id':a['id'],'class_name':label,'bbox':[x,y,x+w,y+h],'ignore':False})
    assert sum(len(i['boxes']) for i in items.values())==483
    predictions={'raw':{},'restored':{}}; routes={}
    for line in prediction_bytes.splitlines():
        row=json.loads(line); iid=row['image_id']; condition=row['condition']
        assert iid in ids and condition in predictions and iid not in predictions[condition]
        assert row['name']==images[iid]['file_name']
        if iid in routes: assert routes[iid]==row['route']
        routes[iid]=row['route']
        predictions[condition][iid]=row['detections']
    assert all(set(p)==ids for p in predictions.values())
    for iid in ids:
        if routes[iid]=='bypass': assert predictions['raw'][iid]==predictions['restored'][iid]
    return list(items.values()),predictions,routes,baseline,hashlib.sha256(annotation_bytes).hexdigest()

def metric_parity(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return set(a)==set(b) and all(metric_parity(a[k],b[k]) for k in a)
    if isinstance(a,float) and isinstance(b,float):
        return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    return a==b

def run(d6, d7zip):
    items,p,routes,baseline,annhash=load(d6,d7zip)
    raw,restored=p['raw'],p['restored']
    p['original_projection']=raw
    p['original_first_fusion']={iid:fuse_original_first(raw[iid],restored[iid],identical=routes[iid]=='bypass') for iid in routes}
    def scores(subset):
        return {key:d7.evaluate(subset,preds,False) for key,preds in p.items()}
    full=scores(items)
    for key in ('raw','restored'):
        assert metric_parity(full[key],baseline['all_boxes_no_mask_sensitivity'][key]), 'Baseline strict metric parity failed'
    active=[i for i in items if routes[i['id']]!='bypass']
    active_scores=scores(active)
    return {
        'status':'completed','split':'reused validation only','protocol':'strict all boxes, IoU 0.5; no ignore mask scoring',
        'images':len(items),'routes':dict(Counter(routes.values())),
        'annotation_sha256':annhash,'d7_predictions_sha256':D7_HASH,
        'policy':{'original_operating':.5,'restored_min':.65,'same_class_iou':.5,'conflict_iou':.7,'score_boost':False},
        'metrics':full,'active_restoration_only':{'images':len(active),'metrics':active_scores},
        'deployment_changed':False,'training_performed':False,'holdout_predictions_read':False,
        'limitations':['90 reused development images, no independent test','84/90 bypass; only six active restoration frames','Only six traffic classes evaluated, with five supported in full validation; not all COCO classes','Mask-aware evaluation omitted because pixel masks are unavailable in archives','Projection is original detection overlaid on restored geometry, not actual after-restoration inference'],
    }

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--d6',type=Path,required=True); parser.add_argument('--d7',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=run(args.d6,args.d7)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    for scope,metrics in [('all',report['metrics']),('active',report['active_restoration_only']['metrics'])]:
        print(scope)
        for key,m in metrics.items():
            at=m['at_0.5']
            print(f"{key:24} mAP50 {m['map50_retained']:.4f}  F1 {at['f1']:.4f}  TP {at['tp']} FP {at['fp']} FN {at['fn']}")
