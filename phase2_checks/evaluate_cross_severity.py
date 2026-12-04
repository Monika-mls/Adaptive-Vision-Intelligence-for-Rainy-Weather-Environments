"""Development-only paired restoration comparison at native resolution."""
import argparse
import csv
import hashlib
import json
import random
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity
from vision.deraining.phase2_adapters import LegacyRestorer
from vision.deraining.swal_adapter import SWALRestorer
from vision.deraining import prenet_adapter, restormer_adapter
from vision.severity_phase2.dataset import DEFAULT_MANIFEST
from vision.deraining.vdmamba.heavy_dataset import HeavyRainDataset

CLASSES = ('No Rain','Light','Medium','Heavy')
EXPECTED_MANIFEST = 'bf281ac4eca184dc12a0ab4dc7c3ec2c66b95ed3eb73adfae1f8fb70e48f2e97'

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')

def pixel_hash(im):
    return hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()

def resolve(value):
    for p in (Path(value),Path('datasets')/value):
        if p.is_file():
            return p.resolve()
    raise FileNotFoundError(value)

def select_groups(count, train_count):
    if digest(DEFAULT_MANIFEST)!=EXPECTED_MANIFEST:
        raise RuntimeError('Finalized manifest fingerprint mismatch')
    groups=defaultdict(dict)
    with Path(DEFAULT_MANIFEST).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['split']!='validation':
                continue
            g=groups[row['scene_group_id']]
            if row['severity'] in g:
                raise RuntimeError('Duplicate severity in scene group')
            g[row['severity']]=resolve(row['image_path'])
    if len(groups)!=110 or any(set(g)!=set(CLASSES) for g in groups.values()):
        raise RuntimeError('Expected 110 complete validation groups')
    # Audit against the exact legacy training selection rule.
    train=HeavyRainDataset(split='train',patch_size=64,augment=False,limit=train_count)
    train_ids={str(s['image_id']) for s in train.samples}
    train_paths={Path(s[k]).resolve() for s in train.samples for k in ('rainy','clean')}
    candidates=[g for g in sorted(groups) if g.rsplit(':',1)[-1] not in train_ids|{'5','831','804'} and not any(p in train_paths for p in groups[g].values())]
    random.Random(42).shuffle(candidates)
    if count>len(candidates):
        raise RuntimeError('Insufficient eligible groups')
    selected=candidates[:count]
    # Check decoded exact pixel overlap with legacy training inputs and targets.
    hashes={pixel_hash(read_rgb(p)) for p in train_paths}
    samples=[]
    for g in selected:
        reference=groups[g]['No Rain']
        clean=read_rgb(reference)
        for severity in CLASSES:
            p=groups[g][severity]
            im=read_rgb(p)
            if im.size!=clean.size:
                raise RuntimeError(f'Pair dimensions differ: {g} {severity}')
            if pixel_hash(im) in hashes:
                raise RuntimeError(f'Exact training pixel overlap: {g} {severity}')
            samples.append({'scene_group_id':g,'severity':severity,'image_path':str(p),'reference_path':str(reference),'width':im.width,'height':im.height})
    return samples

def metrics(image,clean):
    if image.size!=clean.size:
        raise RuntimeError('Resolution changed')
    a=np.asarray(image,dtype=np.float64)/255
    b=np.asarray(clean,dtype=np.float64)/255
    mse=float(np.mean((a-b)**2))
    return {'mse':mse,'psnr':float(-10*np.log10(mse)) if mse>0 else None,'ssim':float(structural_similarity(a,b,data_range=1,channel_axis=-1))}

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def mean(values):
    v=[x for x in values if x is not None]
    return statistics.mean(v) if v else None

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--groups',type=int,default=2)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    if not 1<=args.groups<=20: p.error('Use 1 to 20 groups')
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.manual_seed(42); torch.backends.cudnn.benchmark=False
    restorers={'prenet':LegacyRestorer('prenet',args.device),'swal':SWALRestorer(device=args.device),'restormer':LegacyRestorer('restormer',args.device)}
    checkpoint=torch.load(restorers['restormer'].checkpoint_path,map_location='cpu',weights_only=True)
    if checkpoint.get('model_status')!='restormer_output_layer_finetuned': raise RuntimeError('Unexpected Restormer checkpoint')
    config=checkpoint['config']; train_count=int(config['train_count']); del checkpoint
    print('Restormer training count:',train_count,flush=True)
    protected=[Path(DEFAULT_MANIFEST),Path('docs/severity_labels.csv'),Path(restormer_adapter.CHECKPOINT),*(r.checkpoint_path for r in restorers.values())]
    fingerprints={str(p):digest(p) for p in protected}
    samples=select_groups(args.groups,train_count)
    print('Selected groups:',sorted({s['scene_group_id'] for s in samples}),flush=True)
    print('[PASS] Paired dimensions and exact legacy training overlap audit',flush=True)
    if args.prepare_only: return
    output=Path('outputs/cross_severity')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'selected_samples.json',samples)
    rows=[]; status='failed'
    try:
        for name,r in restorers.items():
            try:
                r.load()
                # Same small warmup image for each candidate; excluded from timings.
                r.restore(Image.new('RGB',(128,128),(127,127,127)))
                for i,s in enumerate(samples,1):
                    image=read_rgb(s['image_path']); clean=read_rgb(s['reference_path'])
                    base=metrics(image,clean)
                    result=r.restore(image); restored=result['image']; m=result['metadata']; q=metrics(restored,clean)
                    delta=q['psnr']-base['psnr'] if q['psnr'] is not None and base['psnr'] is not None else None
                    row={'model':name,**s,'original_mse':base['mse'],'restored_mse':q['mse'],'original_psnr':base['psnr'],'restored_psnr':q['psnr'],'delta_psnr':delta,'original_ssim':base['ssim'],'restored_ssim':q['ssim'],'delta_ssim':q['ssim']-base['ssim'],'psnr_improved':q['mse']<base['mse'],'psnr_degraded':q['mse']>base['mse'],'ssim_improved':q['ssim']>base['ssim'],'ssim_degraded':q['ssim']<base['ssim'],'inference_seconds':m['inference_seconds'],'total_seconds':m['total_seconds'],'peak_gpu_allocated_mib':m['peak_gpu_allocated_mib'],'peak_gpu_reserved_mib':m['peak_gpu_reserved_mib'],'inference_mode':m['inference_mode'],'tile_count':m['tile_count'],'tile_size':m['tile_size'],'tile_overlap':m['tile_overlap']}
                    rows.append(row); write_csv(output/'per_image_results.csv',rows)
                    print(f'{name} [{i}/{len(samples)}] {s["scene_group_id"]} {s["severity"]} PSNR={q["psnr"]} SSIM={q["ssim"]:.4f}',flush=True)
            finally:
                r.unload()
        status='completed'
    finally:
        summaries=[]
        for name in restorers:
            for severity in CLASSES:
                subset=[r for r in rows if r['model']==name and r['severity']==severity]
                if not subset:continue
                summaries.append({'model':name,'severity':severity,'count':len(subset),'mean_original_psnr_finite':mean([r['original_psnr'] for r in subset]),'mean_restored_psnr_finite':mean([r['restored_psnr'] for r in subset]),'infinite_restored_psnr_count':sum(r['restored_psnr'] is None for r in subset),'mean_delta_psnr_finite':mean([r['delta_psnr'] for r in subset]),'mean_original_mse':mean([r['original_mse'] for r in subset]),'mean_restored_mse':mean([r['restored_mse'] for r in subset]),'mean_restored_ssim':mean([r['restored_ssim'] for r in subset]),'mean_delta_ssim':mean([r['delta_ssim'] for r in subset]),'psnr_improved_count':sum(r['psnr_improved'] for r in subset),'psnr_degraded_count':sum(r['psnr_degraded'] for r in subset),'both_improved_count':sum(r['psnr_improved'] and r['ssim_improved'] for r in subset),'mean_inference_seconds':mean([r['inference_seconds'] for r in subset]),'peak_gpu_allocated_mib':max([r['peak_gpu_allocated_mib'] for r in subset if r['peak_gpu_allocated_mib'] is not None],default=None)})
        preserved=all(digest(p)==h for p,h in fingerprints.items())
        if not preserved: status='integrity_failure'
        write_csv(output/'summary.csv',summaries)
        write_json(output/'report.json',{'status':status,'groups':args.groups,'completed_restorations':len(rows),'expected_restorations':len(samples)*3,'training_performed':False,'test_split_used':False,'protected_files_preserved':preserved,'checkpoint_hashes':fingerprints,'restormer_training_count':train_count,'summaries':summaries,'limitations':['Development validation only; Medium synthetic.','Exact legacy training overlap audit does not detect near duplicates or external pretraining overlap.','Model-specific tiling policies differ; comparison is of practical pipelines.','No Rain identity baseline has zero MSE, infinite PSNR and SSIM 1; PSNR deltas involving infinity are omitted.']})
        print('Output:',output,'Status:',status,flush=True)
    if status!='completed':raise SystemExit(1)

if __name__=='__main__':main()
