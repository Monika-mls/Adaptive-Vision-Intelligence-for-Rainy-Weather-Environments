"""Compare pilot checkpoints at native resolution; reuse verified FT0 metrics."""
import argparse
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path
import math
import torch
from vision.deraining.phase2_adapters import LegacyRestorer
from phase2_checks.compare_restormer_configurations import (
    load_scene_pairs, verify_inputs, clear_memory, CHECKPOINTS,
)
from phase2_checks.evaluate_cross_severity import read_rgb, metrics, digest
from vision.severity_phase2.dataset import DEFAULT_MANIFEST

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / 'outputs/restormer/phase2_pilot/20261212_224049_660823'
BASE = ROOT / 'outputs/restormer/configuration_comparison/20261211_214312_293540'
HASHES = {
    'FT1': '6b436a7edcb7e72baab5790753e3a05e210178f7e04617348ff7bcf42f79f6c1',
    'FT2': '8727ab07323bc4ccf71d442c493225116c5961545e22a6125e1d6cc50b3723fc',
}
SCENES = '1026 1110 156 29 409 431 482 558 6 620 64 651 672 673 699 740 745 777 92 978'.split()
FT0_HASH = 'cc43ddf709a61d28c10b8cdda9dcdfed1ef9bdd3c487a49f5c7e6f609e4f6d7f'

def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def save_json(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')

def save_csv(p, rows):
    if rows:
        with p.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def close(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-10)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot-dir',type=Path,default=PILOT)
    p.add_argument('--baseline-dir',type=Path,default=BASE)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=p.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.manual_seed(42); torch.backends.cudnn.benchmark=False
    verify_inputs()
    pilot=read_json(args.pilot_dir/'report.json')
    if pilot['status']!='completed' or not pilot['identical_training_input_sequences'] or not pilot['protected_files_preserved'] or pilot['test_data_used']:
        raise RuntimeError('Pilot provenance check failed')
    checkpoints={mode:args.pilot_dir/mode/'best.pt' for mode in HASHES}
    for mode,path in checkpoints.items():
        if digest(path)!=HASHES[mode]: raise RuntimeError(f'{mode} checkpoint hash mismatch')
        result=next(r for r in pilot['results'] if r['mode']==mode)
        if result['best_checkpoint_sha256']!=HASHES[mode] or result['best_epoch']!=3:
            raise RuntimeError(f'{mode} report mismatch')
    baseline=read_json(args.baseline_dir/'report.json')
    if (baseline['status']!='completed' or baseline['successful_configurations']!=20 or baseline['tile_sizes']!=[192] or baseline['overlap_override']!=24 or baseline['checkpoint_hashes']['finetuned']!=FT0_HASH or baseline['evaluated_checkpoints']!=['finetuned'] or not baseline['protected_files_preserved'] or set(baseline['scene_ids'])!=set(SCENES)):
        raise RuntimeError('FT0 baseline configuration mismatch')
    with (args.baseline_dir/'per_image.csv').open(encoding='utf-8-sig',newline='') as f:
        old=list(csv.DictReader(f))
    if len(old)!=20 or {r['scene_id'] for r in old}!=set(SCENES) or any(r['status']!='completed' or r['checkpoint']!='finetuned' or int(r['tile_size'])!=192 or int(r['overlap'])!=24 for r in old):
        raise RuntimeError('FT0 rows mismatch')
    old={r['scene_id']:r for r in old}
    protected={str(p):digest(p) for p in [*CHECKPOINTS.values(),*checkpoints.values(),Path(DEFAULT_MANIFEST),args.pilot_dir/'report.json',args.baseline_dir/'report.json',args.baseline_dir/'per_image.csv']}
    pairs=load_scene_pairs(SCENES)
    out=ROOT/'outputs/restormer/pilot_native_evaluation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    rows=[]; status='failed'; error=None
    try:
        for mode,path in checkpoints.items():
            restorer=LegacyRestorer('restormer',device=args.device,checkpoint_path=path)
            restorer.tile_size=192; restorer.overlap=24
            try:
                restorer.load()
                for pair in pairs:
                    scene=str(pair['scene_id']); b=old[scene]
                    rainy=read_rgb(pair['rainy_path']); clean=read_rgb(pair['reference_path'])
                    orig=metrics(rainy,clean)
                    if not all(close(orig[k],b['original_'+k]) for k in ('psnr','ssim','mse')):
                        raise RuntimeError(f'Baseline input metrics mismatch: {scene}')
                    clear_memory(args.device)
                    result=restorer.restore(rainy); meta=result['metadata']; image=result['image']
                    if image.size!=rainy.size or meta['tile_size']!=192 or meta['tile_overlap']!=24:
                        raise RuntimeError('Inference settings mismatch')
                    q=metrics(image,clean)
                    if q['psnr'] is None: raise RuntimeError('Unexpected exact reconstruction; review PSNR separately')
                    row={'mode':mode,'scene_id':scene,'original_psnr':orig['psnr'],'original_ssim':orig['ssim'],'original_mse':orig['mse'],'ft0_psnr':float(b['restored_psnr']),'ft0_ssim':float(b['restored_ssim']),'ft0_mse':float(b['restored_mse']),'restored_psnr':q['psnr'],'restored_ssim':q['ssim'],'restored_mse':q['mse'],'delta_psnr_vs_ft0':q['psnr']-float(b['restored_psnr']),'delta_ssim_vs_ft0':q['ssim']-float(b['restored_ssim']),'inference_seconds':meta['inference_seconds'],'peak_gpu_allocated_mib':meta['peak_gpu_allocated_mib'],'peak_gpu_reserved_mib':meta['peak_gpu_reserved_mib'],'tile_count':meta['tile_count']}
                    case=out/mode/scene; case.mkdir(parents=True)
                    image.save(case/'restored.png'); save_json(case/'metadata.json',meta)
                    rows.append(row); save_csv(out/'per_image.csv',rows)
                    print(f'{len(rows)}/40 {mode} scene {scene}: PSNR={q["psnr"]:.4f} SSIM={q["ssim"]:.6f} delta={row["delta_psnr_vs_ft0"]:+.4f} dB',flush=True)
                    del result,image
            finally:
                restorer.unload(); clear_memory(args.device)
        if len(rows)!=40: raise RuntimeError('Incomplete evaluation')
        status='completed'
    except Exception as exc:
        error=repr(exc); raise
    finally:
        summaries=[]
        for mode in HASHES:
            subset=[r for r in rows if r['mode']==mode]
            if not subset: continue
            avg=lambda k:statistics.mean(r[k] for r in subset)
            summaries.append({'mode':mode,'count':len(subset),'mean_psnr':avg('restored_psnr'),'mean_ssim':avg('restored_ssim'),'mean_mse':avg('restored_mse'),'mean_psnr_gain_vs_ft0':avg('delta_psnr_vs_ft0'),'mean_ssim_gain_vs_ft0':avg('delta_ssim_vs_ft0'),'both_improved_vs_ft0':sum(r['delta_psnr_vs_ft0']>0 and r['delta_ssim_vs_ft0']>0 for r in subset),'both_improved_vs_rainy':sum(r['restored_psnr']>r['original_psnr'] and r['restored_ssim']>r['original_ssim'] for r in subset),'worst_psnr_delta_vs_ft0':min(r['delta_psnr_vs_ft0'] for r in subset),'median_inference_seconds':statistics.median(r['inference_seconds'] for r in subset)})
        preserved=all(digest(p)==h for p,h in protected.items())
        if not preserved: status='integrity_failure'
        save_csv(out/'summary.csv',summaries)
        save_json(out/'report.json',{'status':status,'error':error,'recorded':len(rows),'expected':40,'scene_ids':SCENES,'tile_size':192,'overlap':24,'device':args.device,'checkpoint_hashes':HASHES,'ft0_baseline_reused':str(args.baseline_dir),'ft0_mean_psnr':statistics.mean(float(r['restored_psnr']) for r in old.values()),'ft0_mean_ssim':statistics.mean(float(r['restored_ssim']) for r in old.values()),'protected_files_preserved':preserved,'training_performed':False,'independent_test_validated':False,'summaries':summaries})
        print('Output:',out,'Status:',status,flush=True)
    if status!='completed': raise SystemExit(1)

if __name__=='__main__': main()
