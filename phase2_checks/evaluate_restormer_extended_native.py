"""Evaluate the extended FT2 checkpoint on the same 20 development images."""
import argparse
import csv
import json
import math
import statistics
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / 'outputs/restormer/phase2_extended/20261213_232439_873560'
PILOT = ROOT / 'outputs/restormer/phase2_pilot/20261212_224049_660823/FT2/best.pt'
EXT_SHA = 'd56ba9213445a6377cfd6f967ab3bdaac189fa630bdbbc0c45b2664eda954120'
PILOT_SHA = '8727ab07323bc4ccf71d442c493225116c5961545e22a6125e1d6cc50b3723fc'
REPORT_SHA = 'd18cfa9b8ccef1909e20c1576d840c90661b0c90b13f2950d01558c1cbc8662d'
BASE_REPORT_SHA = 'fbe23118bf5d4de5fe732f006d1802afe68415c6119f032c185ed3ac9062bd6d'
BASE_CSV_SHA = '68a503fddd91b608314e6bacbd5b81e9c7d263620596eb7932bc794c6bb2ea7c'
SCENES = '1026 1110 156 29 409 431 482 558 6 620 64 651 672 673 699 740 745 777 92 978'.split()


def summarize(rows):
    if not rows:
        return {}
    mean = lambda key: statistics.mean(r[key] for r in rows)
    s = {'count': len(rows), 'mean_psnr': mean('restored_psnr'),
         'mean_ssim': mean('restored_ssim'), 'mean_mse': mean('restored_mse'),
         'median_inference_seconds': statistics.median(r['inference_seconds'] for r in rows),
         'mean_inference_seconds': mean('inference_seconds'),
         'max_inference_seconds': max(r['inference_seconds'] for r in rows),
         'peak_gpu_allocated_mib': max((r['peak_gpu_allocated_mib'] for r in rows if r['peak_gpu_allocated_mib'] is not None), default=None),
         'peak_gpu_reserved_mib': max((r['peak_gpu_reserved_mib'] for r in rows if r['peak_gpu_reserved_mib'] is not None), default=None)}
    for base in ('original', 'ft0', 'ft2'):
        dp = [r['restored_psnr'] - r[base+'_psnr'] for r in rows]
        ds = [r['restored_ssim'] - r[base+'_ssim'] for r in rows]
        s['mean_psnr_gain_vs_'+base] = statistics.mean(dp)
        s['mean_ssim_gain_vs_'+base] = statistics.mean(ds)
        s['both_improved_vs_'+base] = sum(p>0 and q>0 for p,q in zip(dp,ds))
        s['psnr_degraded_vs_'+base] = sum(p<0 for p in dp)
        s['ssim_degraded_vs_'+base] = sum(q<0 for q in ds)
        s['worst_psnr_delta_vs_'+base] = min(dp)
    return s


def main():
    import torch
    from vision.deraining.phase2_adapters import LegacyRestorer
    from phase2_checks.compare_restormer_configurations import load_scene_pairs, verify_inputs, clear_memory, CHECKPOINTS
    from phase2_checks.evaluate_cross_severity import read_rgb, metrics, digest
    from vision.severity_phase2.dataset import DEFAULT_MANIFEST
    from vision.deraining.phase2_training_dataset import load_audited_pairs
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit-dir', type=Path, required=True)
    p.add_argument('--baseline-dir', type=Path)
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    args = p.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    verify_inputs()
    if args.baseline_dir is None:
        dirs = [d for d in (ROOT/'outputs/restormer/pilot_native_evaluation').iterdir() if d.is_dir() and (d/'report.json').is_file() and (d/'per_image.csv').is_file() and digest(d/'report.json') == BASE_REPORT_SHA and digest(d/'per_image.csv') == BASE_CSV_SHA]
        if len(dirs) != 1:
            raise RuntimeError('Expected one exact baseline directory; specify --baseline-dir')
        base = dirs[0]
    else:
        base = args.baseline_dir
    protected = {EXT/'best.pt': EXT_SHA, PILOT: PILOT_SHA, EXT/'report.json': REPORT_SHA, base/'report.json': BASE_REPORT_SHA, base/'per_image.csv': BASE_CSV_SHA}
    for path, expected in protected.items():
        if digest(path) != expected:
            raise RuntimeError(f'Fingerprint mismatch: {path}')
    for path in [*CHECKPOINTS.values(), Path(DEFAULT_MANIFEST), args.audit_dir/'report.json', args.audit_dir/'eligible_pairs.csv']:
        protected[Path(path)] = digest(path)
    report = json.loads((EXT/'report.json').read_text(encoding='utf-8-sig'))
    if not (report['status']=='completed' and report['best_epoch']==5 and report['updates']==3870 and report['best_checkpoint_sha256']==EXT_SHA and report['protected_files_preserved'] and report['frozen_parameters_preserved'] and not report['test_data_used']):
        raise RuntimeError('Extended training provenance mismatch')
    with (base/'per_image.csv').open(encoding='utf-8-sig',newline='') as f:
        baseline = [r for r in csv.DictReader(f) if r['mode']=='FT2']
    if len(baseline)!=20 or {r['scene_id'] for r in baseline}!=set(SCENES):
        raise RuntimeError('Baseline rows mismatch')
    baseline = {r['scene_id']:r for r in baseline}
    audited = load_audited_pairs(args.audit_dir)
    selected = {r['image_id']:r for r in audited if r['split']=='validation' and r['image_id'] in SCENES}
    if set(selected)!=set(SCENES):
        raise RuntimeError('Audited validation scene mismatch')
    pairs = load_scene_pairs(SCENES)
    if len(pairs)!=20 or {str(r['scene_id']) for r in pairs}!=set(SCENES):
        raise RuntimeError('Scene selection mismatch')
    out = ROOT/'outputs/restormer/extended_native_evaluation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    rows=[]; status='failed'; error=None; restorer=None
    def write_json(path, value):
        path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    def write_csv(path, values):
        if values:
            with path.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(values[0])); w.writeheader(); w.writerows(values)
    try:
        restorer=LegacyRestorer('restormer',device=args.device,checkpoint_path=EXT/'best.pt')
        restorer.tile_size=192; restorer.overlap=24
        restorer.load()
        for pair in pairs:
            scene=str(pair['scene_id']); b=baseline[scene]; a=selected[scene]
            if Path(pair['rainy_path']).resolve()!=Path(a['rainy_path']).resolve() or Path(pair['reference_path']).resolve()!=Path(a['clean_path']).resolve():
                raise RuntimeError(f'Audited path mismatch: {scene}')
            rainy=read_rgb(pair['rainy_path']); clean=read_rgb(pair['reference_path']); orig=metrics(rainy,clean)
            for k in ('psnr','ssim','mse'):
                if not math.isclose(orig[k],float(b['original_'+k]),rel_tol=1e-9,abs_tol=1e-10):
                    raise RuntimeError(f'Original metric mismatch: {scene} {k}')
            clear_memory(args.device)
            result=restorer.restore(rainy); image=result['image']; meta=result['metadata']
            if image.size!=rainy.size or meta['tile_size']!=192 or meta['tile_overlap']!=24:
                raise RuntimeError('Inference settings mismatch')
            q=metrics(image,clean)
            if any(q[k] is None or not math.isfinite(q[k]) for k in ('psnr','ssim','mse')):
                raise RuntimeError('Nonfinite metric or exact reconstruction; inspect separately')
            row={'scene_id':scene}
            for k in ('psnr','ssim','mse'):
                row.update({'original_'+k:orig[k],'ft0_'+k:float(b['ft0_'+k]),'ft2_'+k:float(b['restored_'+k]),'restored_'+k:q[k]})
            row.update(delta_psnr_vs_ft2=q['psnr']-row['ft2_psnr'],delta_ssim_vs_ft2=q['ssim']-row['ft2_ssim'])
            for k in ('inference_seconds','peak_gpu_allocated_mib','peak_gpu_reserved_mib','tile_count'):
                row[k]=meta[k]
            case=out/scene; case.mkdir(); image.save(case/'restored.png'); write_json(case/'metadata.json',meta)
            rows.append(row); write_csv(out/'per_image.csv',rows)
            print(f'{len(rows)}/20 Scene {scene}: PSNR={q["psnr"]:.4f} SSIM={q["ssim"]:.6f} delta vs FT2={row["delta_psnr_vs_ft2"]:+.4f} dB',flush=True)
            del result,image
        status='completed'
    except Exception as exc:
        error=repr(exc); raise
    finally:
        if restorer is not None: restorer.unload()
        clear_memory(args.device)
        preserved=all(digest(path)==h for path,h in protected.items())
        if not preserved: status='integrity_failure'
        summary=summarize(rows)
        if summary: write_csv(out/'summary.csv',[summary])
        write_json(out/'report.json',{'status':status,'error':error,'recorded':len(rows),'expected':20,'scene_ids':SCENES,'tile_size':192,'overlap':24,'device':args.device,'checkpoint_sha256':EXT_SHA,'baseline_dir':str(base),'protected_files_preserved':preserved,'training_performed':False,'independent_test_validated':False,'summary':summary})
        print('Output:',out,'Status:',status,flush=True)
    if status!='completed': raise SystemExit(1)

if __name__=='__main__': main()
