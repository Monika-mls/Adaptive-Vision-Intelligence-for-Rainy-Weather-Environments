"""Controlled FT0/FT1/FT2 development pilot; never overwrites source weights."""
import argparse
import csv
import gc
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
START = ROOT / 'outputs/restormer/finetune/20261030_210003_966091/best.pt'
START_SHA = 'cc43ddf709a61d28c10b8cdda9dcdfed1ef9bdd3c487a49f5c7e6f609e4f6d7f'
OFFICIAL_SHA = '225ed9acf80b3527d7080e5182918f642a23a78ef8593ad700b7e924bd660681'
EXPECTED = {'FT1': 2592, 'FT2': 120463}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def configure(model, mode):
    if mode not in EXPECTED:
        raise ValueError(mode)
    for p in model.parameters():
        p.requires_grad_(False)
    for module in ([model.output] if mode == 'FT1' else [model.refinement[-1], model.output]):
        for p in module.parameters():
            p.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != EXPECTED[mode]:
        raise RuntimeError('Unexpected trainable parameter count')
    return params


def fingerprint(model, trainable):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad == trainable:
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_start(device):
    from vision.deraining.restormer_adapter import load_model
    model = load_model(torch.device('cpu'))
    ckpt = torch.load(START, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['params'], strict=True)
    del ckpt
    if sum(p.numel() for p in model.parameters()) != 26126644:
        raise RuntimeError('Unexpected architecture')
    return model.to(device, dtype=torch.float32).eval()


def patch_scores(pred, target):
    """Clamped floating-point RGB metrics, not native-resolution PNG metrics."""
    pred = pred.detach().clamp(0, 1).cpu().float()
    target = target.detach().cpu().float()
    mse = float(F.mse_loss(pred, target))
    psnr = -10 * math.log10(mse) if mse > 0 else None
    ssim = float(structural_similarity(target[0].permute(1,2,0).numpy(),
                                       pred[0].permute(1,2,0).numpy(),
                                       channel_axis=2, data_range=1.0))
    return mse, psnr, ssim


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    rows = []
    for i, b in enumerate(loader):
        x, y = b['rainy'].to(device), b['clean'].to(device)
        pred = model(x)
        if pred.shape != y.shape or not torch.isfinite(pred).all().item():
            raise RuntimeError('Invalid validation prediction')
        mse, psnr, ssim = patch_scores(pred, y)
        bmse, bpsnr, bssim = patch_scores(x, y)
        rows.append(dict(scene_group_id=b['scene_group_id'][0], image_id=b['image_id'][0],
                         crop_xy=b['crop_xy'][0].tolist(), mse=mse, psnr=psnr, ssim=ssim,
                         rainy_mse=bmse, rainy_psnr=bpsnr, rainy_ssim=bssim,
                         l1=float(F.l1_loss(pred, y))))
        if (i+1) % 110 == 0:
            print(f'Validation {i+1}/{len(loader)}', flush=True)
    if len(rows) != 330:
        raise RuntimeError('Unexpected validation patch count')
    def avg(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return sum(vals)/len(vals) if vals else None
    summary = dict(patches=len(rows), mean_psnr=avg('psnr'), mean_ssim=avg('ssim'),
                   mean_mse=avg('mse'), mean_l1=avg('l1'), rainy_mean_psnr=avg('rainy_psnr'),
                   rainy_mean_ssim=avg('rainy_ssim'), infinite_psnr_count=sum(r['psnr'] is None for r in rows),
                   both_improved=sum(r['mse'] < r['rainy_mse'] and r['ssim'] > r['rainy_ssim'] for r in rows))
    return summary, rows


def score(summary):
    # Infinite PSNR patches are reported separately, never silently treated as zero.
    return (summary['infinite_psnr_count'], summary['mean_psnr'] if summary['mean_psnr'] is not None else float('inf'))


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def release(device):
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def train_epoch(model, loader, opt, params, device):
    # Match feasibility/Phase I mode: eval mode does not disable autograd.
    model.eval()
    loss_sum = 0.0
    trace = hashlib.sha256()
    start = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for i, b in enumerate(loader, 1):
        for k in ('rainy', 'clean'):
            trace.update(b[k].contiguous().numpy().tobytes())
        trace.update(b['scene_group_id'][0].encode())
        trace.update(b['image_id'][0].encode())
        x, y = b['rainy'].to(device), b['clean'].to(device)
        opt.zero_grad(set_to_none=True)
        pred = model(x)
        if pred.shape != y.shape:
            raise RuntimeError('Invalid training shape')
        loss = F.l1_loss(pred, y)
        if not torch.isfinite(loss).item():
            raise RuntimeError('Non-finite training loss')
        loss.backward()
        if any(p.grad is None for p in params):
            raise RuntimeError('Missing gradient')
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        loss_sum += loss.detach().item()
        if i % 32 == 0:
            print(f'Train {i}/{len(loader)} | mean L1={loss_sum/i:.6f}', flush=True)
        del pred, loss, x, y
    sync(device)
    return dict(updates=len(loader), mean_training_l1=loss_sum/len(loader),
                training_input_sha256=trace.hexdigest(), seconds=time.perf_counter()-start,
                peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None)


def save_weights(path, model, mode, epoch, summary, config):
    tmp = path.with_suffix('.tmp')
    torch.save(dict(params={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    epoch=epoch, config=config, validation=summary,
                    model_status=f'restormer_phase2_{mode}'), tmp)
    tmp.replace(path)


def run_arm(mode, train, val_loader, baseline, out, device, epochs, config):
    model = load_start(device)
    params = configure(model, mode)
    frozen_before = fingerprint(model, False)
    trainable_before = fingerprint(model, True)
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=1e-4, foreach=False)
    arm = out / mode
    arm.mkdir()
    history = []
    best = baseline
    best_epoch = 0
    # Epoch zero is represented by the protected original checkpoint, not a duplicate.
    best_path = START
    for epoch in range(1, epochs+1):
        print(f'\n{mode} epoch {epoch}/{epochs}', flush=True)
        train.set_epoch(epoch-1)
        generator = torch.Generator().manual_seed(42+epoch)
        loader = DataLoader(train, batch_size=1, shuffle=True, generator=generator, num_workers=0)
        tr = train_epoch(model, loader, opt, params, device)
        if tr['updates'] != 128:
            raise RuntimeError('Unexpected training update count')
        opt.zero_grad(set_to_none=True)
        vs, patches = validate(model, val_loader, device)
        if fingerprint(model, False) != frozen_before:
            raise RuntimeError('Frozen parameters changed')
        if fingerprint(model, True) == trainable_before:
            raise RuntimeError('Trainable parameters did not change')
        history.append(dict(epoch=epoch, **tr, validation=vs))
        write_json(arm/f'validation_epoch_{epoch}.json', patches)
        save_weights(arm/'last.pt', model, mode, epoch, vs, config)
        if score(vs) > score(best):
            best, best_epoch = vs, epoch
            best_path = arm/'best.pt'
            save_weights(best_path, model, mode, epoch, vs, config)
        write_json(arm/'history.json', history)
        print(f'{mode} epoch {epoch} | PSNR={vs["mean_psnr"]} | SSIM={vs["mean_ssim"]} | best epoch={best_epoch}', flush=True)
    result = dict(mode=mode, trainable_parameters=EXPECTED[mode], best_epoch=best_epoch,
                  best_checkpoint=str(best_path), best_checkpoint_sha256=digest(best_path),
                  best_validation=best, history=history, frozen_parameters_preserved=True,
                  trainable_parameters_changed=True, updates=128*epochs)
    write_json(arm/'result.json', result)
    return result


def main():
    from vision.deraining.phase2_training_dataset import AuditedRestorationDataset, load_audited_pairs, choose_groups, EXPECTED_PAIRS_SHA
    from phase2_checks.audit_restormer_training_data import PROTECTED
    from vision.deraining.restormer_adapter import CHECKPOINT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit-dir', required=True, type=Path)
    p.add_argument('--dataset-report', type=Path, default=ROOT/'outputs/restormer/training_dataset_check/report.json')
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--epochs', type=int, default=3)
    args = p.parse_args()
    if not 1 <= args.epochs <= 3:
        p.error('Pilot supports 1–3 epochs')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    protected = {**PROTECTED, START:START_SHA, Path(CHECKPOINT):OFFICIAL_SHA,
                 args.audit_dir/'eligible_pairs.csv':EXPECTED_PAIRS_SHA,
                 args.dataset_report:digest(args.dataset_report)}
    def verify():
        return all(digest(k)==v for k,v in protected.items())
    if not verify():
        raise RuntimeError('Protected input mismatch')
    dr = json.loads(args.dataset_report.read_text(encoding='utf-8-sig'))
    if dr['status']!='passed' or dr['seed']!=42 or dr['pair_csv_sha256']!=EXPECTED_PAIRS_SHA or not all(dr[k] for k in ('deterministic_training','fixed_validation','split_isolation','tensor_checks_passed')):
        raise RuntimeError('Dataset integration report invalid')
    rows = load_audited_pairs(args.audit_dir)
    ids = choose_groups([r for r in rows if r['split']=='train'], 128, 42)
    if ids != dr['train_groups']:
        raise RuntimeError('Training groups differ from integration check')
    train = AuditedRestorationDataset(rows,'train',group_ids=ids,patch_size=128,seed=42)
    val = AuditedRestorationDataset(rows,'validation',patch_size=128,seed=42)
    if len(train)!=128 or len(val)!=330 or set(train.group_ids)&set(val.group_ids):
        raise RuntimeError('Unexpected dataset size or split overlap')
    vl = DataLoader(val,batch_size=1,shuffle=False,num_workers=0)
    out = ROOT/'outputs/restormer/phase2_pilot'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    config = dict(seed=42, epochs=args.epochs, train_groups=ids, patch_size=128, batch_size=1, lr=1e-5,
                  weight_decay=1e-4, loss='L1', precision='float32', device=str(device), pair_csv_sha256=EXPECTED_PAIRS_SHA,
                  starting_checkpoint_sha256=START_SHA, model_mode='eval_with_autograd', validation_protocol='330 fixed float RGB patches')
    report = dict(status='running', config=config, results=[], test_data_used=False, independent_test_validated=False)
    write_json(out/'report.json', report)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    try:
        print('FT0 baseline validation', flush=True)
        model=load_start(device)
        baseline, patches=validate(model,vl,device)
        del model
        release(device)
        report['FT0']=baseline
        write_json(out/'FT0_validation.json',patches)
        write_json(out/'report.json',report)
        for mode in ('FT1','FT2'):
            torch.manual_seed(42)
            result=run_arm(mode,train,vl,baseline,out,device,args.epochs,config)
            report['results'].append(result)
            write_json(out/'report.json',report)
            release(device)
        a,b=report['results']
        report['identical_training_input_sequences']=all(x['training_input_sha256']==y['training_input_sha256'] for x,y in zip(a['history'],b['history']))
        if not report['identical_training_input_sequences']:
            raise RuntimeError('Training input sequence mismatch')
        report['status']='completed'
    except BaseException as exc:
        report['status']='failed'
        report['error']=repr(exc)
        raise
    finally:
        report['protected_files_preserved']=verify()
        if not report['protected_files_preserved']:
            report['status']='integrity_failure'
        write_json(out/'report.json',report)
        print('Report:',out/'report.json',flush=True)
    if report['status']!='completed':
        raise SystemExit(1)

if __name__=='__main__':
    main()
