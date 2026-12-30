"""Bounded FT2 continuation on all audited training groups."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from phase2_checks import train_restormer_pilot as p
from vision.deraining.phase2_training_dataset import AuditedRestorationDataset, load_audited_pairs, EXPECTED_PAIRS_SHA

START = p.ROOT / 'outputs/restormer/phase2_pilot/20261212_224049_660823/FT2/best.pt'
SHA = '8727ab07323bc4ccf71d442c493225116c5961545e22a6125e1d6cc50b3723fc'


def main():
    from phase2_checks.audit_restormer_training_data import PROTECTED
    from vision.deraining.restormer_adapter import CHECKPOINT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-dir', required=True, type=Path)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 5:
        parser.error('Use 1–5 additional epochs')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    protected = {**PROTECTED, p.START:p.START_SHA, Path(CHECKPOINT):p.OFFICIAL_SHA,
                 START:SHA, args.audit_dir/'eligible_pairs.csv':EXPECTED_PAIRS_SHA}
    def verify():
        return all(p.digest(path)==expected for path,expected in protected.items())
    if not verify():
        raise RuntimeError('Protected input fingerprint mismatch')
    rows = load_audited_pairs(args.audit_dir)
    train = AuditedRestorationDataset(rows,'train',patch_size=128,seed=42)
    val = AuditedRestorationDataset(rows,'validation',patch_size=128,seed=42)
    if len(train)!=774 or len(val)!=330 or set(train.group_ids)&set(val.group_ids):
        raise RuntimeError('Unexpected dataset size or split overlap')
    vl = DataLoader(val,batch_size=1,shuffle=False,num_workers=0)
    out = p.ROOT/'outputs/restormer/phase2_extended'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    config = dict(seed=42, max_epochs=args.epochs, train_groups=train.group_ids,
                  patch_size=128,batch_size=1,lr=5e-6,weight_decay=1e-4,loss='L1',
                  precision='float32', device=str(device), starting_checkpoint_sha256=SHA,
                  pair_csv_sha256=EXPECTED_PAIRS_SHA, patience=2, min_delta_db=0.01,
                  optimizer_reset=True, epoch_offset=3, model_mode='eval_with_autograd')
    report = dict(status='running', config=config, history=[], test_data_used=False,
                  independent_test_validated=False, trainable_parameters=120463)
    p.write_json(out/'report.json',report)
    model = opt = params = None
    try:
        torch.manual_seed(42)
        torch.backends.cudnn.benchmark=False
        # Reuse the verified architecture loader; replace weights before any training.
        model = p.load_start(torch.device('cpu'))
        ckpt = torch.load(START,map_location='cpu',weights_only=True)
        model.load_state_dict(ckpt['params'],strict=True)
        del ckpt
        model.to(device).eval()
        params = p.configure(model,'FT2')
        frozen = p.fingerprint(model,False)
        initial = p.fingerprint(model,True)
        opt = torch.optim.AdamW(params,lr=config['lr'],weight_decay=1e-4,foreach=False)
        print('FT2 starting checkpoint validation',flush=True)
        baseline, patches = p.validate(model,vl,device)
        p.write_json(out/'validation_epoch_0.json',patches)
        report['baseline']=baseline
        best, best_epoch, best_path = baseline, 0, START
        stale=0
        anchor=baseline
        for epoch in range(1,args.epochs+1):
            print(f'Extended FT2 epoch {epoch}/{args.epochs}',flush=True)
            train.set_epoch(epoch+2)
            loader=DataLoader(train,batch_size=1,shuffle=True,num_workers=0,
                              generator=torch.Generator().manual_seed(45+epoch))
            tr=p.train_epoch(model,loader,opt,params,device)
            if tr['updates']!=774:
                raise RuntimeError('Unexpected training updates')
            opt.zero_grad(set_to_none=True)
            vs, patches=p.validate(model,vl,device)
            if p.fingerprint(model,False)!=frozen or p.fingerprint(model,True)==initial:
                raise RuntimeError('Parameter integrity failure')
            p.write_json(out/f'validation_epoch_{epoch}.json',patches)
            p.save_weights(out/'last.pt',model,'FT2_extended',epoch,vs,config)
            if p.score(vs)>p.score(best):
                best,best_epoch,best_path=vs,epoch,out/'best.pt'
                p.save_weights(best_path,model,'FT2_extended',epoch,vs,config)
            if (vs['infinite_psnr_count']>anchor['infinite_psnr_count'] or
                (vs['infinite_psnr_count']==anchor['infinite_psnr_count'] and
                 vs['mean_psnr'] is not None and anchor['mean_psnr'] is not None and
                 vs['mean_psnr']>=anchor['mean_psnr']+config['min_delta_db'])):
                stale=0
                anchor=vs
            else:
                stale+=1
            report['history'].append(dict(epoch=epoch,**tr,validation=vs))
            report.update(best_epoch=best_epoch,best_checkpoint=str(best_path),
                          best_checkpoint_sha256=p.digest(best_path),best_validation=best,
                          frozen_parameters_preserved=True, trainable_parameters_changed=True,
                          updates=774*epoch, early_stopped=stale>=config['patience'])
            p.write_json(out/'report.json',report)
            print(f'Epoch {epoch}: PSNR={vs["mean_psnr"]} SSIM={vs["mean_ssim"]} best={best_epoch}',flush=True)
            if stale>=config['patience']:
                break
        report['status']='completed'
    except BaseException as exc:
        report.update(status='failed',error=repr(exc))
        raise
    finally:
        opt=params=model=None
        p.release(device)
        report['protected_files_preserved']=verify()
        if not report['protected_files_preserved']:
            report['status']='integrity_failure'
        p.write_json(out/'report.json',report)
        print('Report:',out/'report.json',flush=True)
    if report['status']!='completed':
        raise SystemExit(1)

if __name__=='__main__':
    main()
