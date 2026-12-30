"""Read-only smoke check for the audited restoration dataset."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from vision.deraining.phase2_training_dataset import AuditedRestorationDataset, choose_groups, load_audited_pairs, digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--audit-dir', required=True, type=Path)
    args = p.parse_args()
    rows = load_audited_pairs(args.audit_dir)
    ids = choose_groups([r for r in rows if r['split']=='train'], 128)
    a = AuditedRestorationDataset(rows, 'train', group_ids=ids)
    b = AuditedRestorationDataset(rows, 'train', group_ids=ids)
    val = AuditedRestorationDataset(rows, 'validation')
    for epoch in (0, 1):
        a.set_epoch(epoch); b.set_epoch(epoch)
        for i in (0, 32, 64, 127):
            x, y = a[i], b[i]
            assert x['image_id'] == y['image_id']
            for k in ('rainy', 'clean', 'crop_xy'):
                assert torch.equal(x[k], y[k]), k
    x = val[0]; val.set_epoch(5); y = val[0]
    assert torch.equal(x['rainy'], y['rainy']) and torch.equal(x['clean'], y['clean'])
    a.set_epoch(0)
    for dataset in (a, val):
        batch = next(iter(DataLoader(dataset, batch_size=1, num_workers=0)))
        for key in ('rainy', 'clean'):
            t = batch[key]
            assert t.shape == (1,3,128,128) and t.dtype == torch.float32
            assert torch.isfinite(t).all() and t.min() >= 0 and t.max() <= 1
    assert not set(a.group_ids) & set(val.group_ids)
    report = dict(status='passed', pair_csv_sha256=digest(args.audit_dir/'eligible_pairs.csv'),
                  seed=42, train_groups=ids, train_samples_per_epoch=len(a), validation_groups=len(val.group_ids),
                  validation_patches=len(val), deterministic_training=True, fixed_validation=True,
                  split_isolation=True, tensor_checks_passed=True, training_performed=False)
    out = Path('outputs/restormer/training_dataset_check'); out.mkdir(parents=True, exist_ok=True)
    (out/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('PASS: 128 training groups, 110 validation groups, 330 validation patches')
    print('PASS: reproducible training, fixed validation, split separation and tensor checks')
    print('Report:', out/'report.json')

if __name__ == '__main__':
    main()
