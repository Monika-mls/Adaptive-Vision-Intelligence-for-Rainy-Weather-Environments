"""Read-only audit of explicit Heavy Rain restoration pairs and historical split isolation."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch
from vision.severity_phase2.dataset import DEFAULT_MANIFEST, load_verified_manifest
from vision.severity_phase2.prepare_realrain import inspect_image
from vision.deraining.vdmamba.heavy_dataset import HeavyRainDataset

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / DEFAULT_MANIFEST
LEGACY = ROOT / 'docs/severity_labels.csv'
CHECKPOINT = ROOT / 'outputs/restormer/finetune/20261030_210003_966091/best.pt'
PROTECTED = {
    MANIFEST: 'bf281ac4eca184dc12a0ab4dc7c3ec2c66b95ed3eb73adfae1f8fb70e48f2e97',
    LEGACY: 'c17be05e73f20b08bc5c2921cd7305b14b40ff669be1ffbd78d461214a44e69f',
    CHECKPOINT: 'cc43ddf709a61d28c10b8cdda9dcdfed1ef9bdd3c487a49f5c7e6f609e4f6d7f',
}
PATCH_SIZE = 128


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str), encoding='utf-8')


def resolve(value):
    p = Path(value.strip().replace('\\', '/'))
    if not value.strip() or '..' in p.parts:
        raise ValueError(f'Invalid path: {value}')
    base = (ROOT / 'datasets').resolve()
    for candidate in ([p] if p.is_absolute() else [base / p, ROOT / p]):
        candidate = candidate.resolve()
        if candidate.is_relative_to(base) and candidate.is_file():
            return candidate
    raise FileNotFoundError(value)


def normalized(value):
    return value.strip().replace('\\', '/')


def build_pair_plan(records, legacy_records):
    """Pure metadata check: group for isolation, explicit paths for pairing."""
    old = defaultdict(list)
    for r in legacy_records:
        if r['severity'].strip().lower() == 'heavy':
            old[(r['split'], r['image_id'])].append(r)
    clean = defaultdict(list)
    groups = defaultdict(set)
    hashes = defaultdict(set)
    for r in records:
        groups[r['scene_group_id']].add(r['split'])
        hashes[r['pixel_sha256']].add(r['split'])
        if r['severity'] == 'No Rain':
            clean[(r['split'], r['scene_group_id'])].append(r)
    if any(len(s) != 1 for s in groups.values()) or any(len(s) != 1 for s in hashes.values()):
        raise RuntimeError('Cross-split overlap in finalized manifest')
    plan = []
    seen = set()
    for r in records:
        if r['severity'] != 'Heavy':
            continue
        key = (r['split'], r['image_id'])
        if key in seen or len(old[key]) != 1:
            raise RuntimeError(f'Ambiguous original Heavy record: {key}')
        seen.add(key)
        original = old[key][0]
        if not r['clean_path'].strip() or any(normalized(r[a]) != normalized(original[b]) for a,b in [('image_path','rainy_path'),('clean_path','clean_path')]):
            raise RuntimeError(f'Original pair mapping mismatch: {key}')
        refs = clean[(r['split'], r['scene_group_id'])]
        if not refs:
            raise RuntimeError(f'No retained clean reference in group: {key}')
        direct = [c for c in refs if normalized(c['image_path']) == normalized(r['clean_path'])]
        if len(direct) > 1:
            raise RuntimeError(f'Ambiguous clean path: {key}')
        plan.append((r, direct or refs, bool(direct)))
    return plan


def audit_pairs(plan):
    pairs, exclusions = [], []
    # Only retain metadata, not decoded image tensors.
    cache = {}
    def info(path):
        if path not in cache:
            cache[path] = inspect_image(path)
        return cache[path]
    for i, (r, refs, direct) in enumerate(plan, 1):
        key = f"{r['split']}/{r['image_id']}"
        rainy_path, clean_path = resolve(r['image_path']), resolve(r['clean_path'])
        rainy, clean = info(rainy_path), info(clean_path)
        size = (int(r['width']), int(r['height']))
        if rainy['pixel_sha256'] != r['pixel_sha256'] or (rainy['width'], rainy['height']) != size:
            raise RuntimeError(f'Rainy image differs from manifest: {key}')
        if (clean['width'], clean['height']) != size or min(size) < PATCH_SIZE:
            exclusions.append({'key': key, 'reason': 'dimension_or_patch_mismatch'})
            continue
        matches = []
        for ref in refs:
            path = resolve(ref['image_path'])
            decoded = info(path)
            if decoded['pixel_sha256'] != ref['pixel_sha256'] or (decoded['width'], decoded['height']) != (int(ref['width']), int(ref['height'])):
                raise RuntimeError(f'Retained clean image differs from manifest: {path}')
            if decoded['pixel_sha256'] == clean['pixel_sha256'] and (decoded['width'], decoded['height']) == size:
                matches.append(ref)
        if len(matches) != 1:
            exclusions.append({'key': key, 'reason': 'no_unique_pixel_verified_retained_reference', 'matches': len(matches)})
            continue
        if rainy['pixel_sha256'] == clean['pixel_sha256']:
            exclusions.append({'key': key, 'reason': 'identical_rainy_clean_pixels'})
            continue
        pairs.append(dict(split=r['split'], scene_group_id=r['scene_group_id'], scene_id=r['image_id'], image_id=r['image_id'], rainy_path=str(rainy_path), clean_path=str(clean_path), width=size[0], height=size[1], rainy_pixel_sha256=rainy['pixel_sha256'], clean_pixel_sha256=clean['pixel_sha256'], retained_clean_path=str(resolve(matches[0]['image_path'])), reference_mapping='direct' if direct else 'verified_pixel_alias'))
        if i % 50 == 0 or i == len(plan):
            print(f'Inspected {i}/{len(plan)} pairs', flush=True)
    return pairs, exclusions


def cross_split_duplicates(pairs):
    index = defaultdict(list)
    for p in pairs:
        for role in ('rainy', 'clean'):
            index[p[f'{role}_pixel_sha256']].append(dict(split=p['split'], image_id=p['image_id'], role=role))
    return [{'pixel_sha256': h, 'entries': entries} for h, entries in index.items() if len({e['split'] for e in entries}) > 1]


def historical_audit(pairs):
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    config = checkpoint.get('config', {})
    del checkpoint
    result = dict(configuration=config, historical_membership_verified=False, historical_dataset_reconstructed=False, train_count=None, scene_id_overlap=[], path_overlap=[], pixel_overlap=[], pixel_scan_complete=False, status='needs_review')
    count = config.get('train_count') if isinstance(config, dict) else None
    result['train_count'] = count
    if type(count) is not int or count < 1:
        result['reason'] = 'Missing valid historical train_count'
        return result
    legacy = HeavyRainDataset(root=ROOT, split='train', patch_size=64, augment=False, limit=count)
    if len(legacy) != count:
        raise RuntimeError('Historical training count mismatch')
    result['historical_dataset_reconstructed'] = True
    val = [p for p in pairs if p['split'] == 'validation']
    ids = {p['image_id'] for p in val} | {p['scene_group_id'].rsplit(':',1)[-1] for p in val}
    paths = {Path(p[f'{role}_path']).resolve() for p in val for role in ('rainy','clean')}
    hashes = defaultdict(list)
    for p in val:
        for role in ('rainy','clean'):
            hashes[p[f'{role}_pixel_sha256']].append(dict(image_id=p['image_id'], role=role))
    for i, s in enumerate(legacy.samples, 1):
        image_id = str(s['image_id'])
        if image_id in ids:
            result['scene_id_overlap'].append(image_id)
        for role in ('rainy','clean'):
            path = Path(s[role]).resolve()
            if path in paths:
                result['path_overlap'].append(dict(image_id=image_id, role=role, path=str(path)))
            h = inspect_image(path)['pixel_sha256']
            if h in hashes:
                result['pixel_overlap'].append(dict(image_id=image_id, role=role, validation_matches=hashes[h]))
        if i % 50 == 0 or i == count:
            print(f'Historical scan {i}/{count}', flush=True)
    result['pixel_scan_complete'] = True
    result['status'] = 'overlap_detected' if any(result[k] for k in ('scene_id_overlap','path_overlap','pixel_overlap')) else 'no_detected_overlap'
    result['limitation'] = 'Reconstructed using current legacy manifest and loader plus checkpoint train_count; original historical membership not independently proven.'
    return result


def main():
    output = ROOT / 'outputs/restormer/training_data_audit' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='failed', training_performed=False, test_data_used=False, independent_test_validated=False, patch_size=PATCH_SIZE)
    try:
        for path, expected in PROTECTED.items():
            if digest(path) != expected:
                raise RuntimeError(f'Fingerprint mismatch: {path}')
            print(f'[PASS] Verified: {path}', flush=True)
        records = load_verified_manifest(MANIFEST)
        plan = build_pair_plan(records, read_csv(LEGACY))
        planned = Counter(r['split'] for r, _, _ in plan)
        if planned != {'train':782, 'validation':110}:
            raise RuntimeError(f'Unexpected Heavy counts: {planned}')
        pairs, exclusions = audit_pairs(plan)
        counts = Counter(p['split'] for p in pairs)
        duplicates = cross_split_duplicates(pairs)
        report.update(heavy_records=len(plan), eligible_pairs=len(pairs), pair_counts={s:counts[s] for s in ('train','validation')}, unique_scene_groups={s:len({p['scene_group_id'] for p in pairs if p['split']==s}) for s in ('train','validation')}, verified_pixel_alias_count=sum(p['reference_mapping']=='verified_pixel_alias' for p in pairs), excluded_count=len(exclusions), exclusions=exclusions, cross_split_scene_overlap=[], cross_split_pixel_duplicates=duplicates, manifest_sha256=PROTECTED[MANIFEST], legacy_manifest_sha256=PROTECTED[LEGACY])
        write_json(output / 'excluded_pairs.json', exclusions)
        if pairs:
            with (output / 'eligible_pairs.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
                writer.writeheader(); writer.writerows(pairs)
        historical = historical_audit(pairs)
        report['phase1_training_audit'] = historical
        write_json(output / 'phase1_training_audit.json', historical)
        report['status'] = 'blocked' if exclusions or duplicates or counts != planned else ('audit_complete' if historical['status']=='no_detected_overlap' else 'historical_review_required')
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        report['protected_files_preserved'] = all(p.is_file() and digest(p)==h for p,h in PROTECTED.items())
        if not report['protected_files_preserved']:
            report['status'] = 'integrity_failure'
        report['limitations'] = ['Exact decoded-pixel duplicate checks only; no perceptual near-duplicate or independent visual alignment audit.', 'Historical membership reconstructed, not independently verified.', 'Development validation only; external pretraining overlap unknown.']
        write_json(output / 'report.json', report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('phase1_training_audit','exclusions','cross_split_pixel_duplicates')}, indent=2, default=str), flush=True)
        print('Output:', output, flush=True)
    if report['status'] != 'audit_complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
