"""Audited Heavy Rain pairs; deterministic group-balanced training and fixed validation crops."""
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_PAIRS_SHA = '7ff25f55a72b4d3fb0586975fc18da5dfdde2d26b4179fe297029387513c5e8a'
EXPECTED_MANIFEST = 'bf281ac4eca184dc12a0ab4dc7c3ec2c66b95ed3eb73adfae1f8fb70e48f2e97'


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_audited_pairs(audit_dir):
    """Require the exact reviewed CSV, passing audit and unchanged protected inputs."""
    from phase2_checks.audit_restormer_training_data import PROTECTED, resolve, inspect_image
    audit_dir = Path(audit_dir)
    report = json.loads((audit_dir / 'report.json').read_text(encoding='utf-8-sig'))
    if (report['status'] != 'audit_complete' or not report['protected_files_preserved']
        or report['manifest_sha256'] != EXPECTED_MANIFEST
        or report['cross_split_scene_overlap'] or report['cross_split_pixel_duplicates']
        or report['excluded_count'] != 0 or report['verified_pixel_alias_count'] != 8
        or report['phase1_training_audit']['status'] != 'no_detected_overlap'):
        raise RuntimeError('Audit is not the reviewed passing audit')
    for path, expected in PROTECTED.items():
        if digest(path) != expected:
            raise RuntimeError(f'Protected file changed: {path}')
    pairs_path = audit_dir / 'eligible_pairs.csv'
    if digest(pairs_path) != EXPECTED_PAIRS_SHA:
        raise RuntimeError('Pair CSV differs from the reviewed audit; do not bypass this check')
    with pairs_path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for role in ('rainy', 'clean'):
            row[f'{role}_path'] = str(resolve(row[f'{role}_path']))
        row['width'], row['height'] = int(row['width']), int(row['height'])
    groups = defaultdict(set)
    for row in rows:
        groups[row['scene_group_id']].add(row['split'])
    if any(len(s) != 1 for s in groups.values()):
        raise RuntimeError('Cross-split group overlap')
    if len(rows) != 892 or sum(r['split']=='train' for r in rows) != 782 or sum(r['split']=='validation' for r in rows) != 110:
        raise RuntimeError('Unexpected pair counts')
    # Recheck actual pixels once before training, rather than trusting paths alone.
    cache = {}
    for i, row in enumerate(rows, 1):
        for role in ('rainy', 'clean'):
            p = Path(row[f'{role}_path'])
            if p not in cache:
                cache[p] = inspect_image(p)
            info = cache[p]
            if info['pixel_sha256'] != row[f'{role}_pixel_sha256'] or (info['width'], info['height']) != (row['width'], row['height']):
                raise RuntimeError(f'Image changed: {p}')
        if i % 100 == 0:
            print(f'Integrity recheck: {i}/{len(rows)} pairs', flush=True)
    return rows


def choose_groups(rows, count, seed=42):
    groups = sorted({r['scene_group_id'] for r in rows})
    if not 1 <= count <= len(groups):
        raise ValueError('Invalid number of groups')
    return sorted(random.Random(seed).sample(groups, count))


def sample_rng(seed, epoch, identity):
    key = f'{seed}:{epoch}:{identity}'.encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], 'big'))


class AuditedRestorationDataset(Dataset):
    def __init__(self, rows, split, patch_size=128, group_ids=None, seed=42):
        if split not in ('train', 'validation') or patch_size < 32 or patch_size % 8:
            raise ValueError('Invalid split or patch size')
        self.split, self.patch_size, self.seed = split, patch_size, seed
        self.epoch = 0
        self.groups = defaultdict(list)
        for row in rows:
            if row['split'] == split:
                self.groups[row['scene_group_id']].append(row)
        if group_ids is None:
            group_ids = sorted(self.groups)
        self.group_ids = sorted(group_ids)
        if not self.group_ids or len(set(self.group_ids)) != len(self.group_ids) or any(g not in self.groups for g in self.group_ids):
            raise ValueError('Invalid selected groups')
        for g in self.group_ids:
            self.groups[g].sort(key=lambda r: r['image_id'])
            if any(min(int(r['width']), int(r['height'])) < patch_size for r in self.groups[g]):
                raise ValueError(f'Patch too large: {g}')
            if split == 'validation' and len(self.groups[g]) != 1:
                raise ValueError(f'Ambiguous validation group: {g}')

    def set_epoch(self, epoch):
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError('Invalid epoch')
        self.epoch = epoch

    def __len__(self):
        return len(self.group_ids) * (1 if self.split == 'train' else 3)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        g = self.group_ids[index if self.split == 'train' else index // 3]
        rng = sample_rng(self.seed, self.epoch, g)
        row = rng.choice(self.groups[g]) if self.split == 'train' else self.groups[g][0]
        size = self.patch_size
        with Image.open(row['rainy_path']) as im:
            rainy = im.convert('RGB')
        with Image.open(row['clean_path']) as im:
            clean = im.convert('RGB')
        w, h = rainy.size
        if clean.size != rainy.size or (w,h) != (int(row['width']),int(row['height'])) or min(w,h) < size:
            raise RuntimeError(f'Pair dimensions changed: {g}')
        if self.split == 'train':
            x, y = rng.randint(0,w-size), rng.randint(0,h-size)
        else:
            # Fixed diagonal crops at 25%, 50%, 75% of valid coordinate range.
            fraction = (index % 3 + 1) / 4
            x, y = round((w-size)*fraction), round((h-size)*fraction)
        box = (x,y,x+size,y+size)
        rainy, clean = rainy.crop(box), clean.crop(box)
        if self.split == 'train':
            for op in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
                if rng.random() < .5:
                    rainy, clean = rainy.transpose(op), clean.transpose(op)
            turns = rng.randrange(4)
            if turns:
                op = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)[turns-1]
                rainy, clean = rainy.transpose(op), clean.transpose(op)
        def tensor(im):
            return torch.from_numpy(np.array(im, dtype=np.uint8, copy=True)).permute(2,0,1).float().div_(255)
        return {'rainy': tensor(rainy), 'clean': tensor(clean), 'scene_group_id': g,
                'image_id': row['image_id'], 'crop_xy': torch.tensor([x,y])}
