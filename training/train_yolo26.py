"""EcoVision YOLO26 instance segmentation training on a prepared YOLO dataset.
Run on Colab GPU. Does not modify source images, labels or Stage 4 weights.
"""
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def audit(root):
    root = Path(root).resolve()
    seen = {}
    counts = {}
    for split in ('train', 'val', 'test'):
        folder = root / 'images' / split
        images = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXTS)
        if not images:
            raise ValueError(f'Missing or empty split: {folder}')
        positive = negative = 0
        stems = set()
        for image in images:
            rel = image.relative_to(folder).with_suffix('.txt')
            if rel in stems:
                raise ValueError(f'Multiple images share label: {rel} in {split}')
            stems.add(rel)
            label = root / 'labels' / split / rel
            if not label.is_file():
                raise ValueError(f'Missing explicit label: {label}')
            lines = label.read_text(encoding='utf-8').splitlines()
            lines = [line.split() for line in lines if line.strip()]
            for line in lines:
                if line[0] != '0' or len(line) < 7 or (len(line)-1) % 2:
                    raise ValueError(f'Invalid single-class segmentation polygon: {label}')
                xy = [float(x) for x in line[1:]]
                if not all(math.isfinite(x) and 0 <= x <= 1 for x in xy):
                    raise ValueError(f'Invalid normalized coordinates: {label}')
                if len(set(zip(xy[::2], xy[1::2]))) < 3:
                    raise ValueError(f'Degenerate polygon: {label}')
            positive += bool(lines)
            negative += not lines
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in seen and seen[digest][0] != split:
                raise ValueError(f'Exact duplicate across splits: {image} and {seen[digest][1]}')
            seen[digest] = (split, image)
        if not positive or not negative:
            raise ValueError(f'{split} needs both labeled waste and verified clean images.')
        counts[split] = {'positive': positive, 'negative': negative, 'total': len(images)}
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--imgsz', type=int, default=1024)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--name', default='yolo26s_waste_v1')
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--resume', type=Path, default=None)
    a = p.parse_args()
    root = a.dataset.resolve()
    counts = audit(root)
    print(json.dumps(counts, indent=2))
    print('Exact cross-split duplicates checked; near duplicates and hotspot groups need manual verification.')
    if a.audit_only:
        return
    import torch
    import ultralytics
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime in Colab before training.')
    print('GPU:', torch.cuda.get_device_name(0), '| Ultralytics:', ultralytics.__version__)
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    run = a.output / a.name
    # Keep a stable data path for Colab resume. Existing files are not overwritten.
    data = a.output / f'{a.name}_data.yaml'
    import yaml
    config = {'path': str(root), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test', 'names': {0:'waste'}}
    if data.exists() and yaml.safe_load(data.read_text()) != config:
        raise ValueError(f'Existing data configuration differs: {data}')
    data.write_text(yaml.safe_dump(config, sort_keys=False))
    if a.resume:
        if not a.resume.is_file():
            raise FileNotFoundError(a.resume)
        if a.resume.resolve() != (run / 'weights' / 'last.pt').resolve():
            raise ValueError('Resume must point to this run\'s weights/last.pt.')
        model = YOLO(str(a.resume))
        model.train(resume=True)
    else:
        if run.exists():
            raise FileExistsError(f'Run already exists: {run}; choose a new name or resume.')
        model = YOLO('yolo26s-seg.pt')
        model.train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                    device=0, optimizer='auto', seed=0, patience=15, amp=True,
                    workers=2, save=True, save_period=5, project=str(a.output),
                    name=a.name, exist_ok=False)
    best = Path(model.trainer.save_dir) / 'weights' / 'best.pt'
    target = a.output / f'best_{a.name}.pt'
    shutil.copy2(best, target)
    print('Saved candidate:', target)
    print('Use the validation set for threshold tuning; keep the independent test set untouched until final comparison.')


if __name__ == '__main__':
    main()
