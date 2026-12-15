"""EcoVision Stage 4: mine candidates for manual hard-negative verification.
Run from C:\\Model1 using the existing waste environment.
This script never changes model weights, source images, or training labels.
"""
import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
FIELDS = ['source_image', 'detected_regions', 'coverage_percent',
          'app_waste_verdict', 'max_confidence', 'status', 'review_original',
          'review_preview', 'error']


def combine_masks(result, height, width):
    union = np.zeros((height, width), dtype=bool)
    if result.masks is None:
        return union, 0
    masks = result.masks.data.cpu().numpy() > 0.5
    for mask in masks:
        if mask.shape != (height, width):
            mask = cv2.resize(mask.astype(np.uint8), (width, height),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
        union |= mask
    return union, len(masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'Hard_Negatives_India'/'Candidates')
    parser.add_argument('--weights', type=Path, default=ROOT/'best_stage4.pt')
    parser.add_argument('--conf', type=float, default=0.35)
    parser.add_argument('--imgsz', type=int, default=1024)
    parser.add_argument('--min-cov', type=float, default=1.0)
    parser.add_argument('--min-regions', type=int, default=1)
    args = parser.parse_args()
    source = args.input.resolve()
    if not source.is_dir():
        parser.error(f'Candidate folder not found: {source}. Finish downloading first.')
    if not args.weights.is_file():
        parser.error(f'Model weights not found: {args.weights}')
    paths = sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        parser.error(f'No candidate images found in {source}')
    import torch
    from ultralytics import YOLO
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f'Images: {len(paths)} | Device: {device} | Weights: {args.weights}', flush=True)
    model = YOLO(str(args.weights))
    base = ROOT/'Hard_Negatives_India'
    run = base/'Mining_Review'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for sub in ('Originals', 'Previews'):
        (run/sub).mkdir(parents=True, exist_ok=True)
    (base/'Verified').mkdir(parents=True, exist_ok=True)
    (base/'Test').mkdir(parents=True, exist_ok=True)
    rows = []
    for index, path in enumerate(paths, 1):
        rel = path.relative_to(source)
        row = dict.fromkeys(FIELDS, '')
        row['source_image'] = str(path)
        try:
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert('RGB')
            image.thumbnail((1600, 1600))
            rgb = np.array(image)
            h, w = rgb.shape[:2]
            result = model.predict(image, conf=args.conf, imgsz=args.imgsz,
                                   retina_masks=True, device=device, verbose=False)[0]
            union, n = combine_masks(result, h, w)
            cov = float(100*union.mean())
            verdict = n >= args.min_regions and cov >= args.min_cov
            max_conf = float(result.boxes.conf.max().item()) if result.boxes is not None and len(result.boxes) else 0.0
            row.update(detected_regions=n, coverage_percent=round(cov, 4),
                       app_waste_verdict=verdict, max_confidence=round(max_conf, 4),
                       status='REVIEW' if n else 'NO_DETECTION')
            if n:
                original = run/'Originals'/rel
                preview = run/'Previews'/rel.parent/(rel.name + '.jpg')
                original.parent.mkdir(parents=True, exist_ok=True)
                preview.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, original)
                overlay = rgb.copy()
                overlay[union] = (0.6*overlay[union] + 0.4*np.array([255, 100, 0])).astype(np.uint8)
                contours, _ = cv2.findContours(union.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, (255,255,0), 2)
                cv2.putText(overlay, f'Coverage {cov:.2f}% | Regions {n}', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 4, cv2.LINE_AA)
                cv2.putText(overlay, f'Coverage {cov:.2f}% | Regions {n}', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 1, cv2.LINE_AA)
                Image.fromarray(overlay).save(preview, quality=92)
                row.update(review_original=str(original), review_preview=str(preview))
        except Exception as exc:
            row.update(status='ERROR', error=str(exc))
            print(f'Error: {rel}: {exc}', flush=True)
        rows.append(row)
        if index % 10 == 0 or index == len(paths):
            print(f'Processed {index}/{len(paths)}', flush=True)
        # Checkpoint the CSV so completed results survive an interruption.
        with (run/'mining_results.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    rows.sort(key=lambda r: (r['status'] == 'REVIEW', r['app_waste_verdict'] is True,
                             float(r['coverage_percent'] or 0)), reverse=True)
    with (run/'mining_results.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    flagged = sum(r['status'] == 'REVIEW' for r in rows)
    app_flagged = sum(r['status'] == 'REVIEW' and r['app_waste_verdict'] is True for r in rows)
    errors = sum(r['status'] == 'ERROR' for r in rows)
    print(f'\nTotal: {len(rows)}\nDetected candidates to review: {flagged}\n'
          f'Meet app waste threshold: {app_flagged}\n'
          f'No detection: {sum(r["status"] == "NO_DETECTION" for r in rows)}\nErrors: {errors}')
    print(f'Review folder: {run}')
    print('Copy ONLY manually confirmed waste-free original images into Verified.\n'
          'Do not train on the previews. Keep independent test scenes separate.')


if __name__ == '__main__':
    main()
