"""Prepare EcoVision's existing SAM3 binary masks for YOLO instance segmentation.

Reads review ZIPs and verified hard-negative images; never edits Drive inputs.
Connected mask regions serve as waste instances, not individual object identities.
Run on Colab after mounting Drive. Requires NumPy, Pillow, contourpy.
"""
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import io
import json
import random
import re
import shutil
import zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from contourpy import contour_generator

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
SPLITS = ("train", "val", "test")
RATIOS = np.array([.8, .1, .1])
KNOWN_REVIEW = {26, 27, 45, 46}
KNOWN_MINOR = {35, 87}


def natural_key(s):
    return [(0, int(v)) if v.isdigit() else (1, v.casefold())
            for v in re.split(r"(\d+)", str(s))]


def eligible(name):
    p = PurePosixPath(name.replace("\\", "/"))
    return (p.suffix.lower() in EXTS and
            not any(part.startswith(".") or part == "__MACOSX" for part in p.parts))


def entries(z, folder, valid_ext):
    out = {}
    for info in z.infolist():
        if info.is_dir() or not eligible(info.filename):
            continue
        p = PurePosixPath(info.filename.replace("\\", "/"))
        if p.parent.name != folder or p.suffix.lower() not in valid_ext:
            continue
        if p.stem in out:
            raise ValueError(f"Duplicate {folder} ID {p.stem} in {z.filename}")
        out[p.stem] = info
    return out


def id_number(s):
    match = re.fullmatch(r"img_(\d+)", s)
    if not match:
        raise ValueError(f"Unexpected positive ID: {s!r}")
    return int(match.group(1))


def decode_image(data, exif=False):
    with Image.open(io.BytesIO(data)) as im:
        if exif:
            im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def mask_array(data):
    with Image.open(io.BytesIO(data)) as im:
        a = np.asarray(im.convert("L"))
    vals = np.unique(a)
    if not np.isin(vals, [0, 1, 255]).all():
        raise ValueError(f"Mask not binary; sample values {vals[:12]}")
    return a > 0


def area(points):
    x, y = points.T
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2


def simplify_open(points, tolerance=.55):
    """Ramer-Douglas-Peucker, iterative, with a sub-pixel tolerance."""
    if len(points) <= 2:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points)-1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p = points[a+1:b] - points[a]
        d = points[b] - points[a]
        den = np.dot(d, d)
        if den:
            t = np.clip((p @ d) / den, 0, 1)
            dist2 = np.sum((p-t[:, None]*d)**2, axis=1)
        else:
            dist2 = np.sum(p*p, axis=1)
        j = int(np.argmax(dist2))
        if dist2[j] > tolerance*tolerance:
            k = a+1+j
            keep[k] = True
            stack.extend([(a,k),(k,b)])
    return points[keep]


def simplify_closed(points):
    if len(points) < 5:
        return points
    # Split a closed ring at a distant vertex so no line has zero length.
    k = int(np.argmax(np.sum((points-points[0])**2, axis=1)))
    if k == 0:
        return points
    a = simplify_open(points[:k+1])
    b = simplify_open(np.vstack([points[k:], points[0]]))
    return np.vstack([a[:-1], b[:-1]])


def polygons(mask):
    """Extract outer contours with marching squares; interior holes are audited."""
    h, w = mask.shape
    if not mask.any():
        return [], 0.0, 0.0, 0.0
    z = np.pad(mask.astype(np.float32), 1)
    gen = contour_generator(x=np.arange(w+2)-1., y=np.arange(h+2)-1.,
                            z=z, fill_type="OuterOffset", corner_mask=False)
    vertices, offsets = gen.filled(.5, 1.5)
    lines, all_points = [], []
    for v, off in zip(vertices, offsets):
        # YOLO polygon format cannot express interior holes independently.
        p = v[int(off[0]):int(off[1])]
        if len(p) > 1 and np.allclose(p[0], p[-1]):
            p = p[:-1]
        if len(p) < 3 or area(p) < 4.0:
            continue
        simplified = simplify_closed(p)
        if len(simplified) >= 3:
            p = simplified
        p[:, 0] = np.clip(p[:, 0], 0, w-1)
        p[:, 1] = np.clip(p[:, 1], 0, h-1)
        if len(np.unique(p, axis=0)) < 3 or area(p) < .5:
            continue
        norm = p / np.array([w, h])
        lines.append("0 " + " ".join(f"{x:.7f}" for x in norm.ravel()))
        all_points.append(p)
    # Estimate rasterization fidelity against original masks.
    recon = Image.new("1", (w, h))
    draw = ImageDraw.Draw(recon)
    for p in all_points:
        coords = np.rint(p).astype(int)
        draw.polygon([tuple(x) for x in coords], fill=1)
    recon = np.asarray(recon, dtype=bool)
    union = np.logical_or(mask, recon).sum()
    iou = float(np.logical_and(mask, recon).sum()/union) if union else 1.
    original_pct = 100*float(mask.mean())
    polygon_pct = 100*float(recon.mean())
    return lines, original_pct, polygon_pct, iou


def fingerprints(im):
    gray = im.convert("L")
    d = np.asarray(gray.resize((9,8), Image.Resampling.LANCZOS))
    dh = int.from_bytes(np.packbits((d[:,1:] > d[:,:-1]).ravel()).tobytes(), "big")
    small = np.asarray(gray.resize((32,32), Image.Resampling.LANCZOS), dtype=np.float64)
    # Low-frequency DCT fingerprint (pHash-like) without additional packages.
    n = np.arange(32, dtype=np.float64)
    basis = np.cos(np.pi/32 * (n[None,:]+.5)*np.arange(8)[:,None])
    freq = (basis @ small @ basis.T).ravel()
    ph = int.from_bytes(np.packbits(freq > np.median(freq[1:])).tobytes(), "big")
    digest = hashlib.sha256(im.tobytes()+str(im.size).encode()).hexdigest()
    return dh, ph, digest


def load_positives(root, stage, expected):
    records, seen = [], set()
    archives = sorted(root.glob("Batch_*.zip"), key=natural_key)
    if not archives:
        raise FileNotFoundError(f"No Batch_*.zip in {root}")
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            ims = entries(z, "images", EXTS)
            masks = entries(z, "masks", {".png"})
            if not ims or ims.keys() != masks.keys():
                raise ValueError(f"Missing image/mask pairs in {archive.name}: "
                                 f"images without masks {sorted(ims.keys()-masks.keys())[:10]}; "
                                 f"masks without images {sorted(masks.keys()-ims.keys())[:10]}")
            if seen.intersection(ims):
                raise ValueError(f"Repeated positive IDs across archives: {sorted(seen.intersection(ims))[:10]}")
            seen.update(ims)
            empty = 0
            for uid in sorted(ims, key=natural_key):
                num = id_number(uid)
                data = z.read(ims[uid])
                im = decode_image(data)
                md = z.read(masks[uid])
                mask = mask_array(md)
                if mask.shape != (im.height, im.width):
                    raise ValueError(f"{archive.name}/{uid}: image {im.size} vs mask {mask.shape[::-1]}")
                lines, orig, approx, iou = polygons(mask)
                dh, ph, digest = fingerprints(im)
                # Never treat an empty or failed positive annotation as a negative image.
                status = "ready" if lines else "needs_nonempty_mask"
                empty += int(not lines)
                dest = stage/"images"/f"{uid}.jpg"
                # Preserve the actual SAM3 working JPEG bytes, including pixel alignment.
                if PurePosixPath(ims[uid].filename).suffix.lower() in {".jpg", ".jpeg"}:
                    dest.write_bytes(data)
                else:
                    im.save(dest, quality=95, subsampling=0)
                (stage/"masks"/f"{uid}.png").write_bytes(md)
                (stage/"labels"/f"{uid}.txt").write_text("\n".join(lines)+("\n" if lines else ""), encoding="utf-8")
                records.append(dict(id=uid, number=num, kind="waste", archive=archive.name,
                                    source=ims[uid].filename, status=status, dh=dh, ph=ph, digest=digest,
                                    polygons=len(lines), sam3_pct=round(orig,4), polygon_pct=round(approx,4),
                                    polygon_iou=round(iou,6), drift_pp=round(approx-orig,4),
                                    manual_review=("substantial_issue" if num in KNOWN_REVIEW else
                                                   "minor_issue" if num in KNOWN_MINOR else "")))
            print(f"{archive.name}: {len(ims)} aligned pairs; {empty} without usable polygons", flush=True)
    if {id_number(k) for k in seen} != set(range(1,expected+1)):
        actual = {id_number(k) for k in seen}
        target = set(range(1,expected+1))
        raise ValueError(f"Expected IDs 1-{expected}. Missing: {sorted(target-actual)[:20]}; extra: {sorted(actual-target)[:20]}")
    return records


def negative_items(path):
    if path.is_dir():
        for p in sorted(path.rglob("*"), key=natural_key):
            if p.is_file() and eligible(p.relative_to(path).as_posix()):
                yield p.relative_to(path).as_posix(), p.read_bytes()
    else:
        with zipfile.ZipFile(path) as z:
            for info in sorted(z.infolist(), key=lambda x:natural_key(x.filename)):
                if not info.is_dir() and eligible(info.filename):
                    yield info.filename, z.read(info)


def load_negatives(path, stage, positives):
    records = []
    known = {r["digest"] for r in positives}
    duplicates = set()
    for n, (source, data) in enumerate(negative_items(path), 1):
        im = decode_image(data, exif=True)
        im.thumbnail((1008,1008), Image.Resampling.LANCZOS)
        dh, ph, digest = fingerprints(im)
        uid = f"neg_{n:05d}"
        status = "ready"
        if digest in known:
            status = "duplicate_of_positive"
        elif digest in duplicates:
            status = "duplicate_negative"
        duplicates.add(digest)
        im.save(stage/"images"/f"{uid}.jpg", quality=94)
        (stage/"labels"/f"{uid}.txt").write_text("", encoding="utf-8")
        records.append(dict(id=uid, number=n, kind="negative", archive=path.name,
                            source=source, status=status, dh=dh, ph=ph, digest=digest,
                            polygons=0, sam3_pct="", polygon_pct="", polygon_iou="", drift_pp="",
                            manual_review="negative_assumed_verified"))
    if not records:
        raise ValueError(f"No negative images found at {path}")
    print(f"Hard negatives: {len(records)} images, {sum(r['status']=='ready' for r in records)} usable after exact duplicate checks", flush=True)
    return records


def split_groups(records, seed, block_size):
    # Conservative approximate grouping; site identifiers are not available.
    # Keep consecutive positive blocks and perceptual near-duplicates together.
    n = len(records)
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def join(a,b):
        a,b = find(a),find(b)
        if a != b:
            parent[b] = a
    blocks = {}
    for i,r in enumerate(records):
        if r["kind"] == "waste":
            block = (r["number"]-1)//block_size
            if block in blocks:
                join(i, blocks[block])
            else:
                blocks[block] = i
    for i in range(n):
        a = records[i]
        for j in range(i):
            b = records[j]
            if a["digest"] == b["digest"] or (
                (a["dh"] ^ b["dh"]).bit_count() <= 5 and
                (a["ph"] ^ b["ph"]).bit_count() <= 8):
                join(i,j)
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    rng = random.Random(seed)
    gs = list(groups.values())
    rng.shuffle(gs)
    def counts(g):
        p = sum(records[i]["kind"]=="waste" for i in g)
        return np.array([p,len(g)-p])
    gs.sort(key=len, reverse=True)
    total = np.array([sum(r["kind"]=="waste" for r in records),
                      sum(r["kind"]=="negative" for r in records)])
    target = RATIOS[:,None]*total
    actual = np.zeros((3,2), dtype=float)
    for group in gs:
        c = counts(group)
        errs = []
        for j in range(3):
            nxt = actual.copy()
            nxt[j] += c
            errs.append(np.sum((nxt-target)**2 / np.maximum(target,1)))
        s = int(np.argmin(errs))
        actual[s] += c
        gname = min(records[i]["id"] for i in group)
        for i in group:
            records[i]["split"] = SPLITS[s]
            records[i]["group"] = gname
    if any(not any(r["split"]==s and r["kind"]=="waste" for r in records) for s in SPLITS):
        raise RuntimeError("Grouping could not make positive train/val/test splits. Inspect site groups.")
    return actual.astype(int), len(gs)


def run(a):
    root, neg, output = a.archives, a.negatives, a.output
    if not root.is_dir():
        raise FileNotFoundError(root)
    if not neg.exists():
        candidates = [p for p in neg.parent.iterdir()
                      if p.name.casefold() in {"hard_negatives.zip", "hard_negatives"}]
        if len(candidates) != 1:
            raise FileNotFoundError(f"Specify the exact hard-negative ZIP or folder: {neg}")
        neg = candidates[0]
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new --output path for a fresh run.")
    stage = output.with_name(output.name+"_staging")
    if stage.exists():
        raise FileExistsError(f"Staging folder already exists: {stage}; choose a new --output.")
    for name in ("images","labels","masks"):
        (stage/name).mkdir(parents=True, exist_ok=True)
    all_rows = load_positives(root, stage, a.expected_positive)
    all_rows += load_negatives(neg, stage, all_rows)
    usable = [r for r in all_rows if r["status"] == "ready"]
    counts, groups = split_groups(usable, a.seed, a.block_size)
    for kind in ("images","labels","reference_masks"):
        for split in SPLITS:
            (output/kind/split).mkdir(parents=True, exist_ok=True)
    for r in usable:
        uid, s = r["id"], r["split"]
        for folder, ext in (("images",".jpg"),("labels",".txt")):
            shutil.move(stage/folder/f"{uid}{ext}", output/folder/s/f"{uid}{ext}")
        if r["kind"] == "waste":
            shutil.move(stage/"masks"/f"{uid}.png", output/"reference_masks"/s/f"{uid}.png")
    # Keep all excluded candidates and masks for later correction, not training.
    excluded = [r for r in all_rows if r["status"] != "ready"]
    if excluded:
        for r in excluded:
            r["split"] = "excluded"
        stage.rename(output/"excluded")
    else:
        shutil.rmtree(stage)
    yaml = (f"path: {json.dumps(str(output.resolve()))}\n"
            "train: images/train\nval: images/val\ntest: images/test\n"
            "names:\n  0: waste\n")
    (output/"data.yaml").write_text(yaml, encoding="utf-8")
    fields = ["id","kind","archive","source","status","split","group","polygons",
              "sam3_pct","polygon_pct","polygon_iou","drift_pp","manual_review","digest"]
    with (output/"dataset_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    positive = [r for r in usable if r["kind"]=="waste"]
    flags = [r for r in positive if abs(r["drift_pp"])>5 or r["polygon_iou"]<.85]
    with (output/"polygon_conversion_flags.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(flags)
    print("\nDataset prepared (approximate 80/10/10 grouped split):")
    print(f"{'Split':<10}{'Waste':>8}{'Negative':>10}{'Total':>9}")
    for s,c in zip(SPLITS,counts):
        print(f"{s:<10}{c[0]:>8}{c[1]:>10}{sum(c):>9}")
    print("Usable total:", len(usable), "| excluded:", len(excluded), "| groups:", groups)
    print("Mean polygon-vs-mask IoU:", round(float(np.mean([r["polygon_iou"] for r in positive])),4))
    print("Conversion flags (>5 percentage-point drift or IoU <0.85):",len(flags))
    print("Previously flagged images retained unless unusable:", sorted(KNOWN_REVIEW))
    print("Split is provisional: block and perceptual grouping cannot guarantee site independence.")
    print("Training data:", output/"data.yaml")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, default=Path("/content/drive/MyDrive/Annotated Dataset"))
    p.add_argument("--negatives", type=Path, default=Path("/content/drive/MyDrive/Hard_Negatives.zip"))
    p.add_argument("--output", type=Path, default=Path("/content/EcoVision_YOLO26_SAM3"))
    p.add_argument("--expected-positive", type=int, default=1185)
    p.add_argument("--block-size", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.expected_positive<1 or a.block_size<1:
        p.error("Positive counts and block size must be at least 1.")
    run(a)
