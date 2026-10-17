"""
autolabel.py - STEP 1 (teacher). Grounding DINO finds waste boxes from a text prompt,
SAM turns each box into a mask, masks are saved as YOLO-seg polygon labels.

- Resumable: images that already have a label file are skipped.
- --neg takes clean images (no waste); they get EMPTY label files so the model
  learns what "non-waste" looks like.

Tuned for: label EVERY piece of garbage, nothing else.
  - no maximum box size (dense piles / close-ups can fill the whole frame)
  - low detection threshold (0.2) and more garbage words in the prompts
  - masks that are mostly leaf-green (bushes, grass) are dropped (--veg_frac)
  - nearby pieces are merged into one filled region (--close)

Colab example:
  !python autolabel.py --src /content/waste_resized --out /content/waste_ds_b1
"""
import argparse
import csv
import glob
import os
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.ops import nms
from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                          SamModel, SamProcessor)

PROMPTS = ["plastic bag. transparent plastic. plastic wrapper. polythene bag. packet.",
           "sack. cloth. thermocol. foam. paper. cardboard. bottle. garbage. trash. waste."]
EXTS = (".jpg", ".jpeg", ".png", ".webp")


def list_images(folder):
    files = glob.glob(os.path.join(folder, "**", "*"), recursive=True)
    return sorted(f for f in files if f.lower().endswith(EXTS))


def load_image(path, max_side):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # fixes phone rotation
    im.thumbnail((max_side, max_side))
    return im


@torch.no_grad()
def detect(image, gd_proc, gd_model, device, grids, thr, min_box, overlap=1.3):
    """Grounding DINO on overlapping tiles -> boxes in full-image coordinates.
    No maximum box size: only tiny boxes (< min_box px) are dropped as noise."""
    W, H = image.size
    boxes, scores = [], []
    for n in grids:
        tw, th = min(int(W / n * overlap), W), min(int(H / n * overlap), H)
        for y0 in np.linspace(0, H - th, n).astype(int):
            for x0 in np.linspace(0, W - tw, n).astype(int):
                tile = image.crop((x0, y0, x0 + tw, y0 + th))
                for p in PROMPTS:
                    inp = gd_proc(images=tile, text=p, return_tensors="pt").to(device)
                    out = gd_model(**inp)
                    r = gd_proc.post_process_grounded_object_detection(
                        out, inp.input_ids, threshold=thr, text_threshold=thr,
                        target_sizes=[(th, tw)])[0]
                    for b, s in zip(r["boxes"].cpu().tolist(), r["scores"].cpu().tolist()):
                        bw, bh = b[2] - b[0], b[3] - b[1]
                        if bw < min_box or bh < min_box:
                            continue  # tiny boxes are noise
                        boxes.append([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0])
                        scores.append(float(s))
    if not boxes:
        return []
    keep = nms(torch.tensor(boxes, dtype=torch.float32),
               torch.tensor(scores, dtype=torch.float32), 0.6).tolist()
    return [boxes[i] for i in keep]


def leaf_map(image):
    """True where a pixel looks like leaf / grass green (saturated, not bright).
    Bright light-green plastic bags are brighter than this, so they are kept."""
    hsv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 30) & (h <= 90) & (s >= 70) & (v >= 30) & (v <= 190)


@torch.no_grad()
def boxes_to_mask(image, boxes, sam_proc, sam_model, device, leak, veg_frac):
    """SAM: one mask per box, union of all.
    - masks more than `leak` x their box area are SAM failures (spilled onto background) -> dropped
    - masks that are mostly leaf-green (> veg_frac) are vegetation, not garbage -> dropped
    Returns (union mask, number of masks dropped as vegetation)."""
    W, H = image.size
    union = np.zeros((H, W), bool)
    dropped_veg = 0
    if not boxes:
        return union, dropped_veg
    leaf = leaf_map(image) if veg_frac > 0 else None
    s_img = sam_proc(image, return_tensors="pt").to(device)
    emb = sam_model.get_image_embeddings(s_img["pixel_values"])
    for k in range(0, len(boxes), 16):
        chunk = boxes[k:k + 16]
        c = sam_proc(image, input_boxes=[chunk], return_tensors="pt").to(device)
        c.pop("pixel_values", None)
        c["image_embeddings"] = emb
        o = sam_model(**c, multimask_output=True)
        ms = sam_proc.image_processor.post_process_masks(
            o.pred_masks.cpu(), c["original_sizes"].cpu(), c["reshaped_input_sizes"].cpu())[0]
        best = o.iou_scores.cpu()[0].argmax(1)
        for i, b in enumerate(chunk):
            m = ms[i, best[i]].numpy()
            area = m.sum()
            if area == 0:
                continue
            if area > leak * max((b[2] - b[0]) * (b[3] - b[1]), 1):
                continue
            if leaf is not None and leaf[m].mean() > veg_frac:
                dropped_veg += 1
                continue
            union |= m
    return union, dropped_veg


def clean(mask, close_k):
    k = max(int(close_k), 1)
    u8 = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 40:
            u8[lab == i] = 0
    return u8.astype(bool)


def to_polygons(mask):
    """Mask -> YOLO-seg lines: '0 x1 y1 x2 y2 ...' (normalised)."""
    H, W = mask.shape
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in cnts:
        if cv2.contourArea(c) < 40:
            continue
        c = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(c) < 3:
            continue
        lines.append("0 " + " ".join(f"{x / W:.5f} {y / H:.5f}" for x, y in c))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder of images that contain waste")
    ap.add_argument("--out", required=True, help="dataset output folder")
    ap.add_argument("--neg", default=None, help="folder of clean images with NO waste")
    ap.add_argument("--limit", type=int, default=0, help="process only N images per folder (0 = all)")
    ap.add_argument("--start", type=int, default=0, help="skip the first N images per folder (for batches)")
    ap.add_argument("--offset", type=int, default=0,
                    help="added to every output name; use 250/500/750 for batches 2/3/4 so names never clash")
    ap.add_argument("--max_side", type=int, default=1280)
    ap.add_argument("--gd", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--sam", default="facebook/sam-vit-base")
    ap.add_argument("--grids", default="3", help="tile grids, e.g. 3 or 3,5 (more = slower, finds more)")
    ap.add_argument("--thr", type=float, default=0.2, help="detection threshold (lower = finds more)")
    ap.add_argument("--min_box", type=int, default=8, help="drop boxes smaller than this many px")
    ap.add_argument("--leak", type=float, default=3.0,
                    help="drop SAM masks larger than this x their box (SAM failures)")
    ap.add_argument("--veg_frac", type=float, default=0.5,
                    help="drop masks whose pixels are more than this fraction leaf-green (0 = off)")
    ap.add_argument("--close", type=int, default=15,
                    help="gap-closing kernel in px; bigger merges nearby pieces into one region")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    gd_proc = AutoProcessor.from_pretrained(a.gd)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(a.gd).to(device).eval()
    sam_proc = SamProcessor.from_pretrained(a.sam)
    sam_model = SamModel.from_pretrained(a.sam).to(device).eval()
    grids = [int(g) for g in a.grids.split(",")]

    for d in ("images", "labels", "preview"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)

    jobs = []
    for prefix, folder in (("w", a.src), ("n", a.neg)):
        if not folder:
            continue
        files = list_images(folder)
        end = a.start + a.limit if a.limit else len(files)
        # keep the GLOBAL index in the name, so batches never overwrite each other
        jobs += [(prefix, i, files[i]) for i in range(a.start, min(end, len(files)))]
    print("images to process:", len(jobs))

    csv_path = os.path.join(a.out, "summary.csv")
    new_csv = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as fh:
        wr = csv.writer(fh)
        if new_csv:
            wr.writerow(["name", "kind", "source_file", "boxes", "teacher_coverage_pct", "dropped_as_vegetation"])
        t0 = time.time()
        done = 0
        for n, (prefix, i, path) in enumerate(jobs, 1):
            name = f"{prefix}{i + a.offset:05d}"
            lab_path = os.path.join(a.out, "labels", name + ".txt")
            if os.path.exists(lab_path):
                continue  # already done (resume)
            image = load_image(path, a.max_side)
            image.save(os.path.join(a.out, "images", name + ".jpg"), quality=95)
            if prefix == "n":                      # clean image -> empty label
                open(lab_path, "w").close()
                wr.writerow([name, "negative", path, 0, 0.0, 0])
                fh.flush()
                continue
            boxes = detect(image, gd_proc, gd_model, device, grids, a.thr, a.min_box)
            raw, dveg = boxes_to_mask(image, boxes, sam_proc, sam_model, device, a.leak, a.veg_frac)
            mask = clean(raw, a.close)
            with open(lab_path, "w") as lf:
                lf.write("\n".join(to_polygons(mask)))
            base = np.array(image)
            edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT,
                                    np.ones((5, 5), np.uint8)).astype(bool)
            base[edge] = [255, 255, 0]
            Image.fromarray(base).save(os.path.join(a.out, "preview", name + ".jpg"), quality=85)
            cov = 100 * mask.mean()
            wr.writerow([name, "waste", path, len(boxes), round(cov, 1), dveg])
            fh.flush()
            done += 1
            el = time.time() - t0
            print(f"[{n}/{len(jobs)}] {name} boxes={len(boxes)} coverage={cov:.1f}% "
                  f"veg_dropped={dveg} | {el / done:.0f}s/img avg")
            torch.cuda.empty_cache()
    print("Done. Check", os.path.join(a.out, "preview"), "before training.")


if __name__ == "__main__":
    main()
