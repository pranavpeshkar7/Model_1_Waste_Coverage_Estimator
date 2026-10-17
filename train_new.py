"""
train.py - STEP 2 (student). Trains YOLOv8-seg on the datasets made by autolabel.py.

One class only: waste. The goal is to outline garbage and report coverage %
(garbage area / image area), so besides mask mAP this script also reports how close
the model's predicted coverage % is to the label coverage % on the validation images.

STAGED TRAINING (Colab free tier, several sessions / accounts):
  Stage 1: --ds b1                 --model best_200.pt      --name stage1   -> best_stage1.pt
  Stage 2: --ds b1 b2              --model best_stage1.pt   --name stage2   -> best_stage2.pt
  Stage 3: --ds b1 b2 b3           --model best_stage2.pt   --name stage3   -> best_stage3.pt
  Stage 4: --ds b1 b2 b3 b4        --model best_stage3.pt   --name stage4   -> best_stage4.pt
Each stage starts from the previous weights and trains on ALL data so far (so earlier
batches are not forgotten).

CLEAN IMAGES: autolabel.py --neg makes n##### images with EMPTY labels. Add that folder to
--ds in every stage and grow --neg_n with the data (about 1 clean image per 6-8 waste images). The validation images are chosen by image number
(every 5th image), so they are the same in every stage and never used for training.

Colab example:
  !python train.py --ds /content/waste_ds_b1 --model best_200.pt --epochs 60 --name stage1
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def build_split(ds_list, val_every, work, neg_n):
    """Copy images+labels of all dataset folders into work/yolo with a fixed train/val split.
    Image number % val_every == 0 -> validation, so the split never changes between stages.
    Clean (no-waste) images are named n#####; only the first neg_n of them are used."""
    out = Path(work) / "yolo"
    if out.exists():
        shutil.rmtree(out)
    for sp in ("train", "val"):
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)
    n_train = n_val = n_neg = 0
    for ds in map(Path, ds_list):
        for img in sorted((ds / "images").glob("*.jpg")):
            lab = ds / "labels" / f"{img.stem}.txt"
            if not lab.exists():
                continue
            num = int("".join(ch for ch in img.stem if ch.isdigit()) or 0)
            is_neg = img.stem.startswith("n")
            if is_neg and num >= neg_n:
                continue  # keep the remaining clean images unused (reserve / test set)
            n_neg += is_neg
            sp = "val" if num % val_every == 0 else "train"
            shutil.copy(img, out / "images" / sp / img.name)
            shutil.copy(lab, out / "labels" / sp / lab.name)
            n_val += sp == "val"
            n_train += sp == "train"
    print(f"images: train={n_train} val={n_val}  (of which clean/no-waste: {n_neg})")
    if n_train == 0 or n_val == 0:
        raise SystemExit("Nothing to train on - check the --ds folders (need images/ and labels/).")
    yaml = out / "data.yaml"
    yaml.write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: waste\n")
    return yaml, out


def label_coverage(label_path, h, w):
    """Coverage % of the polygons in a YOLO-seg label file."""
    m = np.zeros((h, w), np.uint8)
    for line in Path(label_path).read_text().splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    return 100.0 * m.mean()


def coverage_report(best, out, imgsz, conf=0.15):
    """Predicted coverage % vs label coverage % on the validation images."""
    model = YOLO(str(best))
    gts, preds, names = [], [], []
    for img in sorted((out / "images" / "val").glob("*.jpg")):
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        gt = label_coverage(out / "labels" / "val" / f"{img.stem}.txt", h, w)
        r = model.predict(im, imgsz=imgsz, conf=conf, retina_masks=True, verbose=False)[0]
        pred = 0.0
        if r.masks is not None:
            m = r.masks.data.cpu().numpy() > 0.5
            if m.shape[1:] != (h, w):
                m = np.stack([cv2.resize(x.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
                              for x in m]).astype(bool)
            pred = 100.0 * m.any(0).mean()
        gts.append(gt)
        preds.append(pred)
        names.append(img.stem)
    gts, preds = np.array(gts), np.array(preds)
    err = np.abs(preds - gts)
    print("\nCOVERAGE % on validation images (label vs model)")
    print(f"  mean absolute error : {err.mean():.1f} percentage points")
    print(f"  mean label coverage : {gts.mean():.1f}%   mean predicted: {preds.mean():.1f}%")
    if len(gts) > 2 and gts.std() > 0 and preds.std() > 0:
        print(f"  correlation         : {np.corrcoef(gts, preds)[0, 1]:.2f}")
    print("  worst 5 images (name: label% -> predicted%):")
    for i in np.argsort(-err)[:5]:
        print(f"    {names[i]}: {gts[i]:.1f}% -> {preds[i]:.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", required=True, help="one or more folders made by autolabel.py")
    ap.add_argument("--model", default="yolov8s-seg.pt",
                    help="starting weights: best_200.pt, or the best_stageN.pt of the previous stage")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--val_every", type=int, default=5, help="every Nth image number goes to validation")
    ap.add_argument("--neg_n", type=int, default=10**9,
                    help="use only the first N clean (n#####) images, e.g. 40 / 80 / 120 / 160 per stage")
    ap.add_argument("--lr0", type=float, default=0.0,
                    help="0 = ultralytics auto. >0 = AdamW with this learning rate; use ~0.0005 when "
                         "fine-tuning from previous weights (a high auto rate can undo earlier learning)")
    ap.add_argument("--name", default="stage1", help="run name; also names the output best_<name>.pt")
    ap.add_argument("--project", default="waste_runs")
    ap.add_argument("--work", default="/content/work", help="where the train/val copy is built")
    a = ap.parse_args()

    yaml, out = build_split(a.ds, a.val_every, a.work, a.neg_n)
    model = YOLO(a.model)
    extra = {"optimizer": "AdamW", "lr0": a.lr0} if a.lr0 > 0 else {}
    model.train(data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                patience=20, seed=0, project=a.project, name=a.name, exist_ok=True, **extra)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    keep = Path(f"best_{a.name}.pt")
    shutil.copy(best, keep)
    print("\nBEST WEIGHTS:", best, "-> copied to", keep.resolve())
    YOLO(str(best)).val(data=str(yaml), imgsz=a.imgsz)   # mask mAP on the validation images
    coverage_report(best, out, a.imgsz)


if __name__ == "__main__":
    main()
