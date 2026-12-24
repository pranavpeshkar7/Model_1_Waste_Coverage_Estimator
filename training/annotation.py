"""EcoVision AI: direct SAM3 annotation in resumable 100-image batches.

The generated masks are review candidates, never automatically approved labels.
Uses an already authorized SAM3 model in the Colab environment.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

MODEL = "facebook/sam3"
VERSION = "sam3-direct-batch-1"
PROMPTS = [
    "garbage pile", "litter", "waste material", "discarded rubbish",
    "discarded packaging", "discarded plastic bags", "discarded plastic bottle",
    "discarded clothes", "dumped organic waste",
    "discarded construction debris", "burnt garbage",
]
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def natural_key(value):
    return [(0, int(x)) if x.isdigit() else (1, x.casefold())
            for x in re.split(r"(\d+)", value)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows, fields):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def save_image(path, image, **kwargs):
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    image.save(tmp, **kwargs)
    tmp.replace(path)


def save_npz(path, **arrays):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def collect(source, output, batch_size):
    if not source.is_dir():
        raise FileNotFoundError(f"Image folder not found: {source}")
    if output.resolve() == source.resolve() or source.resolve() in output.resolve().parents:
        raise ValueError("Output must be outside the original image folder.")
    paths = sorted(
        [p.relative_to(source).as_posix() for p in source.rglob("*")
         if p.is_file() and p.suffix.lower() in EXTS
         and not any(part.startswith(".") or part == "__MACOSX"
                     for part in p.relative_to(source).parts)],
        key=lambda s: (natural_key(s), s),
    )
    if not paths:
        raise ValueError("No images found.")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "dataset_manifest.json"
    cfg = {"version": VERSION, "source": str(source.resolve()),
           "batch_size": batch_size, "images": paths}
    if manifest.exists():
        old = read_json(manifest)
        if old != cfg:
            raise RuntimeError(
                "Dataset membership or batch size changed. Use a NEW output folder "
                "to avoid accidentally shifting already annotated batches."
            )
    else:
        write_json(manifest, cfg)
    return paths


def prepare(path, max_side):
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    native_wh = list(im.size)
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im, native_wh


def overlay(image, mask):
    v = np.asarray(image).astype(np.float32)
    v[mask] = .57 * v[mask] + .43 * np.array([238, 36, 55])
    # A thin yellow boundary makes the exact mask perimeter easy to inspect.
    padded = np.pad(mask, 1, constant_values=False)
    interior = (padded[1:-1, :-2] & padded[1:-1, 2:] &
                padded[:-2, 1:-1] & padded[2:, 1:-1])
    v[mask & ~interior] = [255, 226, 30]
    return Image.fromarray(v.clip(0, 255).astype(np.uint8))


def preview(image, mask, image_id, coverage):
    w, h = image.size
    # Pad narrow portrait inputs so filenames and panel headings remain legible.
    panel_w = max(w, 460)
    header = 52
    view = Image.new("RGB", (panel_w * 2 + 8, h + header), "white")
    d = ImageDraw.Draw(view)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    d.text((8, 5), image_id, font=font, fill="black")
    d.text((8, 28), "Original", font=font, fill="black")
    d.text((panel_w + 16, 28), f"SAM3 candidate | {coverage:.2f}% area",
           font=font, fill="black")
    view.paste(image, ((panel_w-w)//2, header))
    view.paste(overlay(image, mask), (panel_w+8+(panel_w-w)//2, header))
    return view


def output_paths(folder, image_id):
    return {name: folder / name / f"{image_id}{ext}" for name, ext in
            [("images", ".jpg"), ("masks", ".png"), ("previews", ".jpg"),
             ("prompt_masks", ".npz"), ("records", ".json")]}


def completed(folder, image_id):
    return all(p.is_file() for p in output_paths(folder, image_id).values())


def export(folder, jobs):
    rows = [read_json(output_paths(folder, j["id"])["records"])
            for j in jobs if completed(folder, j["id"])]
    fields = ["image_id", "source", "original_width", "original_height",
              "working_width", "working_height", "coverage_pct", "candidate_count",
              "seconds", "source_sha256"]
    write_csv(folder / "results.csv",
              [{k: row[k] for k in fields} for row in rows], fields)
    review = folder / "review.csv"
    if not review.exists():
        review_fields = ["image_id", "source", "decision", "missed_waste",
                         "false_positive", "boundary_quality", "notes"]
        write_csv(review, [{"image_id": j["id"], "source": j["source"],
                            "decision": "UNREVIEWED"} for j in jobs], review_fields)
    readme = folder / "README.txt"
    readme.write_text(
        "Direct SAM3. All masks are preliminary, not ground truth.\n"
        "Red/yellow overlay = predicted waste. Black binary-mask pixels are "
        "unselected, NOT verified non-waste.\n"
        "Each mask aligns with the image in images/; the original source remains "
        "unchanged in Drive. Working images are EXIF-corrected and resized.\n"
        "prompt_masks/*.npz: packed per-prompt unions, shape [height,width], "
        "prompts in order; unpackbits(packed, axis=1)[:, :height*width]."
        "reshape(-1,height,width).\n"
        "Prompt scores/counts are recorded in records/; coverage and confidence "
        "are not accuracy.\n"
        "review.csv decision: ACCEPT, REANNOTATE, REJECT, or UNREVIEWED. "
        "Accept only complete, correct garbage masks. Do not infer a negative "
        "label from an empty prediction.\n", encoding="utf-8")
    archive = folder.parent / (folder.name + "_Review.zip")
    tmp = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=3) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and ".tmp" not in p.name:
                z.write(p, p.relative_to(folder).as_posix())
    tmp.replace(archive)
    print(f"Completed {len(rows)}/{len(jobs)} images. Review ZIP: {archive}",
          flush=True)
    return len(rows)


def run(args):
    source, output = args.source, args.output
    paths = collect(source, output, args.batch_size)
    n_batches = math.ceil(len(paths) / args.batch_size)
    print(f"Dataset: {len(paths)} images | {n_batches} batches | batch size "
          f"{args.batch_size}", flush=True)
    if not 1 <= args.batch <= n_batches:
        raise ValueError(f"--batch must be between 1 and {n_batches}")
    offset = (args.batch - 1) * args.batch_size
    selected = paths[offset:offset + args.batch_size]
    jobs = [{"id": f"img_{offset+i+1:05d}", "source": rel,
             "sha256": sha256(source/rel)} for i, rel in enumerate(selected)]
    folder = output / f"Batch_{args.batch:02d}"
    folder.mkdir(exist_ok=True)
    cfg = {"version": VERSION, "model": MODEL, "prompts": PROMPTS,
           "threshold": args.threshold, "mask_threshold": .50,
           "max_side": args.max_side, "batch": args.batch, "jobs": jobs}
    config_path = folder / "configuration.json"
    if config_path.exists() and read_json(config_path) != cfg:
        raise RuntimeError("Batch source or settings changed; choose a new output folder.")
    write_json(config_path, cfg)
    for name in ("images", "masks", "previews", "prompt_masks", "records"):
        (folder / name).mkdir(exist_ok=True)
    pending = [j for j in jobs if not completed(folder, j["id"])]
    if args.export_only:
        export(folder, jobs)
        return
    if not pending:
        export(folder, jobs)
        return

    import torch
    import transformers
    from transformers import Sam3Model, Sam3Processor
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU runtime in Colab before running.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | Transformers "
          f"{transformers.__version__}", flush=True)
    # Reuse the official SAM3 checkpoint and existing authenticated session.
    # In Colab, the user's authorized credential is stored as DemoToken.
    proc = Sam3Processor.from_pretrained(MODEL, token=True)
    model = Sam3Model.from_pretrained(MODEL, token=True,
                                      dtype=torch.float16).to("cuda").eval()
    runtime = {
        "transformers": transformers.__version__, "torch": str(torch.__version__),
        "model_commit": getattr(model.config, "_commit_hash", None),
        "dtype": "float16",
    }
    runtime_path = folder / "runtime.json"
    if runtime_path.exists() and runtime != read_json(runtime_path):
        raise RuntimeError("Runtime/model revision differs; use the original environment "
                           "or a fresh output folder.")
    write_json(runtime_path, runtime)
    prompt_inputs = {q: proc(text=q, return_tensors="pt").to(model.device)
                     for q in PROMPTS}
    for index, job in enumerate(pending, 1):
        start = time.monotonic()
        path = source / job["source"]
        image, (ow, oh) = prepare(path, args.max_side)
        shape = (image.height, image.width)
        union = np.zeros(shape, bool)
        prompt_unions = []
        details = []
        with torch.inference_mode():
            inputs = proc(images=image, return_tensors="pt").to(
                model.device, dtype=model.dtype)
            features = model.get_vision_features(pixel_values=inputs.pixel_values)
            for q in PROMPTS:
                out = model(vision_embeds=features, **prompt_inputs[q])
                result = proc.post_process_instance_segmentation(
                    out, threshold=args.threshold, mask_threshold=.50,
                    target_sizes=[shape])[0]
                masks = result["masks"]
                scores = result["scores"].detach().float().cpu().tolist()
                group = np.zeros(shape, bool)
                if len(masks):
                    if tuple(masks.shape[-2:]) != shape:
                        raise RuntimeError(f"Unexpected SAM3 mask shape {masks.shape}")
                    group = masks.reshape(-1, *shape).bool().any(0).cpu().numpy()
                union |= group
                prompt_unions.append(np.packbits(group.reshape(-1)))
                details.append({"prompt": q, "count": len(scores),
                                "scores": scores,
                                "coverage_pct": round(100*float(group.mean()), 4)})
                del out, result, masks, group
            del inputs, features
        torch.cuda.synchronize()
        seconds = round(time.monotonic() - start, 3)
        coverage = round(100 * float(union.mean()), 4)
        files = output_paths(folder, job["id"])
        save_image(files["images"], image, quality=94)
        save_image(files["masks"], Image.fromarray(union.astype(np.uint8)*255))
        save_image(files["previews"], preview(image, union, job["id"], coverage),
                   quality=90)
        save_npz(files["prompt_masks"], packed=np.stack(prompt_unions),
                 shape=np.array(shape), prompts=np.array(PROMPTS))
        # Record is the last checkpoint, so an interrupted image is recomputed.
        write_json(files["records"], {
            "image_id": job["id"], "source": job["source"],
            "source_sha256": job["sha256"], "original_width": ow,
            "original_height": oh, "working_width": image.width,
            "working_height": image.height, "coverage_pct": coverage,
            "candidate_count": sum(d["count"] for d in details),
            "seconds": seconds, "prompt_results": details,
        })
        done = len(jobs)-len(pending)+index
        print(f"Batch {args.batch:02d} | {done}/{len(jobs)} | {job['source']} | "
              f"{coverage:.2f}% coverage | {seconds:.1f}s", flush=True)
    export(folder, jobs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("/content/drive/MyDrive/Dataset"))
    p.add_argument("--output", type=Path, default=Path("/content/drive/MyDrive/EcoVision_SAM3_Direct"))
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--threshold", type=float, default=.50)
    p.add_argument("--max-side", type=int, default=1008)
    p.add_argument("--export-only", action="store_true",
                   help="Export completed results without loading SAM3.")
    a = p.parse_args()
    if a.batch_size < 1 or a.max_side < 1 or not 0 < a.threshold < 1:
        p.error("Invalid batch size, threshold or maximum image side")
    run(a)
