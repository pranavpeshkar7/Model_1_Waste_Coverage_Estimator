# Waste Coverage Estimator

A YOLOv8-seg model that outlines garbage in a photo and reports **waste coverage %**
(garbage area / image area). Training labels were generated automatically with
Grounding DINO + SAM, and a Streamlit app lets you try the model on your own photos.

## What it does

Upload a photo and the app shows:

1. the original image,
2. the same image with every detected waste region outlined in yellow,
3. the image with waste areas darkened (whatever stays bright is not waste),
4. the waste coverage %, the number of detected regions and a WASTE / NON-WASTE verdict.

## Pipeline

| Step | Script | Where it runs | What it does |
|---|---|---|---|
| 1 | `resize_images.py` | local | Shrinks photos to 1600 px and fixes phone rotation |
| 2 | `split_zip.py` | local | Splits the resized images into zips for upload |
| 3 | `autolabel.py` | Colab GPU | Grounding DINO finds waste boxes, SAM turns them into masks, saved as YOLO-seg labels. Clean images (`--neg`) get empty labels |
| 4 | `train.py` | Colab GPU | Staged YOLOv8-seg fine-tuning (each stage starts from the previous weights), fixed validation split, reports mask mAP and coverage % error |
| 5 | `app.py` | local | Streamlit demo |

## Run the demo

```
pip install -r requirements.txt
streamlit run app.py
```

`best_stage4.pt` (the final model) is included in this repo. Defaults: confidence 0.35,
inference size 1024.

## Results

On held-out validation images, predicted coverage differs from the label coverage by
about 8 percentage points on average. Note that the labels themselves were produced by
the auto-labeler, not drawn by hand, so this measures agreement with the teacher.

## Known limitations

- Trained on a narrow set of scenes (dump sites, bushes, bare ground). Unfamiliar scenes,
  for example a colorful flower field, can be wrongly outlined as waste.
- Organic waste (leaves, branches) is labelled inconsistently in the training data.
- Some masks have straight, box-like edges, probably inherited from tile boundaries in
  the auto-labeling step.
- The dataset is not included in this repo.

## Requirements

`requirements.txt` covers the demo app. `autolabel.py` and `train.py` are meant for a
Colab GPU runtime (they need `torch`, `transformers` and `ultralytics`).
