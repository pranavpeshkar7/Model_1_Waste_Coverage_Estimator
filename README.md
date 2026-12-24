# EcoVision AI — Model 1: Waste Coverage Estimator

Model 1 is a single-class **YOLO26s-Seg** model for identifying visible garbage in
urban photographs and estimating the percentage of the image occupied by waste.
The latest model was trained using annotations generated directly by
**Segment Anything Model 3 (SAM3)**, replacing the earlier Grounding DINO + SAM
annotation pipeline.

The model is intended for roadside waste, open areas, residential surroundings
and other urban waste hotspots, with particular emphasis on Indian urban scenes.

## What it does

Upload an image to the Streamlit application to view:

1. The original image.
2. Detected waste regions outlined in yellow.
3. The image with detected waste areas darkened.
4. Waste coverage percentage and the number of detected regions.
5. A WASTE / NON-WASTE verdict based on configurable thresholds.

The application also supports downloading annotated images and switching between
available model checkpoints for comparison.

## Current technology stack

| Component | Technology |
|---|---|
| Automatic annotation | Meta SAM3 (`facebook/sam3`) |
| Waste segmentation | Ultralytics YOLO26s-Seg |
| Training framework | PyTorch / Ultralytics |
| Image processing | OpenCV, NumPy, Pillow |
| Spatial assessment (experimental) | MoGe-2 |
| User interface | Streamlit |
| Training environment | Google Colab — NVIDIA Tesla T4 |

SAM3 is used offline to generate training annotations. It is not required to run
the trained YOLO26s-Seg detector.

## Annotation and training pipeline

| Step | Process | Description |
|---|---|---|
| 1 | Image collection | Collect representative urban waste images and hard negatives. |
| 2 | Image preprocessing | Correct EXIF orientation and resize images while preserving aspect ratio. |
| 3 | Direct SAM3 annotation | Use waste-related text prompts to generate candidate masks and combine them into a single binary waste mask per image. |
| 4 | Annotation review | Inspect visual overlays and identify missed waste or incorrectly segmented regions. |
| 5 | Dataset preparation | Convert binary masks into normalized YOLO segmentation polygons. Assign empty label files to hard-negative images. |
| 6 | Dataset splitting | Create grouped training, validation and test sets to reduce leakage between related images. |
| 7 | Model training | Fine-tune pretrained YOLO26s-Seg weights on the new dataset. |
| 8 | Inference | Load the trained checkpoint in `app.py`, predict waste masks and calculate coverage. |

The annotation utility used in Colab is
`EcoVision_SAM3_Batch_Annotation.py`. The dataset preparation utility is
`EcoVision_Prepare_YOLO26.py`. Training was performed in Colab using Ultralytics.
These utilities and the training notebook may be maintained separately from
the local inference application.

The final annotation approach uses SAM3 directly, without Grounding DINO,
Qwen or the SAM3 Agent in the production annotation pipeline.

## Dataset

The current training dataset contains **1,314 images**.

| Dataset split | SAM3-annotated waste | Hard negatives | Total |
|---|---:|---:|---:|
| Training | 950 | 103 | 1,053 |
| Validation | 135 | 13 | 148 |
| Test | 100 | 13 | 113 |
| **Total** | **1,185** | **129** | **1,314** |

Hard negatives include urban roads, pedestrians, vehicles, shops and other
scenes that may resemble waste but should not be classified as garbage.
Additional hard-negative images are being collected for future retraining.

All 1,185 waste images had usable segmentation polygons. The mean IoU between
the source binary masks and their converted polygon masks was 0.9812.
Eight conversions were flagged for potential discrepancies and retained in
the current training dataset. This IoU measures **annotation format fidelity**,
not model accuracy.

The full dataset is maintained separately and is not included in this README's
distribution. The grouped split is provisional; complete independence between
photographs of the same physical waste hotspot has not been established.

## Model training configuration

| Parameter | Value |
|---|---|
| Architecture | YOLO26s-Seg |
| Pretrained weights | `yolo26s-seg.pt` |
| Classes | 1 — waste |
| Epochs completed | 50 |
| Input image size | 1024 |
| Batch size | 4 |
| Random seed | 42 |
| Early stopping patience | 15 |
| Best checkpoint epoch | 40 |
| Ultralytics training version | 8.4.254 |
| Current checkpoint | `weights/best.pt` |

The latest model uses the SAM3-annotated dataset rather than the earlier
Grounding DINO + SAM labels.

## Run the demo

From the Model 1 project directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Ensure the trained model is located at:

```text
Model1/
├── app.py
├── requirements.txt
├── spatial/
└── weights/
    ├── best.pt
    ├── best_yolo26s_waste_fresh.pt  (optional)
    └── best_stage4.pt               (optional)
```

Then start the application:

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` and select the current model,
`weights/best.pt`, from the sidebar. Upload a JPG, JPEG, PNG or WebP image.

If the checkpoints are not included in the repository, place your local copies
inside the `weights/` directory. Use an Ultralytics installation compatible
with YOLO26. The current application also imports the existing
`spatial/spatial_assessment.py` module, so its dependencies must be available
when running the full demo.

A SAM3 access token is needed only for authorized access during annotation,
not for local inference using `best.pt`. Never commit access tokens to Git.

### Inference defaults

| Setting | Default |
|---|---:|
| Detection confidence | 0.35 |
| Inference image size | 1024 |
| Maximum uploaded image side after resizing | 1600 px |
| Minimum detected regions for WASTE verdict | 1 |
| Minimum waste coverage for WASTE verdict | 1.0% |

All detection and verdict thresholds are adjustable in the sidebar.

### Available checkpoints

| Checkpoint | Purpose |
|---|---|
| `best.pt` | Current YOLO26s-Seg model trained with direct SAM3 annotations |
| `best_yolo26s_waste_fresh.pt` | Earlier YOLO26s-Seg model, for comparison |
| `best_stage4.pt` | Legacy YOLOv8-Seg model, for comparison |

## Waste coverage calculation

All predicted waste masks are merged using a binary union so that overlapping
regions are not counted twice.

```text
Waste coverage (%) = (Pixels in union of waste masks / Total image pixels) × 100
```

The reported value measures the fraction of the **image** occupied by detected
waste. It does not directly represent waste mass, volume, physical ground area
or environmental severity.

## Results and observations

The direct SAM3 annotation pipeline produced noticeably better waste masks
than the previous Grounding DINO + SAM approach in visual review. In the first
100-image batch, six annotations were flagged by the project reviewer, including
two with minor missing waste regions. The team elected to train on the complete
dataset rather than impose an excessively restrictive acceptance rule.

Initial application testing of the newly trained YOLO26s-Seg model showed a
substantial qualitative improvement according to the project reviewer.

Recorded instance-segmentation validation metrics from the latest checkpoint:

| Mask metric | Value |
|---|---:|
| Precision | 30.22% |
| Recall | 7.49% |
| mAP@0.50 | 6.75% |
| mAP@0.50:0.95 | 4.68% |

These metrics measure instance-level agreement with the SAM3-derived labels,
which are not independent manual ground truth. They remain low and should
not be interpreted as evidence of reliable real-world performance, nor should
qualitative improvement be mistaken for a measured improvement in mAP.
Independent waste-union IoU, Dice score, coverage error and hard-negative
false-positive rates are still to be evaluated.

## Geometry and spatial standardization

The next development priority is to reduce the influence of camera distance,
viewing angle and perspective on waste coverage estimates. The existing MoGe-2
spatial assessment is experimental and will be evaluated and standardized
separately.

Waste coverage is one factor in future severity assessment. Environmental
context, such as road obstruction, blocked drainage and public exposure,
will also need to be considered. No physically calibrated area or standardized
severity score is claimed at this stage.

## Known limitations

- SAM3-generated labels may contain missed waste, false positives or imprecise
  boundaries.
- Ambiguous organic waste, construction debris and objects with a similar
  visual appearance to garbage remain challenging.
- Hard-negative coverage is limited; additional representative images are
  being collected.
- Apparent waste coverage varies with camera framing, distance and angle.
- Very small, occluded or distant pieces of garbage may be missed.
- The WASTE / NON-WASTE verdict depends on configured thresholds and does
  not certify that an image contains absolutely no waste.

## Requirements

The local inference application uses Python, Ultralytics, PyTorch, Streamlit,
NumPy, OpenCV and Pillow. Install the project's dependencies from
`requirements.txt` and ensure the optional spatial model dependencies are
available for the full app.

SAM3 annotation and model training are separate GPU-based workflows. They are
not executed when using the trained waste detector in the Streamlit demo.
