"""EcoVision AI waste / non-waste detector.

Run: python -m streamlit run app.py
Place the selected model checkpoint in the weights/ folder next to this file.
The existing spatial/ module is used for spatial assessment.
"""
import io
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Waste detector", layout="wide")
st.title("Waste / non-waste detector")

with st.sidebar:
    weights = st.selectbox(
        "Select model",
        [
            "weights/best_yolo26.pt",
            "weights/best_yolo26s_waste_fresh.pt",
            "weights/best_yolov8.pt",
        ],
    )
    conf = st.slider("Detection confidence", 0.05, 0.90, 0.35, 0.05)
    imgsz = st.select_slider("Inference size", [640, 800, 1024, 1280], value=1024)
    st.markdown("**Image-level verdict**")
    min_inst = st.slider("Min detected regions", 1, 10, 1)
    min_cov = st.slider("Min waste area (% of image)", 0.0, 10.0, 1.0, 0.5)


@st.cache_resource
def load_model(path):
    return YOLO(path)


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


weights_path = BASE_DIR / weights
if not weights_path.is_file():
    st.error(f"Model weights not found: {weights_path}")
    st.info("Place the selected .pt file inside the weights folder next to app.py.")
    st.stop()

# Initialize the selected model before any call to model.predict().
try:
    model = load_model(str(weights_path))
except Exception as exc:
    st.error(f"Could not load {weights_path.name}: {exc}")
    st.stop()

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
if file is None:
    st.info("Upload a photo to begin.")
    st.stop()

img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
img.thumbnail((1600, 1600))
rgb = np.array(img)
H, W = rgb.shape[:2]

with st.spinner("Segmenting..."):
    r = model.predict(img, imgsz=imgsz, conf=conf, retina_masks=True, verbose=False)[0]

union = np.zeros((H, W), bool)
n_regions = 0
if r.masks is not None:
    m = r.masks.data.cpu().numpy() > 0.5
    n_regions = len(m)
    if m.shape[1:] != (H, W):
        m = np.stack([cv2.resize(x.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                      for x in m]).astype(bool)
    union = m.any(0)

# image 1: yellow outline around every detected waste region
outline = rgb.copy()
cnts, _ = cv2.findContours(union.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(outline, cnts, -1, (255, 255, 0), 3)

# image 2: waste areas darkened, so whatever stays bright is NOT detected as waste
dark = rgb.copy()
dark[union] = (dark[union] * 0.2).astype(np.uint8)

cov = 100 * union.mean()
is_waste = n_regions >= min_inst and cov >= min_cov

k1, k2 = st.columns(2)
k1.metric("Waste coverage", f"{cov:.1f}%")
k2.metric("Detected regions", n_regions)
if is_waste:
    st.warning("Verdict: WASTE detected")
else:
    st.success("Verdict: NON-WASTE (no significant waste found)")

c1, c2, c3 = st.columns(3)
c1.image(rgb, caption="Original", use_container_width=True)
c2.image(outline, caption="Waste outlined (yellow)", use_container_width=True)
c3.image(dark, caption="Waste highlighted (dark)", use_container_width=True)

d1, d2 = st.columns(2)
d1.download_button("Download yellow-outline image", png_bytes(outline), "waste_outline.png", "image/png")
d2.download_button("Download black-highlight image", png_bytes(dark), "waste_highlight.png", "image/png")

with st.expander("Details"):
    st.write(f"Detected regions: {n_regions}")
    st.write(f"Waste area: {cov:.1f}% of the image")
    st.write(f"Confidence {conf:.2f}, inference size {imgsz}, weights {weights}")

from spatial.spatial_assessment import show_spatial_assessment

show_spatial_assessment(img, union)
