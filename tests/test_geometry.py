
import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO
from spatial.geometry_estimator import GeometryEstimator

# Load image
image = ImageOps.exif_transpose(
    Image.open("test_image.jpg")
).convert("RGB")

# Reduce memory consumption
image.thumbnail((1600, 1600))

# Load existing YOLOv8 model
yolo = YOLO("best_stage4.pt")

result = yolo.predict(
    image,
    conf=0.35,
    imgsz=1024,
    retina_masks=True,
    device=0,
    verbose=False
)[0]

if result.masks is None:
    print("No garbage detected.")
    exit()

# Combine all garbage masks
waste_mask = (
    result.masks.data > 0.5
).any(dim=0).cpu().numpy()

coverage = waste_mask.mean() * 100

# Estimate geometry
estimator = GeometryEstimator()
geometry = estimator.estimate(image)

depth = geometry["depth"]

assert waste_mask.shape == depth.shape

# Extract valid garbage depths
valid_mask = (
    waste_mask
    & geometry["mask"].astype(bool)
    & np.isfinite(depth)
    & (depth > 0)
)

waste_depth = depth[valid_mask]

if waste_depth.size == 0:
    print("No valid garbage depth available.")
    exit()

# Calculate statistics
print("\n--- EcoVision Geometry Analysis ---")
print(f"Original coverage: {coverage:.2f}%")
print(f"Near depth (P5): {np.percentile(waste_depth, 5):.2f} m")
print(f"Far depth (P95): {np.percentile(waste_depth, 95):.2f} m")
print(f"Mean depth: {np.mean(waste_depth):.2f} m")
print(f"Median depth: {np.median(waste_depth):.2f} m")

valid_ratio = valid_mask.sum() / waste_mask.sum()
print(f"Valid depth pixels: {valid_ratio * 100:.2f}%")


# Camera geometry
intrinsics = geometry["intrinsics"]

fx = float(intrinsics[0, 0])
fy = float(intrinsics[1, 1])

fov_x = np.degrees(2 * np.arctan(1 / (2 * fx)))
fov_y = np.degrees(2 * np.arctan(1 / (2 * fy)))

# Effective depth for squared-distance correction
effective_depth = np.sqrt(np.mean(waste_depth ** 2))

# Local waste surface angles
normals = geometry["normal"][valid_mask]
lengths = np.linalg.norm(normals, axis=1)

usable = np.isfinite(normals).all(axis=1) & (lengths > 0)
normals = normals[usable] / lengths[usable, None]

cos_theta = np.clip(np.abs(normals[:, 2]), 0, 1)
angles = np.degrees(np.arccos(cos_theta))

print("\n--- Camera and Angle Analysis ---")
print(f"Normalized focal length X: {fx:.4f}")
print(f"Normalized focal length Y: {fy:.4f}")
print(f"Horizontal FOV: {fov_x:.2f} degrees")
print(f"Vertical FOV: {fov_y:.2f} degrees")
print(f"Effective depth: {effective_depth:.2f} m")

if angles.size:
    print(f"Median waste surface angle: {np.median(angles):.2f} degrees")


import cv2

# Select potential ground points near garbage
points = geometry["points"]

near_waste = cv2.dilate(
    waste_mask.astype(np.uint8),
    np.ones((51, 51), dtype=np.uint8)
).astype(bool)

candidate_mask = (
    near_waste
    & ~waste_mask
    & geometry["mask"].astype(bool)
    & np.isfinite(points).all(axis=2)
    & (points[:, :, 2] > 0)
)

# Focus on the lower part of the image
candidate_mask[:int(depth.shape[0] * 0.35)] = False

candidates = points[candidate_mask].astype(np.float64)

if len(candidates) < 100:
    raise SystemExit("Insufficient potential ground points.")

rng = np.random.default_rng(42)

sample = candidates[
    rng.choice(
        len(candidates),
        min(5000, len(candidates)),
        replace=False
    )
]

# RANSAC plane fitting
best_inliers = None
best_count = 0
threshold = 0.10  # Experimental tolerance in metres

for _ in range(500):

    a, b, c = sample[
        rng.choice(len(sample), 3, replace=False)
    ]

    normal = np.cross(b - a, c - a)
    norm = np.linalg.norm(normal)

    if norm < 1e-8:
        continue

    normal /= norm
    offset = -np.dot(normal, a)

    distances = np.abs(sample @ normal + offset)
    inliers = distances < threshold

    if inliers.sum() > best_count:
        best_count = inliers.sum()
        best_inliers = inliers

if best_inliers is None or best_count < 100:
    raise SystemExit("No reliable plane candidate found.")

# Refine the plane using SVD
plane_points = sample[best_inliers]
centre = plane_points.mean(axis=0)

_, _, vh = np.linalg.svd(
    plane_points - centre,
    full_matrices=False
)

ground_normal = vh[-1]
ground_offset = -np.dot(ground_normal, centre)

ground_angle = np.degrees(
    np.arccos(np.clip(abs(ground_normal[2]), 0, 1))
)

# Validate support across all candidate points
plane_support = (
    np.abs(candidates @ ground_normal + ground_offset)
    < threshold
)

support_ratio = plane_support.mean()

print("\n--- Ground Plane Analysis ---")
print("Ground normal:", ground_normal)
print(f"Candidate ground angle: {ground_angle:.2f} degrees")
print(f"Plane support: {support_ratio * 100:.2f}%")

# Visualize fitted plane pixels in green
plane_mask = np.zeros_like(waste_mask)
plane_mask[candidate_mask] = plane_support

overlay = np.array(image).copy()
overlay[plane_mask] = (
    overlay[plane_mask] * 0.4
    + np.array([0, 255, 0]) * 0.6
).astype(np.uint8)

Image.fromarray(overlay).save("ground_plane_test.jpg")

if support_ratio < 0.35:
    print("Warning: Weak plane support.")

print("Inspect ground_plane_test.jpg before using the angle.")

# Visualize the entire estimated plane
plane_distance = np.abs(
    points @ ground_normal + ground_offset
)

full_plane_mask = (
    geometry["mask"].astype(bool)
    & np.isfinite(points).all(axis=2)
    & ~waste_mask
    & (plane_distance < threshold)
)

overlay = np.array(image).copy()

overlay[full_plane_mask] = (
    overlay[full_plane_mask] * 0.4
    + np.array([0, 255, 0]) * 0.6
).astype(np.uint8)

Image.fromarray(overlay).save("full_ground_plane.jpg")


from spatial.coverage_normalizer import normalize_coverage

normalization = normalize_coverage(
    coverage=coverage,
    depth=effective_depth,
    angle=ground_angle,
    fx=fx,
    fy=fy
)

print("\n--- Experimental Coverage Normalization ---")

for key, value in normalization.items():
    print(f"{key}: {value:.4f}")

print("Warning: Ground plane is not yet verified.")
