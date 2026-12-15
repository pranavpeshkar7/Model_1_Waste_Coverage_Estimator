
import numpy as np

# Experimental reference conditions
REFERENCE_DISTANCE = 5.0
REFERENCE_FX = 0.6
REFERENCE_FY = 0.8


def normalize_coverage(
    coverage, depth, angle, fx, fy
):
    if depth <= 0 or fx <= 0 or fy <= 0:
        raise ValueError("Invalid camera geometry.")

    cosine = np.cos(np.radians(angle))

    if cosine < 0.25:
        raise ValueError("Unreliable viewing angle.")

    # Distance correction
    kd = (depth / REFERENCE_DISTANCE) ** 2

    # Angle correction
    ka = 1 / cosine

    # Camera and zoom correction
    kf = (REFERENCE_FX * REFERENCE_FY) / (fx * fy)

    # Combined correction
    k = kd * ka * kf

    standardized = coverage * k

    return {
        "original_coverage": coverage,
        "distance_factor": kd,
        "angle_factor": ka,
        "camera_factor": kf,
        "correction_factor": k,
        "standardized_score": standardized
    }