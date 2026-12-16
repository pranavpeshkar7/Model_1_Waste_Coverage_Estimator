"""Experimental EcoVision V1 geometry-to-score bridge.

Uses the existing GeometryEstimator and normalize_coverage modules.
Does not change the YOLO mask or the existing waste/non-waste verdict.
"""
import cv2
import numpy as np


def assess_spatial_geometry(image, waste_mask, geometry):
    """Return experimental measurements from aligned geometry and waste mask."""
    from spatial.coverage_normalizer import normalize_coverage

    waste = np.asarray(waste_mask, dtype=bool)
    depth = np.asarray(geometry['depth'])
    points = np.asarray(geometry['points'])
    valid_geometry = np.asarray(geometry['mask'], dtype=bool)
    rgb = np.asarray(image.convert('RGB'))
    if (waste.shape != depth.shape or valid_geometry.shape != waste.shape
            or points.shape != (*waste.shape, 3) or rgb.shape[:2] != waste.shape):
        raise ValueError('Image, waste mask and geometry must have matching dimensions.')
    if not waste.any():
        raise ValueError('No waste pixels detected by YOLO.')

    valid = waste & valid_geometry & np.isfinite(depth) & (depth > 0)
    values = depth[valid].astype(np.float64)
    if not values.size:
        raise ValueError('No usable depth values in detected waste.')
    valid_ratio = float(valid.sum() / waste.sum())
    effective_depth = float(np.sqrt(np.mean(values ** 2)))
    fx, fy = map(float, np.diag(geometry['intrinsics'])[:2])
    if not np.isfinite([fx, fy]).all() or min(fx, fy) <= 0:
        raise ValueError('Invalid estimated camera intrinsics.')
    out = dict(coverage=float(waste.mean() * 100), effective_depth=effective_depth,
               near_depth=float(np.percentile(values, 5)),
               far_depth=float(np.percentile(values, 95)),
               median_depth=float(np.median(values)), valid_ratio=valid_ratio,
               fx=fx, fy=fy, ground_angle=None, plane_support=None,
               overlay=None, normalization=None, warnings=[])
    # Provisional reliability checks, not calibrated confidence probabilities.
    out['warnings'].append('Experimental: fitted plane may include vegetation or other surfaces. Score is not a validated physical measurement.')
    if out['near_depth'] < 4 or out['far_depth'] > 30:
        out['warnings'].append('Some estimated waste depths are outside the intended 4–30 m experimental range.')
    if valid_ratio < 0.90:
        out['warnings'].append('Insufficient valid depth coverage (experimental 90% threshold). Score withheld.')

    near = cv2.dilate(waste.astype(np.uint8), np.ones((51, 51), np.uint8)).astype(bool)
    usable = valid_geometry & np.isfinite(points).all(axis=2) & (points[:, :, 2] > 0)
    candidates_mask = near & ~waste & usable
    candidates_mask[:int(waste.shape[0] * 0.35)] = False
    candidates = points[candidates_mask].astype(np.float64)
    if len(candidates) < 100:
        out['warnings'].append('Insufficient ground-plane candidates. Score withheld.')
        return out
    rng = np.random.default_rng(42)
    sample = candidates[rng.choice(len(candidates), min(5000, len(candidates)), replace=False)]
    threshold = 0.10  # metres, same as test_geometry.py
    best_count = 0
    best_inliers = None
    for _ in range(500):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-8:
            continue
        n /= length
        inliers = np.abs(sample @ n - a @ n) < threshold
        count = int(inliers.sum())
        if count > best_count:
            best_count, best_inliers = count, inliers
    if best_inliers is None or best_count < 100:
        out['warnings'].append('No suitable plane candidate. Score withheld.')
        return out
    plane_points = sample[best_inliers]
    centre = plane_points.mean(axis=0)
    _, singular, vh = np.linalg.svd(plane_points - centre, full_matrices=False)
    if singular[1] < 1e-8:
        out['warnings'].append('Degenerate plane fit. Score withheld.')
        return out
    normal = vh[-1]
    offset = -normal @ centre
    angle = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1))))
    support = float((np.abs(candidates @ normal + offset) < threshold).mean())
    out['ground_angle'] = angle
    out['plane_support'] = support
    # Green shows geometric agreement, not verified ground semantics.
    plane_mask = usable & ~waste & (np.abs(points @ normal + offset) < threshold)
    overlay = rgb.copy()
    overlay[plane_mask] = (overlay[plane_mask] * 0.4 + np.array([0, 255, 0]) * 0.6).astype(np.uint8)
    out['overlay'] = overlay
    if support < 0.35:
        out['warnings'].append('Weak plane support (experimental 35% threshold). Score withheld.')
        return out
    if valid_ratio < 0.90:
        return out
    try:
        result = normalize_coverage(out['coverage'], effective_depth, angle, fx, fy)
        if not all(np.isfinite(v) for v in result.values()):
            raise ValueError('Non-finite normalization result.')
        out['normalization'] = result
    except ValueError as exc:
        out['warnings'].append(f'Normalization unavailable: {exc}')
    return out


def show_spatial_assessment(image, waste_mask):
    """Streamlit section; call after the existing segmentation is complete."""
    import streamlit as st
    from spatial.geometry_estimator import GeometryEstimator

    st.divider()
    st.header('Spatial Normalization — Experimental V1')
    if not np.asarray(waste_mask).any():
        st.info('No waste pixels detected. Geometry normalization skipped; this does not prove the site is clean.')
        return

    @st.cache_resource(show_spinner=False)
    def load_geometry_estimator():
        return GeometryEstimator()

    try:
        with st.spinner('Estimating spatial geometry and normalizing coverage...'):
            estimator = load_geometry_estimator()
            geometry = estimator.estimate(image)
            result = assess_spatial_geometry(image, waste_mask, geometry)
    except Exception as exc:
        st.error(f'Spatial normalization failed: {exc}')
        st.caption('The original YOLO result above remains available.')
        return

    normalization = result['normalization']
    a, b, c = st.columns(3)
    a.metric('Original coverage', f"{result['coverage']:.2f}%")
    b.metric('Standardized score (V1)', f"{normalization['standardized_score']:.2f}" if normalization else 'Unavailable')
    c.metric('Effective depth', f"{result['effective_depth']:.2f} m")
    a, b, c = st.columns(3)
    a.metric('Candidate ground angle', f"{result['ground_angle']:.2f}°" if result['ground_angle'] is not None else 'Unavailable')
    b.metric('Plane support', f"{100 * result['plane_support']:.2f}%" if result['plane_support'] is not None else 'Unavailable')
    c.metric('Valid waste depth', f"{100 * result['valid_ratio']:.2f}%")
    st.caption('Score is uncapped and reference-based, not a literal ground coverage percentage. Plane support is not ground-detection accuracy.')
    for warning in result['warnings']:
        st.warning(warning)
    with st.expander('Geometry and correction factors', expanded=True):
        st.write(f"Near / median / far depth (P5 / P50 / P95): {result['near_depth']:.2f} / {result['median_depth']:.2f} / {result['far_depth']:.2f} m")
        st.write(f"Normalized fx: {result['fx']:.4f} · fy: {result['fy']:.4f}")
        if normalization:
            st.table([{'Factor': name, 'Value': f"{normalization[key]:.4f}"}
                      for name, key in [('Distance', 'distance_factor'), ('Angle', 'angle_factor'),
                                        ('Camera', 'camera_factor'), ('Combined', 'correction_factor')]])
        if result['overlay'] is not None:
            st.image(result['overlay'], caption='Green: points near the fitted plane (not semantically verified ground).', use_container_width=True)
