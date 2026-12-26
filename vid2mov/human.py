"""Fit a reusable metric skeleton under a fixed, weak-perspective camera."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .pose import EDGES, NAMES

# Approximate segment lengths as proportions of standing height, in EDGES order.
RATIOS = np.array([0.23, 0.30, 0.30, 0.16, 0.18, 0.156, 0.18, 0.156, 0.245, 0.25, 0.245, 0.25])


def resample(t, keypoints, fps=30):
    if (
        t.ndim != 1
        or len(t) < 3
        or keypoints.shape != (len(t), len(NAMES), 3)
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or t[-1] - t[0] < 0.1
    ):
        raise ValueError("Expected >=0.1 seconds of strictly timed (frames,12,3) keypoints")
    t = t - t[0]
    time = np.arange(int(np.floor(t[-1] * fps + 1e-6)) + 1) / fps
    out = np.empty((len(time), len(NAMES), 3))
    for j, name in enumerate(NAMES):
        p = keypoints[:, j]
        ok = np.isfinite(p).all(axis=1) & (p[:, 2] > 0.35)
        if ok.sum() < 2 or np.diff(np.r_[0, t[ok], t[-1]]).max() > 0.45:
            raise ValueError(f"{name} missing for too long. Use a full-body, unobstructed clip.")
        for k in range(2):
            out[:, j, k] = np.interp(time, t[ok], p[ok, k])
        out[:, j, 2] = np.interp(time, t, np.where(ok, p[:, 2], 0)).clip(0, 1)
    out[:, :, :2] = gaussian_filter1d(out[:, :, :2], fps * 0.035, axis=0, mode="nearest")
    return time, out


def lift(time, points, height=1.75, view="front", pixels_per_metre=None):
    """Alternate segment-length projections with confidence-weighted image constraints.

    The initial depth selects one branch of the ambiguous monocular solution.
    Absolute displacement along the optical axis is unobservable and held near zero.
    """
    if view not in ("front", "right", "left") or not 0.5 < height < 2.6:
        raise ValueError("Expected front/right/left facing and height in metres")
    uv = points[:, :, :2]
    bones = RATIOS * height
    spans = np.stack([np.linalg.norm(uv[:, a] - uv[:, b], axis=-1) for a, b in EDGES], axis=1)
    # Long segments near parallel to the image plane constrain the scale best.
    scale = (
        pixels_per_metre
        if pixels_per_metre is not None
        else np.median(
            np.percentile(spans[:, [1, 2, 8, 9, 10, 11]] / bones[[1, 2, 8, 9, 10, 11]], 90, axis=0)
        )
    )
    if not np.isfinite(scale) or scale < 5:
        raise ValueError("Invalid camera scale or degenerate skeleton")
    horizontal = (uv[:, :, 0] - uv[0, 6:8, 0].mean()) / scale
    z = (np.percentile(uv[:, 10:, 1], 95) - uv[:, :, 1]) / scale + 0.045 * height
    seed = np.zeros((*z.shape, 3))
    h = 1 if view == "front" else 0
    depth = 1 - h
    sign = -1 if view == "left" else 1
    seed[:, :, h] = sign * horizontal
    seed[:, :, 2] = z
    if h == 1:
        seed[:, :, 0] = height * np.array([0, 0, 0.012, 0.012, 0.05, 0.05, 0, 0, 0.04, 0.04, 0, 0])
    else:
        seed[:, :, 1] = (
            height * np.repeat([0.115, 0.136, 0.15, 0.08, 0.08, 0.08], 2) * np.tile([1, -1], 6)
        )
    xyz = seed.copy()
    weights = 0.06 + 0.45 * points[:, :, 2, None]
    for _ in range(45):
        for (a, b), length in zip(EDGES, bones):
            v = xyz[:, a] - xyz[:, b]
            delta = (
                0.45 * v * (1 - length / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6))
            )
            xyz[:, a] -= delta
            xyz[:, b] += delta
        xyz[:, :, [h, 2]] += weights * (seed[:, :, [h, 2]] - xyz[:, :, [h, 2]])
        xyz[:, :, depth] += 0.035 * (seed[:, :, depth] - xyz[:, :, depth])
        xyz = gaussian_filter1d(xyz, 0.45, axis=0, mode="nearest")
    ankle = xyz[:, 10:]
    # A small vertical offset between the shoes is common with camera tilt.
    # Only correct a foot that comes close to ground sometime in the clip.
    baseline = np.percentile(ankle[:, :, 2], 5, axis=0)
    ankle[:, :, 2] -= np.where(baseline < 0.10 * height, baseline - 0.045 * height, 0)
    speed = np.linalg.norm(np.gradient(ankle, time, axis=0), axis=2)
    planted = median_filter(
        ((ankle[:, :, 2] < 0.082 * height) & (speed < 0.25)).astype(int),
        size=(5, 1),
        mode="nearest",
    ).astype(bool)
    return xyz, planted, float(scale)
