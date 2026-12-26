"""Single-person 2D observations. No inferred z or world coordinates enter the pipeline."""

from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets"
NAMES = tuple(
    f"{side}_{part}"
    for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
    for side in ("left", "right")
)
INDEX = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
EDGES = [
    (0, 1),
    (0, 6),
    (1, 7),
    (6, 7),
    (0, 2),
    (2, 4),
    (1, 3),
    (3, 5),
    (6, 8),
    (8, 10),
    (7, 9),
    (9, 11),
]


def decode(path):
    import cv2

    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError(f"Cannot open video {path}")
    fps = video.get(cv2.CAP_PROP_FPS)
    i = 0
    try:
        while True:
            ok, bgr = video.read()
            if not ok:
                break
            t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if i == 0:
                start = t
            if i and t <= start:
                if not fps > 0:
                    raise ValueError("No usable frame timestamps")
                t = start + i / fps
            yield t - start, bgr
            i += 1
    finally:
        video.release()


def all_landmarks(path, weights=ASSETS / "pose_landmarker_full.task", crop=None):
    """Run only the BlazePose landmark network on a user-framed square ROI."""
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile

    import cv2
    from scipy.special import expit

    if not Path(weights).is_file():
        raise ValueError("Missing pose detector. See the model download in README.md.")
    with ZipFile(weights) as task, TemporaryDirectory() as directory:
        model = cv2.dnn.readNetFromTFLite(task.extract("pose_landmarks_detector.tflite", directory))
    times, poses = [], []
    for t, frame in decode(path):
        h, w = frame.shape[:2]
        cx, cy, size = crop or (w / 2, h / 2, h * 1.15)
        if size <= 0 or not np.isfinite([cx, cy, size]).all():
            raise ValueError("Crop requires a centre and positive side length in pixels")
        scale = 256 / size
        warp = np.array([[scale, 0, 128 - cx * scale], [0, scale, 128 - cy * scale]])
        square = cv2.warpAffine(frame, warp, (256, 256))
        model.setInput(cv2.dnn.blobFromImage(square, 1 / 255, swapRB=True))
        landmarks, score = model.forward(["Identity", "Identity_1"])
        raw = landmarks.reshape(-1, 5)[:33]
        points = np.zeros((33, 3))
        points[:, :2] = (raw[:, :2] - 128) / scale + [cx, cy]
        points[:, 2] = expit(raw[:, 3:5]).min(axis=1) * score.item()
        times.append(t)
        poses.append(points)
    return np.asarray(times), np.asarray(poses)


def detect(path, weights=ASSETS / "pose_landmarker_full.task", crop=None):
    t, all_points = all_landmarks(path, weights, crop)
    return t, all_points[:, INDEX] if len(t) else np.empty((0, len(INDEX), 3))


def head_roll(t, all_points, time):
    """Image-plane roll in degrees clockwise from horizontal. No depth inferred."""
    from scipy.ndimage import median_filter

    eyes = all_points[:, [2, 5]]
    dx, dy = (eyes[:, 0, :2] - eyes[:, 1, :2]).T
    good = (eyes[:, :, 2].min(axis=1) > 0.5) & (abs(dx) > 4)
    angle = np.degrees(np.arctan2(dy, dx))
    angle = (angle + 90) % 180 - 90
    raw = median_filter(angle, size=5, mode="nearest")
    result = np.interp(time, t - t[0], raw)
    result[np.interp(time, t - t[0], good.astype(float)) < 0.99] = np.nan
    return result


def demo():
    """Synthetic front-view arm abduction and elbow flexion, with stationary feet."""
    t = np.arange(121) / 30
    uv = np.zeros((len(t), len(NAMES), 3))
    for side, sign in enumerate([1, -1]):
        uv[:, side, :2] = [320 + sign * 60, 105]
        uv[:, 6 + side, :2] = [320 + sign * 42, 259]
        uv[:, 8 + side, :2] = [320 + sign * 44, 387]
        uv[:, 10 + side, :2] = [320 + sign * 46, 516]
        alpha = 0.16 + 1.18 * np.sin(np.pi * t / 4) ** 2 * (1 if side == 0 else 0.3)
        beta = alpha + 0.45 * np.sin(np.pi * t / 4) ** 2
        for j, angle, length in [(2, alpha, 92), (4, beta, 80)]:
            uv[:, j + side, :2] = uv[:, j - 2 + side, :2] + length * np.stack(
                (sign * np.sin(angle), np.cos(angle)), axis=1
            )
    uv[:, :, 2] = 1
    return t, uv


def squat():
    """Side-view test with known hip descent and symmetric bent knees."""
    time = np.arange(121) / 30
    points = np.ones((len(time), len(NAMES), 3))
    angle = 0.08 + 0.42 * np.sin(np.pi * time / 4) ** 2
    ankle = np.tile([0.0, 0.08], (len(time), 1))
    knee = ankle + 0.43 * np.stack([np.sin(angle), np.cos(angle)], axis=1)
    hip = knee + 0.43 * np.stack([-np.sin(angle), np.cos(angle)], axis=1)
    shoulder = hip + [0, 0.52]
    elbow = shoulder + [0.08, -0.3]
    wrist = elbow + [0.17, -0.2]
    for j, pt in enumerate([shoulder, elbow, wrist, hip, knee, ankle]):
        points[:, 2 * j : 2 * j + 2, :2] = ([240, 520] + pt * [300, -300])[:, None, :]
    return time, points
