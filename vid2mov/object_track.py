"""Track a selected patch on a rigid object without using human wrist positions."""

from pathlib import Path

import cv2
import numpy as np

from .pose import decode


def follow(frames, rect):
    """Correlate a distinctive object patch, returning NaN for uncertain frames.

    Coordinates are source pixels. A static background patch will appear stationary.
    This measures translation only. It cannot infer mass, contact or depth.
    """
    x, y, w, h = map(int, rect)
    template = None
    missing = 0
    for t, bgr in frames:
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        height, width = image.shape
        if template is None:
            if min(x, y) < 0 or min(w, h) < 8 or x + w > width or y + h > height:
                raise ValueError("Select an object patch inside the first frame, at least 8x8")
            template = image[y : y + h, x : x + w].copy()
            if template.std() < 4:
                raise ValueError("Include a distinctive texture or edge in the object patch")
        margin = min(max(width, height), int(max(w, h) * (0.20 + 0.16 * min(missing, 4))) + 10)
        left, top = max(0, x - margin), max(0, y - margin)
        search = image[top : y + h + margin, left : x + w + margin]
        scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, quality, _, (u, v) = cv2.minMaxLoc(scores)
        if quality < 0.65:
            missing += 1
            yield t, np.nan, np.nan, quality
        else:
            x, y = left + u, top + v
            # Slowly adapt to lighting and local tilt while preserving the selected edge.
            if quality > 0.80:
                template = cv2.addWeighted(template, 0.88, image[y : y + h, x : x + w], 0.12, 0)
            missing = 0
            yield t, x + w / 2, y + h / 2, quality


def measure(video: Path, rect, start, end):
    from itertools import takewhile

    frames = takewhile(lambda item: item[0] <= end, decode(video))
    trace = np.asarray(list(follow(((t, im) for t, im in frames if t >= start), rect)))
    if not trace.size:
        raise ValueError("No frames in object video")
    return {
        "time": trace[:, 0],
        "center_px": trace[:, 1:3],
        "score": trace[:, 3],
        "rect": np.array(rect),
    }
