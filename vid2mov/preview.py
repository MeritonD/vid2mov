"""Compare the source with the G1 visual meshes at the fitted and simulated poses."""

from functools import lru_cache

import cv2
import mujoco as mj
import numpy as np

from .camera import Camera
from .pose import EDGES, decode

W, H = 432, 576
INK = (240, 239, 231)
BLUE = (242, 181, 89)
GREEN = (173, 223, 76)
AMBER = (85, 175, 250)
AA = cv2.LINE_AA


def label(frame, xy, msg, color=INK, scale=0.52, width=1):
    cv2.putText(frame, msg, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, width, AA)


def line(img, a, b, color, size):
    cv2.line(img, tuple(a), tuple(b), color, size, AA)


@lru_cache(maxsize=2)
def camera(view):
    angle = {"front": -17, "right": -67, "left": 67}[view]
    return Camera(
        648, 648, angle=angle, span=1.75, center=(0.09 if view != "front" else 0, 0, 0.73)
    )


def panel(title, index, color):
    frame = np.full((H, W, 3), (33, 26, 21), np.uint8)
    label(frame, (24, 46), index, color, 0.55, 2)
    label(frame, (66, 46), title, INK, 0.60, 1)
    line(frame, (24, 65), (W - 24, 65), (66, 54, 44), 1)
    return frame


def robot_panel(model, d, q, simulated, stopped, view, trial=None):
    d.qpos[:] = q
    mj.mj_forward(model, d)
    color = GREEN if simulated else BLUE
    if stopped:
        color = AMBER
    title = "G1 PHYSICS" if simulated else "G1 REFERENCE"
    frame = panel(trial or title, "03" if simulated else "02", color)
    frame[75 : 75 + W] = cv2.resize(
        camera(view).frame(model, d), (W, W), interpolation=cv2.INTER_AREA
    )
    if trial:
        label(frame, (24, 535), f"Box lift   {max(0, q[38] - 0.17) * 100:.1f} cm", color)
    elif stopped:
        label(frame, (24, 535), "FALL   /   rollout stopped", color)
    elif simulated:
        label(frame, (24, 535), f"Pelvis height   {q[2]:.2f} m", color)
    else:
        label(frame, (24, 535), "Kinematic fit   /   29 joints", color)
    return frame


def source_panel(points, frame, t, shape, obj=None, copy_arm=None):
    img = panel("SOURCE   /   2D", "01", AMBER)
    h, w = shape
    s = min((W - 24) / w, 412 / h)
    x, y = round((W - w * s) / 2), round(286 - h * s / 2)
    if frame is not None:
        resized = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        img[y : y + len(resized), x : x + resized.shape[1]] = resized
    uv = (points[:, :2] * s + [x, y]).round().astype(int)
    for i, j in EDGES:
        line(img, uv[i], uv[j], (37, 31, 23), 6)
        line(img, uv[i], uv[j], INK, 2)
    for point in uv:
        cv2.circle(img, tuple(point), 5, AMBER, -1, AA)
    label(
        img,
        (24, 535),
        f"{t:05.2f} s    /    " + ("Video" if frame is not None else "Keypoints"),
        AMBER,
    )
    if obj is not None:
        idx = np.argmin(abs(obj["time"] - t))
        center = obj["center_px"][idx]
        if np.isfinite(center).all():
            a, b = (center * s + [x, y]).astype(int)
            cv2.drawMarker(img, (a, b), GREEN, cv2.MARKER_CROSS, 18, 3, AA)
            dy = obj["center_px"][0, 1] - center[1]
            label(img, (24, 94), f"Patch lift  {dy:+.0f} px", GREEN, 0.46)
    if copy_arm:
        label(img, (215, 94), ("L" if copy_arm == "right" else "R") + " arm inferred", AMBER, 0.45)
    return img


def render(
    path,
    m,
    time,
    points,
    ref,
    data,
    failure,
    video,
    view,
    passed,
    roll=None,
    offset=0,
    obj=None,
    copy_arm=None,
):
    d = mj.MjData(m)
    if video:
        stream = decode(video)
        current = next(stream)
        upcoming = next(stream, None)
    else:
        shape = np.maximum(points[:, :, :2].max(axis=(0, 1))[::-1] * 1.1, [100, 100])
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 30, (W * 3, H))
        if writer.isOpened():
            break
    else:
        raise ValueError("No MP4 encoder available")
    try:
        for i, t in enumerate(time):
            frame = None
            if video:
                while upcoming is not None and abs(upcoming[0] - t - offset) < abs(
                    current[0] - t - offset
                ):
                    current, upcoming = upcoming, next(stream, None)
                frame = current[1]
                shape = frame.shape[:2]
            step = round(t / m.opt.timestep)
            q = (data["state"][step] if step < len(data["state"]) else data["next_state"][-1])[
                : m.nq
            ]
            panels = [
                source_panel(points[i], frame, t + offset, shape, obj, copy_arm),
                robot_panel(m, d, ref[i], False, False, view),
                robot_panel(m, d, q, True, failure is not None and t >= failure, view),
            ]
            label(
                panels[2],
                (W - 105, 45),
                "PASS" if passed else "REVIEW",
                GREEN if passed else AMBER,
                0.45,
                1,
            )
            if roll is not None and np.isfinite(roll[i]):
                label(panels[0], (W - 166, 535), f"Roll {roll[i]:+.1f} deg", AMBER, 0.46)
            out = np.hstack(panels)
            for x in (W, W * 2):
                line(out, (x, 18), (x, H - 18), (56, 48, 41), 1)
            line(out, (0, H - 3), (round((W * 3 - 1) * t / time[-1]), H - 3), GREEN, 4)
            writer.write(out)
    finally:
        writer.release()
        if video:
            stream.close()


def render_lift(folder, m, meta, trace, human):
    d = mj.MjData(m)
    runs = []
    for name in ["open", "pinch"]:
        with np.load(folder / f"{name}.npz") as data:
            runs.append((data["state"], data["pad_normal_n"]))
    frames = decode(meta["source"])
    frame_time, source = next(frames)
    points = human["points"]
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(
            str(folder / "comparison.mp4"), cv2.VideoWriter_fourcc(*codec), 30, (W * 3, H)
        )
        if writer.isOpened():
            break
    else:
        raise ValueError("No MP4 encoder")
    try:
        for i, t in enumerate(human["time"]):
            now = t + trace["time"][0]
            while frame_time < now - 1 / 60:
                frame_time, source = next(frames)
            panels = [
                source_panel(
                    points[i], source, now, source.shape[:2], trace, meta["copied_from_arm"]
                )
            ]
            for j, (state, forces) in enumerate(runs):
                k = min(round(t / m.opt.timestep), len(state) - 1)
                img = robot_panel(
                    m,
                    d,
                    state[k, : m.nq],
                    bool(j),
                    False,
                    "right",
                    ["OPEN PADS", "PINCH GRIP"][j],
                )
                label(
                    img,
                    (24, 94),
                    f"Simulation   /   {m.body('payload').mass[0]:g} kg box",
                    INK,
                    0.45,
                )
                label(img, (240, 535), f"{forces[k].mean():.1f} N / pad", INK, 0.49)
                panels.append(img)
            movie = np.hstack(panels)
            for x in (W, 2 * W):
                line(movie, (x, 18), (x, H - 18), (56, 48, 41), 1)
            writer.write(movie)
    finally:
        writer.release()
        frames.close()
