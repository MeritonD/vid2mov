"""Headless, orthographic comparison. Draw only measured and forward-kinematic points."""

import cv2
import mujoco as mj
import numpy as np

from .pose import EDGES, decode
from .robot import landmarks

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


def camera(xyz, view):
    x, y, z = np.asarray(xyz).T
    a, b = {"front": (0.90, 0.436), "right": (0.38, 0.925), "left": (0.38, -0.925)}[view]
    u = a * y + b * x
    v = z * 0.981 - (a * x - b * y) * 0.19
    return np.stack([W / 2 + 225 * u, 465 - 225 * v], axis=-1).round().astype(int)


def panel(title, index, color):
    frame = np.full((H, W, 3), (33, 26, 21), np.uint8)
    label(frame, (24, 46), index, color, 0.55, 2)
    label(frame, (66, 46), title, INK, 0.60, 1)
    line(frame, (24, 65), (W - 24, 65), (66, 54, 44), 1)
    return frame


def robot_panel(model, d, ids, q, simulated, stopped, view, trial=None):
    def project(xyz):
        return camera(xyz, view)

    d.qpos[:] = q
    mj.mj_forward(model, d)
    color = GREEN if simulated else BLUE
    if stopped:
        color = AMBER
    title = "PHYSICS" if simulated else "G1 REFERENCE"
    frame = panel(trial or title, "03" if simulated else "02", color)
    for y in np.arange(-3, 3, 0.25):
        for a, b in [((-3, y, 0), (3, y, 0)), ((y, -3, 0), (y, 3, 0))]:
            line(frame, *project([a, b]), (50, 41, 34), 1)
    p = d.xpos[ids]
    uv = project(p)
    for ankle in p[10:]:
        center = project([*ankle[:2], 0])
        cv2.ellipse(frame, tuple(center), (34, 6), 0, 0, 360, (20, 15, 12), -1, AA)
    for i, j in [(1, 3), (3, 5), (7, 9), (9, 11), (0, 2), (2, 4), (6, 8), (8, 10)]:
        radius = 11 if i >= 6 else 8
        line(frame, uv[i], uv[j], (18, 15, 14), radius * 2 + 4)
        line(frame, uv[i], uv[j], (165, 158, 150), radius * 2)
        line(frame, uv[i] - 2, uv[j] - 2, INK, radius)
        for k in [i, j]:
            cv2.circle(frame, tuple(uv[k]), radius, (63, 55, 47), -1, AA)
            cv2.circle(frame, tuple(uv[k]), radius // 2, color, -1, AA)
    for i in [10, 11]:
        direction = d.xmat[ids[i]].reshape(3, 3)
        shoe = project(p[i] + np.array([[-0.04, 0, -0.012], [0.115, 0, -0.012]]) @ direction.T)
        line(frame, *shoe, (123, 112, 100), 12)
    torso = d.body("torso_link")
    chest = torso.xpos
    rotation = torso.xmat.reshape(3, 3)
    bust = project(chest + np.array([[0, 0, 0.05], [0, 0, 0.20]]) @ rotation.T)
    line(frame, *project([d.qpos[:3] - [0, 0, 0.07], chest + [0, 0, 0.1]]), (114, 99, 86), 34)
    line(frame, uv[6], uv[7], (126, 111, 98), 24)
    line(frame, *bust, INK, 46)
    line(
        frame,
        *project(chest + np.array([[0.08, -0.045, 0.17], [0.08, 0.045, 0.17]]) @ rotation.T),
        color,
        6,
    )
    head = project(chest + rotation[:, 2] * 0.367)
    cv2.ellipse(frame, tuple(head), (19, 23), 0, 0, 360, INK, -1, AA)
    cv2.ellipse(frame, tuple(head + [4, -1]), (16, 17), 0, 0, 360, (57, 46, 39), -1, AA)
    line(frame, head + [1, -3], head + [13, -3], color, 3)
    if trial:
        draw_load(frame, d, project, uv, color)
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
    ids = landmarks(m)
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
                robot_panel(m, d, ids, ref[i], False, False, view),
                robot_panel(m, d, ids, q, True, failure is not None and t >= failure, view),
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


def draw_load(frame, d, project, uv, color):
    """Draw the simulated free object, including its measured orientation."""
    from itertools import product

    load = d.geom("load")
    offsets = np.array(list(product((-0.11, 0.11), (-0.13, 0.13), (-0.17, 0.17))))
    vertices = project(load.xpos + offsets @ load.xmat.reshape(3, 3).T)
    far = project(d.geom("left_pad").xpos)
    line(frame, uv[4], far, INK, 8)
    cv2.circle(frame, tuple(far), 8, color, -1, AA)
    for face, shade in [
        ([4, 6, 7, 5], (54, 110, 181)),
        ([0, 4, 5, 1], (70, 147, 225)),
        ([1, 5, 7, 3], AMBER),
    ]:
        cv2.fillConvexPoly(frame, vertices[face], shade, AA)
    near = project(d.geom("right_pad").xpos)
    line(frame, uv[3], uv[5], INK, 11)
    line(frame, uv[5], near, INK, 8)
    cv2.circle(frame, tuple(near), 8, color, -1, AA)


def render_lift(folder, m, meta, trace, human):
    d = mj.MjData(m)
    ids = landmarks(m)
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
                    ids,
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
