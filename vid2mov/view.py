"""Inspect the Unitree MJCF or replay a recorded G1 trajectory in MuJoCo."""

import argparse
import json
import os
import sys
import sysconfig
import time
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from . import robot
from .camera import Camera


def load(path=None):
    if path is None:
        m = robot.vendor_model()
        # The factory file places the floor and collision copies in group 0.
        # Separate them for display without touching collision masks.
        m.geom_group[(m.geom_group == 0) & (m.geom_bodyid != 0)] = 3
        return m, np.array([0.0]), robot.neutral(m)[None]

    with np.load(path, allow_pickle=False) as trajectory:
        times = trajectory["time"]
        payload = None
        if "state" in trajectory:
            state = trajectory["state"]
            if state.ndim == 2 and state.shape[1] == 84:
                metrics = json.loads(path.with_name("metrics.json").read_text())
                payload = metrics["mass_kg"]
            m = robot.load_robot(payload=payload)
            if state.shape != (len(times), m.nq + m.nv):
                raise ValueError("Expected a G1 rollout including positions and velocities")
            q = state[:, : m.nq]
        else:
            m = robot.load_robot()
            q = trajectory["qpos"]
        joints = [m.joint(i).name for i in range(1, 30)]
        if not np.array_equal(trajectory["joints"], joints):
            raise ValueError("Joint order differs from the 29-DOF G1")
    if (
        times.ndim != 1
        or not len(times)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or q.shape != (len(times), m.nq)
        or not np.isfinite(q).all()
    ):
        raise ValueError("Invalid G1 poses or timestamps")
    return m, times - times[0], q


def snapshot(path, m, d, replay):
    # Supersample the three views separately to bound peak memory.
    views = []
    for angle in (0, -35, -90):
        width = 1760 if replay else 1000
        camera = Camera(
            width,
            1560,
            angle=angle,
            elevation=6,
            span=1.76 if replay else 1.61,
            center=(0, 0, 0.73 if replay else 0.68),
        )
        frame = camera.frame(m, d)
        views.append(cv2.resize(frame, (width // 2, 780), interpolation=cv2.INTER_AREA))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.hstack(views)):
        raise OSError(f"Cannot write {path}")


def movie(path, m, d, times, poses):
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 30, (880, 800))
        if writer.isOpened():
            break
    else:
        raise OSError(f"Cannot open video writer for {path}")
    try:
        angle = -58 if m.nq == 43 else -22
        camera = Camera(1100, 1000, angle=angle, span=1.75, center=(0, 0, 0.73))
        for t in np.arange(0, times[-1] + 1e-6, 1 / 30):
            i = np.argmin(abs(times - t))
            d.qpos[:] = poses[i]
            d.time = times[i]
            mj.mj_forward(m, d)
            frame = camera.frame(m, d)
            writer.write(cv2.resize(frame, (880, 800), interpolation=cv2.INTER_AREA))
    finally:
        writer.release()


def mac_viewer():
    # mjpython owns the Cocoa main thread. With uv's symlinked interpreter,
    # dyld also needs the base installation's libpython directory.
    if sys.platform != "darwin" or "MJPYTHON_BIN" in os.environ:
        return
    lib = sysconfig.get_config_var("LIBDIR") or str(Path(sys.base_prefix) / "lib")
    launcher = Path(sys.executable).with_name("mjpython")
    env = os.environ.copy()
    old = env.get("DYLD_FALLBACK_LIBRARY_PATH")
    env["DYLD_FALLBACK_LIBRARY_PATH"] = lib + (os.pathsep + old if old else "")
    os.execve(launcher, [str(launcher), "-m", "vid2mov.view", *sys.argv[1:]], env)


def inspect(m, d, times, poses):
    import mujoco.viewer

    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = [0, 0, 0.68]
            window.cam.azimuth = 150
            window.cam.elevation = -9
            window.cam.distance = 2.1
            window.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
            window.opt.sitegroup[:] = 0
        start = time.monotonic()
        while window.is_running():
            now = time.monotonic()
            if len(times) > 1:
                elapsed = (now - start) % (times[-1] + 0.5)
                i = np.searchsorted(times, elapsed, side="right") - 1
                with window.lock():
                    d.time = times[i]
                    d.qpos[:] = poses[i]
                    mj.mj_forward(m, d)
            window.sync()
            time.sleep(max(0, 1 / 60 - (time.monotonic() - now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Reference, rollout or adapted pickup NPZ")
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--movie", type=Path, help="Save a robot-only MP4 replay and exit")
    out.add_argument("--snapshot", type=Path, help="Save three headless views and exit")
    parser.add_argument("--at", type=float, default=0, help="Snapshot time in replay seconds")
    args = parser.parse_args()
    if not args.snapshot and not args.movie:
        mac_viewer()
    if args.movie and not args.replay:
        parser.error("--movie requires --replay")
    m, times, poses = load(args.replay)
    d = mj.MjData(m)
    if args.at and not args.snapshot:
        parser.error("--at requires --snapshot")
    if not 0 <= args.at <= times[-1]:
        parser.error(f"Choose a time from 0 to {times[-1]:.3f} s")
    i = np.argmin(abs(times - args.at))
    d.time = times[i]
    d.qpos[:] = poses[i]
    mj.mj_forward(m, d)
    if args.snapshot:
        snapshot(args.snapshot, m, d, args.replay is not None)
    elif args.movie:
        movie(args.movie, m, d, times, poses)
    else:
        inspect(m, d, times, poses)


if __name__ == "__main__":
    main()
