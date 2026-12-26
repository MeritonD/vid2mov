"""Run with python -m vid2mov --help."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import human, pose, preview, retarget, robot, sim


def run(args):
    path = args.out
    video = args.video
    if video and video.resolve() == (path / "comparison.mp4").resolve():
        raise ValueError("Choose an output folder different from your input movie")
    if video:
        raw_time, raw_points = pose.detect(video, args.weights, args.crop)
    elif args.keypoints:
        with np.load(args.keypoints, allow_pickle=False) as src:
            raw_time, raw_points = src["time"], src["keypoints"]
            if "names" in src and tuple(src["names"]) != pose.NAMES:
                raise ValueError("Keypoint order must match vid2mov.pose.NAMES")
    elif args.demo == "squat":
        raw_time, raw_points = pose.squat()
        args.view = "right"
        args.scale = 300
    else:
        raw_time, raw_points = pose.demo()
    time, points = human.resample(raw_time, raw_points)
    xyz, contacts, scale = human.lift(time, points, args.height, args.view, args.scale)
    model = robot.load_robot()
    ref, goals = retarget.solve(model, xyz, contacts, args.height)
    rollout, failure = sim.rollout(model, time, ref)
    stats = sim.assess(model, rollout, failure)
    angle = retarget.fidelity(model, ref, xyz)
    stats["worst_limb_p95_deg"] = angle
    stats["passed"] = stats["tracking_passed"] and angle < 35
    stats.update(
        source=str(video or args.keypoints or f"synthetic-{args.demo}"),
        height_m=args.height,
        facing=args.view,
        pixels_per_metre=scale,
        crop=args.crop,
        frames=len(time),
        physics_hz=1 / model.opt.timestep,
        mujoco=mj.__version__,
    )
    path.mkdir(parents=True, exist_ok=True)
    joints = np.array([model.joint(i).name for i in range(1, model.njnt)])
    np.savez_compressed(
        path / "observations.npz", time=raw_time, keypoints=raw_points, names=pose.NAMES
    )
    np.savez_compressed(
        path / "human.npz", time=time, names=pose.NAMES, points=points, xyz_m=xyz, planted=contacts
    )
    np.savez_compressed(
        path / "reference.npz",
        time=time,
        qpos=ref,
        joints=joints,
        landmark_names=pose.NAMES,
        targets_m=goals,
    )
    np.savez_compressed(path / "rollout.npz", **rollout, joints=joints, passed=stats["passed"])
    report = json.dumps(stats, indent=2, allow_nan=False)
    (path / "metrics.json").write_text(report + "\n")
    print(report)
    if not args.no_preview:
        preview.render(
            path / "comparison.mp4",
            model,
            time,
            points,
            ref,
            rollout,
            failure,
            video,
            args.view,
            stats["passed"],
        )
    elif (path / "comparison.mp4").exists():
        print("Preview skipped. Any existing comparison.mp4 is from an earlier run.")
    print("Saved", path.resolve())


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct one fixed-camera, full-body clip in MuJoCo."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--demo", nargs="?", const="raise", choices=("raise", "squat"), help="Synthetic landmarks"
    )
    src.add_argument("--video", type=Path, help="Input video")
    src.add_argument("--keypoints", type=Path, help="Replay an observations.npz")
    parser.add_argument("--out", type=Path, default=Path("runs/latest"))
    parser.add_argument(
        "--view",
        choices=("front", "right", "left"),
        default="front",
        help="Direction the person faces in the image",
    )
    parser.add_argument("--height", type=float, default=1.75, help="Subject height in metres")
    parser.add_argument("--scale", type=float, help="Known image pixels per metre at subject depth")
    parser.add_argument(
        "--crop",
        type=float,
        nargs=3,
        metavar=("CX", "CY", "SIDE"),
        help="Fixed square detector crop, in original image pixels",
    )
    parser.add_argument("--weights", type=Path, default=pose.ASSETS / "pose_landmarker_full.task")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, KeyError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
