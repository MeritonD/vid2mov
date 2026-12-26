"""Run with python -m vid2mov --help."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import human, object_track, pose, preview, retarget, robot, sim


def run(args):
    path = args.out
    video = args.video
    full = None
    if video and video.resolve() == (path / "comparison.mp4").resolve():
        raise ValueError("Choose an output folder different from your input movie")
    if video:
        raw_time, full = pose.all_landmarks(video, args.weights, args.crop)
        if len(raw_time) < 3:
            raise ValueError("Too few decoded frames")
        raw_points = full[:, pose.INDEX]
    elif args.keypoints:
        with np.load(args.keypoints, allow_pickle=False) as src:
            raw_time, raw_points = src["time"], src["keypoints"]
            full = src.get("landmarks_2d")
            if "names" in src and tuple(src["names"]) != pose.NAMES:
                raise ValueError("Keypoint order must match vid2mov.pose.NAMES")
    elif args.demo == "squat":
        raw_time, raw_points = pose.squat()
        args.view = "right"
        args.scale = 300
    else:
        raw_time, raw_points = pose.demo()
    if args.start < 0 or (args.end is not None and args.end <= args.start):
        raise ValueError("Choose an interval with 0 <= start < end")
    path.mkdir(parents=True, exist_ok=True)
    archive = path / "observations.npz"
    if not args.keypoints or args.keypoints.resolve() != archive.resolve():
        np.savez_compressed(
            archive,
            time=raw_time,
            keypoints=raw_points,
            names=pose.NAMES,
            **({"landmarks_2d": full} if full is not None else {}),
        )
    use = raw_time >= args.start
    if args.end is not None:
        use &= raw_time <= args.end
    raw_time, raw_points = raw_time[use], raw_points[use]
    if args.copy_arm:
        if args.view == "front":
            raise ValueError("Copying a hidden arm requires a side view")
        visible = 1 if args.copy_arm == "right" else 0
        raw_points[:, 1 - visible : 6 : 2] = raw_points[:, visible:6:2]
    time, points = human.resample(raw_time, raw_points)
    obj = None
    if args.object_patch:
        if not video:
            raise ValueError("Object tracking requires --video")
        obj = object_track.measure(video, args.object_patch, raw_time[0], raw_time[-1])
        np.savez_compressed(path / "object.npz", **obj)

    if full is not None:
        full = full[use]
    roll = pose.head_roll(raw_time, full, time) if full is not None else None
    xyz, contacts, scale = human.lift(time, points, args.height, args.view, args.scale)
    if args.fixed_feet:
        contacts[:] = True
    model = robot.load_robot()
    ref, goals = retarget.solve(model, xyz, contacts, args.height)
    rollout, failure = sim.rollout(model, time, ref)
    stats = sim.assess(model, rollout, failure)
    angle = retarget.fidelity(model, ref, xyz)
    stats["worst_limb_p95_deg"] = angle
    stats["passed"] = stats["tracking_passed"] and angle < 35
    if obj is not None:
        y = obj["center_px"][:, 1]
        stats["upward_patch_travel_px"] = float(y[0] - np.nanmin(y))
        stats["object_coverage"] = float(np.isfinite(y).mean())
    stats["assumed_fixed_feet"] = args.fixed_feet
    stats["copied_from_arm"] = args.copy_arm
    stats["passed"] = stats["passed"] and not args.copy_arm and obj is None
    stats.update(
        source=str(video or args.keypoints or f"synthetic-{args.demo}"),
        height_m=args.height,
        facing=args.view,
        pixels_per_metre=scale,
        crop=args.crop,
        frames=len(time),
        source_start_s=float(raw_time[0]),
        source_end_s=float(raw_time[-1]),
        physics_hz=1 / model.opt.timestep,
        mujoco=mj.__version__,
    )
    joints = np.array([model.joint(i).name for i in range(1, model.njnt)])
    np.savez_compressed(
        path / "human.npz",
        time=time,
        names=pose.NAMES,
        points=points,
        xyz_m=xyz,
        planted=contacts,
        **({"head_roll_deg": roll} if roll is not None else {}),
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
            roll,
            float(raw_time[0]),
            obj,
            args.copy_arm,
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
    parser.add_argument("--start", type=float, default=0, help="First source second to fit")
    parser.add_argument("--end", type=float, help="Last source second to fit")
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
    parser.add_argument(
        "--copy-arm",
        choices=("left", "right"),
        help="Side view only. Copy the visible arm onto the hidden side and flag the take for review.",
    )
    parser.add_argument(
        "--fixed-feet",
        action="store_true",
        help="Assume two planted feet throughout the selected window",
    )
    parser.add_argument(
        "--object-patch",
        type=int,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Track a textured object patch from the first selected frame",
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
