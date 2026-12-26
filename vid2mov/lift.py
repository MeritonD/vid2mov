"""Quasistatic, two-pad pickup experiment driven by a measured lift signal."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from . import robot, sim


def posture(m, d, variables):
    # Symmetric stance with hip, knee and ankle coupled to keep feet flat.
    pitch, hip, knee, waist, sp, sr, sy, elbow, wp = variables
    q = d.qpos
    q[:7] = [0, 0, 0, np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
    for j, sgn in [(0, 1), (1, -1)]:
        q[7 + j * 6 : 13 + j * 6] = [hip, 0, 0, knee, -(pitch + hip + knee), 0]
        q[22 + j * 7 : 29 + j * 7] = [sp, sgn * sr, sgn * sy, elbow, 0, wp, 0]
    q[21] = waist
    mj.mj_kinematics(m, d)
    q[:3] += [0, 0, 0.035] - d.body(robot.FEET[0]).xpos * [1, 0, 1]
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)


def keyframes(m, targets):
    d = mj.MjData(m)
    seed = np.array([0.15, -0.48, 0.55, 0.1, -0.35, 0.3, 0, 1.0, 0])
    poses = []
    for x, y, z, bend in targets:
        prior = np.array(
            [
                0.1 + 0.64 * bend,
                -0.4 - 1.5 * bend,
                0.46 + 1.0 * bend,
                0.08 + 0.35 * bend,
                -0.24 + 0.65 * bend,
                0.20,
                0,
                1.1,
                0,
            ]
        )

        def residual(v, target=(x, y, z), prior=prior, seed=seed):
            posture(m, d, v)
            hand = d.body("left_wrist_yaw_link")
            pad = hand.xpos + hand.xmat.reshape(3, 3)[:, 0] * 0.078
            return np.r_[
                120 * (pad - target),
                75 * (d.subtree_com[1, 0] - 0.027),
                50 * max(0, abs(v[0] + v[1] + v[2] - 0.17) - 0.65),
                0.15 * (v - prior),
                0.09 * (v - seed),
            ]

        fit = least_squares(
            residual,
            seed,
            bounds=(
                [-0.15, -2.5, 0.05, -0.4, -2.4, -0.7, -2.4, -0.98, -1.2],
                [1.3, 0.25, 2.6, 0.5, 2.1, 1.6, 2.4, 1.95, 1.2],
            ),
            max_nfev=60,
        )
        seed = fit.x
        posture(m, d, seed)
        poses.append(d.qpos[:36].copy())
    return np.array(poses)


def plan(m, trace, squeeze=0.135, wrist_y=None):
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import gaussian_filter1d

    t = trace["time"] - trace["time"][0]
    y = trace["center_px"][:, 1]
    if len(t) < 10 or not np.isfinite(y).all() or np.median(y[:10]) - y.min() < 40:
        raise ValueError("Need a continuous object track and a visible lift")
    lift = gaussian_filter1d(np.maximum(0, np.median(y[:10]) - y), 3)
    lift /= lift.max()
    start = t[np.argmax(lift > 0.045)]
    if start < 1.2:
        raise ValueError("Need at least 1.2s before the lift")

    def smooth(u):
        u = np.clip(u, 0, 1)
        return u * u * (3 - 2 * u)

    reach = smooth(t / (start - 0.6))
    if wrist_y is not None:
        # The wrist sets the approach phase. The tracked object independently
        # sets the timing after contact. Fade to a fixed grasp at the bottom.
        wrist = gaussian_filter1d(wrist_y, 3)
        bottom = np.percentile(wrist[t < start], 95)
        top = np.median(wrist[:10])
        if bottom - top < 30:
            raise ValueError("No visible downward reach before the lift")
        progress = np.clip((wrist - top) / (bottom - top), 0, 1)
        reach = progress + (1 - progress) * smooth((t - start + 0.86) / 0.32)
    grip = smooth((t - start + 0.53) / 0.42)
    goals = np.column_stack(
        (
            0.25 + 0.105 * reach,
            0.24 + (squeeze - 0.24) * grip,
            0.72 - 0.435 * reach + 0.4 * lift,
            reach - lift,
        )
    )
    # Solve at keyframes and interpolate the smooth robot trajectory.
    idx = np.unique(np.r_[np.arange(0, len(t), 5), len(t) - 1])
    knots = keyframes(m, goals[idx])
    q = CubicSpline(t[idx], knots)(t)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    return t, q, goals


def execute(m, t, ref, slow=1.0):
    from scipy.interpolate import CubicSpline

    d = mj.MjData(m)
    dt = m.opt.timestep
    times = np.arange(0, t[-1] * slow, dt)
    spline = CubicSpline(t * slow, ref)
    target = spline(times)
    target[:, 3:7] /= np.linalg.norm(target[:, 3:7], axis=1, keepdims=True)
    rate = spline(times, 1)
    d.qpos[:36] = ref[0]
    kp, kd = sim.gains(m)
    kp = kp * 2.3
    kd = kd * 1.45
    jac = np.zeros((3, m.nv))
    state = np.empty((len(times) + 1, m.nq + m.nv))
    motor = np.empty((len(times), 29))
    grip = np.zeros((len(times), 2))
    pads = [m.geom(side + "_pad").id for side in robot.SIDES]
    box = m.geom("load").id
    force = np.empty(6)
    state[0] = np.r_[d.qpos, d.qvel]
    for i, goal in enumerate(target):
        mj.mj_step1(m, d)
        tau = kp * (goal[7:] - d.qpos[7:36]) + kd * (rate[i, 7:] - d.qvel[6:35]) + d.qfrc_bias[6:35]
        for foot in robot.FEET:
            cop = d.body(foot).xpos.copy()
            cop[0] = np.clip(d.subtree_com[1, 0], -0.04, 0.105)
            cop[2] = 0
            mj.mj_jac(m, d, jac, None, cop, m.body(foot).id)
            tau -= jac[2, 6:35] * m.body_subtreemass[1] * 9.81 * 0.5
        d.ctrl[:] = np.clip(tau, *m.jnt_actfrcrange[1:30].T)
        motor[i] = d.ctrl
        mj.mj_step2(m, d)
        if not np.isfinite(d.qpos).all() or abs(d.time - (i + 1) * dt) > 1e-6:
            raise ValueError("Discarding unstable pickup simulation")
        for j, c in enumerate(d.contact):
            if box in c.geom:
                for side, pad in enumerate(pads):
                    if pad in c.geom:
                        mj.mj_contactForce(m, d, j, force)
                        grip[i, side] += force[0]
        state[i + 1] = np.r_[d.qpos, d.qvel]
    return {
        "time": times,
        "reference_rate": rate[:, 7:],
        "reference": target,
        "state": state[:-1],
        "next_state": state[1:],
        "action_nm": motor,
        "pad_normal_n": grip,
    }


def evaluate(m, data):
    state = data["next_state"]
    rise = state[:, 38] - data["state"][0, 38]
    tail = slice(-round(0.35 / m.opt.timestep), None)
    contact = np.all(data["pad_normal_n"] > 0, axis=1)
    drift = np.linalg.norm(data["reference"][:, :3] - state[:, :3], axis=1)
    return {
        "peak_lift_m": float(max(0, rise.max())),
        "final_lift_m": float(rise[-1]),
        "max_pelvis_error_m": float(drift.max()),
        "two_pad_fraction_last_350ms": float(contact[tail].mean()),
        "lifted": bool(
            np.all(rise[tail] > 0.10) and contact[tail].mean() > 0.95 and drift.max() < 0.12
        ),
    }


def sweep(folder):
    """Repeat one fixed plan while varying payload and surface parameters."""
    import csv

    with np.load(folder / "pinch.npz") as dataset:
        time = dataset["source_time"] - dataset["source_time"][0]
        q = dataset["reference_qpos"]
    rows = []
    for mass in (0.35, 1.0, 2.0, 4.0):
        for friction in (0.01, 0.4, 1.3):
            model = robot.load_robot(payload=mass)
            for name in ("left_pad", "right_pad", "load"):
                model.geom(name).friction[0] = friction
            data = execute(model, time, q)
            rows.append({"mass_kg": mass, "sliding_friction": friction, **evaluate(model, data)})
    with (folder / "sensitivity.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def experiment(folder, mass, render=True):
    import json

    from . import preview

    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Expected a positive payload mass in kg")
    meta = json.loads((folder / "metrics.json").read_text())
    with np.load(folder / "object.npz") as obj, np.load(folder / "observations.npz") as raw:
        trace = dict(obj)
        idx = 4 if meta.get("copied_from_arm") == "left" else 5
        wrist = np.interp(trace["time"], raw["time"], raw["keypoints"][:, idx, 1])
        confidence = np.interp(trace["time"], raw["time"], raw["keypoints"][:, idx, 2])
        visible = confidence > 0.35
        if visible.mean() < 0.8:
            raise ValueError("Wrist hidden too often for the approach")
        wrist = np.interp(trace["time"], trace["time"][visible], wrist[visible])
    m = robot.load_robot(payload=mass)
    out = folder / "adapted"
    out.mkdir(exist_ok=True)
    report = {
        "mass_kg": mass,
        "box_size_m": [0.22, 0.26, 0.34],
        "pad_friction": 1.3,
        "source_start_s": float(trace["time"][0]),
        "source_end_s": float(trace["time"][-1]),
        "target_lift_m": 0.40,
        "dt": m.opt.timestep,
        "mujoco": mj.__version__,
    }
    for name, gap in [("open", 0.23), ("pinch", 0.135)]:
        t, q, goals = plan(m, trace, gap, wrist)
        data = execute(m, t, q)
        metrics = evaluate(m, data)
        report[name] = metrics
        np.savez_compressed(
            out / f"{name}.npz",
            **data,
            **metrics,
            joints=np.array([m.joint(i).name for i in range(1, 30)]),
            source_time=trace["time"],
            pad_goals=goals,
            reference_qpos=q,
        )
    result = json.dumps(report, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(result + "\n")
    print(result)
    if render:
        with np.load(folder / "human.npz") as human:
            preview.render_lift(out, m, meta, trace, human)


def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Test a simulated two-pad lift using a measured object track."
    )
    parser.add_argument("folder", type=Path, help="Side-view pickup run with object.npz")
    parser.add_argument("--mass", type=float, default=0.35)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Also replay the pinch plan under 12 mass and friction settings",
    )
    args = parser.parse_args()
    try:
        experiment(args.folder, args.mass, not args.no_preview)
        if args.sweep:
            sweep(args.folder / "adapted")
    except (ValueError, OSError, KeyError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
