"""A torque controller for double support and a free-base simulation benchmark."""

import mujoco as mj
import numpy as np

from .robot import landmarks


def gains(model):
    kp, kd = [], []
    for i in range(1, model.nu + 1):
        name = model.joint(i).name
        p, d = (75, 4)
        if "knee" in name or "hip" in name:
            p, d = 450, 22
        elif "ankle" in name:
            p, d = 270, 11
        elif "waist" in name:
            p, d = 350, 15
        elif "wrist" in name:
            p, d = 16, 1.1
        kp.append(p)
        kd.append(d)
    return np.array(kp), np.array(kd)


def rollout(m, time, ref):
    """Initialize once from the first reference pose. Only motors drive subsequent states."""
    d = mj.MjData(m)
    d.qpos[:] = ref[0]
    mj.mj_forward(m, d)
    feet = landmarks(m)[10:]
    limits = m.jnt_actfrcrange[1:]
    kp, kd = gains(m)
    dt = m.opt.timestep
    n = round(time[-1] / dt)
    state = np.empty((n + 1, m.nq + m.nv))
    target = np.empty((n, m.nq))
    reference_rate = np.empty((n, m.nu))
    observation = np.empty((n, 6 + 2 * m.nu))
    raw = np.empty((n, m.nu))
    force = np.zeros((n, 2))
    contact_force = np.empty(6)
    motor = np.empty_like(raw)
    wrench = m.body_mass.sum() * 9.81
    jac = np.zeros((3, m.nv))
    state[0] = np.r_[d.qpos, d.qvel]
    failure = None
    for i in range(n):
        mj.mj_step1(m, d)
        k = min(np.searchsorted(time, i * dt, side="right"), len(time) - 1)
        v = (ref[k] - ref[k - 1]) / (time[k] - time[k - 1])
        desired = ref[k - 1] + (i * dt - time[k - 1]) * v
        target[i] = desired
        reference_rate[i] = v[7:]
        observation[i, :3] = -d.body("pelvis").xmat[6:9]
        observation[i, 3:6] = d.qvel[3:6]
        observation[i, 6:35] = d.qpos[7:]
        observation[i, 35:] = d.qvel[6:]
        torque = kp * (desired[7:] - d.qpos[7:]) + kd * (v[7:] - d.qvel[6:]) + d.qfrc_bias[6:]
        # Approximate static ground reactions under the projected COM. These
        # forces only influence motor commands, never the floating base directly.
        com = d.subtree_com[0]
        l, r = d.xpos[feet]
        share = np.clip((com[1] - r[1]) / max(l[1] - r[1], 0.04), 0.05, 0.95)
        for body, ratio in zip(feet, [share, 1 - share]):
            cop = d.xpos[body].copy()
            cop[0] += np.clip(com[0] - cop[0], -0.045, 0.11)
            cop[2] = 0
            mj.mj_jac(m, d, jac, None, cop, int(body))
            torque -= jac[2, 6:] * wrench * ratio
        raw[i] = torque
        motor[i] = np.clip(torque, *limits.T)
        d.ctrl[:] = motor[i]
        mj.mj_step2(m, d)
        if not np.isfinite(d.qpos).all() or abs(d.time - (i + 1) * dt) > 1e-6:
            raise ValueError("Unstable simulation, discard this run")
        state[i + 1] = np.r_[d.qpos, d.qvel]
        for j, contact in enumerate(d.contact):
            body_ids = m.geom_bodyid[contact.geom]
            for side, foot in enumerate(feet):
                if foot in body_ids and 0 in body_ids:
                    mj.mj_contactForce(m, d, j, contact_force)
                    force[i, side] += contact_force[0]
        if d.qpos[2] < 0.45 or np.sum(d.qpos[4:6] ** 2) > 0.15:
            failure = (i + 1) * dt
            n = i + 1
            break
    # Full simulation state includes privileged coordinates, not onboard observations.
    return {
        "time": np.arange(n) * dt,
        "state": state[:n],
        "next_state": state[1 : n + 1],
        "observation": observation[:n],
        "reference": target[:n],
        "reference_rate": reference_rate[:n],
        "end_of_clip": np.arange(n) == n - 1,
        "fell": (np.arange(n) == n - 1) & (failure is not None),
        "requested_nm": raw[:n],
        "action_nm": motor[:n],
        "foot_normal_n": force[:n],
    }, failure


def assess(m, data, failure):
    error = data["state"][:, : m.nq] - data["reference"]
    rmse = np.sqrt(np.mean(error[:, 7:] ** 2))
    drift = np.linalg.norm(error[:, :3], axis=1).max()
    saturation = np.mean(abs(data["requested_nm"] - data["action_nm"]) > 1e-6)
    return {
        "duration_s": round(len(error) * m.opt.timestep, 4),
        "fall_time_s": failure,
        "joint_rmse_rad": float(rmse),
        "max_pelvis_error_m": float(drift),
        "saturated_motor_fraction": float(saturation),
        "tracking_passed": bool(
            failure is None and rmse < 0.15 and drift < 0.15 and saturation < 0.01
        ),
    }
