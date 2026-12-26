"""Damped differential IK from semantic human landmarks to robot joint angles."""

import mujoco as mj
import numpy as np

from .robot import landmarks, neutral


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def targets(xyz, planted, rest, base, height):
    """Preserve limb directions, using the robot's segment lengths and hip width."""
    hip = xyz[:, 6:8].mean(axis=1)
    leg = (rest[6:8, 2] - rest[10:12, 2]).mean()
    ratio = leg / (0.495 * height)
    root = np.tile(base, (len(hip), 1))
    root[:, :2] += (hip[:, :2] - hip[0, :2]) * ratio
    root[:, 2] += np.clip((hip[:, 2] - 0.54 * height) * ratio, -0.35, 0.005)
    goal = rest[None, :, :] + (root - base)[:, None, :]
    up = unit(xyz[:, :2].mean(axis=1) - hip)
    goal[:, :2] += (up - [0, 0, 1])[:, None, :] * 0.29
    for a, b in [(0, 2), (2, 4), (6, 8), (8, 10)]:
        length = np.linalg.norm(rest[a : a + 2] - rest[b : b + 2], axis=1)
        goal[:, b : b + 2] = goal[:, a : a + 2] + length[None, :, None] * unit(
            xyz[:, b : b + 2] - xyz[:, a : a + 2]
        )
    for side in range(2):
        foot = goal[:, 10 + side]
        foot[:, 2] = 0.035 + ratio * np.maximum(xyz[:, 10 + side, 2] - 0.045 * height, 0)
        starts, ends = np.where(np.diff(np.r_[False, planted[:, side], False]))[0].reshape(-1, 2).T
        for lo, hi in zip(starts, ends):
            # Limit lateral reach so a planted foot can remain flat within
            # the G1 ankle roll range. Keep the anchor fixed through stance.
            anchor = np.median(foot[lo:hi, :2], axis=0)
            pelvis_y = np.median(goal[lo:hi, 6 + side, 1])
            reach = max(0.02, np.min(goal[lo:hi, 6 + side, 2] - 0.035) * np.tan(0.22))
            anchor[1] = pelvis_y + np.clip(anchor[1] - pelvis_y, -reach, reach)
            foot[lo:hi, :2] = anchor
            foot[lo:hi, 2] = 0.035
    return root, goal


def solve(model, xyz, planted, height):
    ids = landmarks(model)
    d = mj.MjData(model)
    rest = neutral(model)
    d.qpos[:] = rest
    mj.mj_forward(model, d)
    roots, goals = targets(xyz, planted, d.xpos[ids], rest[:3], height)
    ref = np.tile(rest, (len(xyz), 1))
    low, high = model.jnt_range[1:].T
    J = np.zeros((12, 3, model.nv))
    Jr = np.zeros((2, 3, model.nv))
    q = d.qpos[7:]
    eye = np.eye(len(q))
    for i, goal in enumerate(goals):
        d.qpos[:3] = roots[i]
        previous = q.copy()
        w = np.array([1, 1, 1, 1, 1.5, 1.5, 0, 0, 0.55, 0.55, 3, 3])
        w[10:] += 3 * planted[i]
        # Bent knees are needed for a low pelvis. Initialize on this
        # branch so a straight knee does not trap the linearized solve.
        if i == 0:
            bend = np.arccos(np.clip((roots[i, 2] - 0.167) / 0.625, 0.2, 1))
            for offset in [0, 6]:
                q[offset : offset + 6] = [-bend, 0, 0, 2 * bend, -bend, 0]
        for _ in range(30 if i == 0 else 8):
            mj.mj_forward(model, d)
            for j, idx in enumerate(ids):
                mj.mj_jacBody(model, d, J[j], Jr[j - 10] if j >= 10 else None, int(idx))
            # Match foot up vectors to the support plane.
            tilt = np.cross(d.xmat[ids[10:]].reshape(2, 3, 3)[:, :, 2], [0, 0, 1])
            A = np.vstack(
                (
                    (J[:, :, 6:] * w[:, None, None]).reshape(-1, len(q)),
                    0.65 * Jr[:, :2, 6:].reshape(-1, len(q)),
                )
            )
            b = np.r_[((goal - d.xpos[ids]) * w[:, None]).ravel(), 0.65 * tilt[:, :2].ravel()]
            rhs = A.T @ b + 0.003 * (rest[7:] - q) + 0.005 * (previous - q)
            step = np.linalg.solve(A.T @ A + 0.012 * eye, rhs)
            q[:] = np.clip(q + np.clip(step, -0.22, 0.22), low + 0.001, high - 0.001)
            if np.linalg.norm(step) < 1e-5:
                break
        ref[i] = d.qpos
    return ref, goals


def fidelity(model, ref, xyz):
    """Compare limb directions before and after IK so an easy, altered target cannot hide."""
    from .pose import EDGES

    ids = landmarks(model)
    d = mj.MjData(model)
    actual = np.empty_like(xyz)
    for i, q in enumerate(ref):
        d.qpos[:] = q
        mj.mj_kinematics(model, d)
        actual[i] = d.xpos[ids]
    a, b = np.array(EDGES[4:]).T
    fitted = unit(actual[:, a] - actual[:, b])
    human = unit(xyz[:, a] - xyz[:, b])
    angle = np.degrees(np.arccos(np.sum(human * fitted, axis=-1).clip(-1, 1)))
    # Consider each limb separately, even if only one has been lost.
    return float(np.percentile(angle, 95, axis=0).max())
