import json
import sys

import cv2
import mujoco as mj
import numpy as np
import pytest

from vid2mov import human, pose, retarget, robot, sim
from vid2mov.__main__ import main


def test_time_and_occlusion():
    t, p = pose.demo()
    p[15:18, 6] = np.nan
    sampled, filled = human.resample(t + 3, p)
    np.testing.assert_allclose(sampled, t)
    assert np.isfinite(filled).all()
    assert filled[16, 6, 2] == 0
    p[15:35, 6] = np.nan
    with pytest.raises(ValueError, match="left_hip"):
        human.resample(t, p)
    with pytest.raises(ValueError, match="strictly"):
        human.resample(t[::-1], p)


def test_camera_conventions():
    t, p = pose.demo()
    x, c, s = human.lift(t, p)
    assert x.shape == (len(t), 12, 3)
    assert np.all(c)
    assert x[60, 4, 2] > x[0, 4, 2] + 0.45
    assert x[60, 4, 1] > x[60, 5, 1]
    assert 280 < s < 310
    p[:, :, 0] += (t * 80)[:, None]
    for view, direction in [("left", -1), ("right", 1)]:
        x, _, _ = human.lift(t, p, view=view)
        assert direction * (x[-1, 6, 0] - x[0, 6, 0]) > 1


def test_ik_and_controller():
    t, p = pose.demo()
    xyz, c, _ = human.lift(t, p)
    m = robot.load_robot()
    assert m.jnt_type[0] == mj.mjtJoint.mjJNT_FREE
    q, g = retarget.solve(m, xyz, c, 1.75)
    assert np.allclose(g[:, 10:], g[0, 10:])
    assert np.all(q[:, 7:] >= m.jnt_range[1:, 0]) and np.all(q[:, 7:] <= m.jnt_range[1:, 1])
    assert retarget.fidelity(m, q, xyz) < 25
    assert retarget.fidelity(m, np.repeat(q[:1], len(q), axis=0), xyz) > 40
    data, failure = sim.rollout(m, t, q)
    assert failure is None
    assert sim.assess(m, data, failure)["tracking_passed"]
    assert np.all(data["action_nm"] <= m.jnt_actfrcrange[1:, 1] + 1e-8)
    assert data["foot_normal_n"].mean() > 100
    assert np.max(abs(data["state"][:, 0])) > 1e-6
    np.testing.assert_array_equal(data["next_state"][:-1], data["state"][1:])


def test_fall_truncates_transition_log():
    m = robot.load_robot()
    q = np.tile(robot.neutral(m), (31, 1))
    q[:, 3:7] = [0.6, 0.8, 0, 0]
    data, fall = sim.rollout(m, np.arange(31) / 30, q)
    assert fall is not None
    assert not sim.assess(m, data, fall)["tracking_passed"]
    assert len(data["time"]) < 500
    assert len(data["action_nm"]) == len(data["next_state"])


def test_cli_and_replay(tmp_path, monkeypatch):
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["vid2mov", "--demo", "--out", str(out)])
    main()
    assert json.loads((out / "metrics.json").read_text())["passed"]
    movie = cv2.VideoCapture(str(out / "comparison.mp4"))
    assert movie.isOpened()
    assert movie.read()[1].shape == (576, 1296, 3)
    assert movie.get(cv2.CAP_PROP_FRAME_COUNT) == 121
    movie.release()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vid2mov",
            "--keypoints",
            str(out / "observations.npz"),
            "--out",
            str(tmp_path / "replay"),
            "--no-preview",
        ],
    )
    main()
    with np.load(out / "reference.npz") as a, np.load(tmp_path / "replay" / "reference.npz") as b:
        np.testing.assert_array_equal(a["qpos"], b["qpos"])


def test_reject_blank_video(tmp_path):
    weights = pose.ASSETS / "pose_landmarker_full.task"
    if not weights.is_file():
        pytest.skip("optional detector asset unavailable")
    path = str(tmp_path / "blank.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    assert writer.isOpened()
    for _ in range(12):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    t, p = pose.detect(path)
    assert p.shape == (12, 12, 3)
    with pytest.raises(ValueError, match="missing"):
        human.resample(t, p)


def test_squat_moves_free_pelvis():
    t, p = pose.squat()
    t, p = human.resample(t, p)
    xyz, contacts, _ = human.lift(t, p, view="right", pixels_per_metre=300)
    m = robot.load_robot()
    ref, _ = retarget.solve(m, xyz, contacts, 1.75)
    data, fail = sim.rollout(m, t, ref)
    assert fail is None
    assert np.ptp(data["state"][:, 2]) > 0.05
    assert np.ptp(data["observation"][:, 6 + 3]) > 0.35
    assert data["observation"].shape == (2000, 64)
    np.testing.assert_allclose(data["observation"][0, :3], [0, 0, -1])
    assert data["end_of_clip"].sum() == 1 and not data["fell"].any()


def test_roll_tracks_eyes_and_masks_occlusion():
    t = np.arange(30) / 30
    p = np.ones((30, 33, 3))
    p[:, 2, :2] = [30, 20]
    p[:, 5, :2] = [10, 10]
    p[8, 5, 2] = 0.1
    roll = pose.head_roll(t, p, t)
    assert np.isnan(roll[8])
    assert roll[2] == pytest.approx(26.565, abs=0.01)


def test_fit_window_preserves_full_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["vid2mov", "--demo", "--start", "1.5", "--end", "2.5", "--out", str(tmp_path)]
    )
    main()
    with np.load(tmp_path / "observations.npz") as batch:
        assert len(batch["time"]) == 121
    with np.load(tmp_path / "human.npz") as result:
        assert len(result["time"]) == 31
        assert result["time"][0] == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["source_start_s"] == 1.5


def test_object_motion_is_measured_independently_and_occlusion_is_marked():
    from vid2mov.object_track import follow

    patch = np.random.default_rng(12).integers(0, 255, (24, 34, 3), dtype=np.uint8)
    frames = []
    for i in range(15):
        frame = np.zeros((120, 160, 3), np.uint8)
        y = 80 - 3 * i
        if i != 6:
            frame[y : y + 24, 30:64] = patch
        frames.append((i / 30, frame))
    result = np.array(list(follow(frames, (30, 80, 34, 24))))
    assert np.isnan(result[6, 1:3]).all()
    assert result[0, 2] - result[-1, 2] == 42
    assert result[-1, 1] == 47


def test_lift_requires_physical_contact():
    from vid2mov import lift

    t = np.arange(121) / 30
    progress = np.clip((t - 2.1) / 1.2, 0, 1)
    trace = {
        "time": t,
        "center_px": np.column_stack([0 * t, 500 - 240 * (3 * progress**2 - 2 * progress**3)]),
    }
    m = robot.load_robot(payload=0.35)
    assert m.neq == 0
    assert m.joint("payload_joint").type[0] == mj.mjtJoint.mjJNT_FREE
    for gap, expected in [(0.23, False), (0.135, True)]:
        time, q, _ = lift.plan(m, trace, gap)
        data = lift.execute(m, time, q)
        metrics = lift.evaluate(m, data)
        assert metrics["lifted"] == expected
        if expected:
            assert metrics["final_lift_m"] > 0.2
        else:
            assert metrics["peak_lift_m"] < 0.001
