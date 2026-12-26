import mujoco as mj
import numpy as np

from vid2mov import robot


def test_sim_uses_unitree_visuals_without_changing_collision_masks():
    original = robot.vendor_model()
    sim = robot.load_robot()
    assert original.nmesh == sim.nmesh == 36
    assert original.nu == sim.nu == 29
    poses = []
    for m in [original, sim]:
        visual = m.geom_group == 1
        np.testing.assert_array_equal(np.sort(m.geom_dataid[visual]), np.arange(36))
        assert not np.any(m.geom_contype[visual] | m.geom_conaffinity[visual])
        d = mj.MjData(m)
        d.qpos[:] = robot.neutral(m)
        d.joint("right_shoulder_pitch_joint").qpos[0] = -1.2
        mj.mj_forward(m, d)
        poses.append(np.c_[d.geom_xpos[visual], d.geom_xmat[visual]])
    np.testing.assert_allclose(*poses, atol=1e-7)
    assert np.all(sim.geom_group[sim.geom_contype == 1] == 3)
