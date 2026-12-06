import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture
def controller():
    pytest.importorskip("robosuite")
    from robosuite.controllers.osc import OperationalSpaceController
    c = object.__new__(OperationalSpaceController)
    c.update = lambda: None
    c.impedance_mode = 'fixed'
    c.use_delta, c.use_ori, c.control_dim = True, True, 6
    c.interpolator_pos = c.interpolator_ori = None
    c.position_limits = c.orientation_limits = None
    c.input_min, c.input_max = -np.ones(6), np.ones(6)
    c.output_max = np.array([.05, .05, .05, .5, .5, .5])
    c.output_min = -c.output_max
    c.action_scale = None
    c.ee_pos = np.array([.1, .2, .3])
    c.ee_ori_mat = Rotation.from_euler('x', 20, degrees=True).as_matrix()
    c.goal_pos, c.goal_ori = np.zeros(3), np.eye(3)
    return c


def test_native_zero_rotation_keeps_target(controller):
    c = controller
    initial_target = c.goal_ori.copy()
    for offset in (0., .01):
        c.ee_pos[0] += offset
        action = np.array([.2, -.4, .6, 0., 0., 0.])
        c.set_goal(action)
        np.testing.assert_allclose(c.goal_pos, c.ee_pos + action[:3]*.05)
        np.testing.assert_array_equal(c.goal_ori, initial_target)
    assert 'set_goal' not in c.__dict__


@pytest.mark.parametrize('angular', [[.1, -.2, .3], [1e-8, 0., 0.]])
def test_native_rotation_and_reset(controller, angular):
    c = controller
    c.set_goal(np.array([0., 0., 0., *angular]))
    target = c.goal_ori.copy()
    assert not np.array_equal(target, np.eye(3))
    c.set_goal(np.zeros(6))
    np.testing.assert_array_equal(c.goal_ori, target)
    c.reset_goal()
    np.testing.assert_array_equal(c.goal_ori, c.ee_ori_mat)
