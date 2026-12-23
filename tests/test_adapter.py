import numpy as np

from expert_demos.robosuite_adapter import build_action_vector


class FakeRobot:
    def __init__(self):
        self.received = None

    def create_action_vector(self, action_dict):
        self.received = action_dict
        return np.concatenate([action_dict["right"], action_dict["right_gripper"]])


def test_build_action_vector_uses_current_composite_controller_contract():
    robot = FakeRobot()
    action = build_action_vector(
        robot=robot,
        arm="right",
        delta_position=np.array([0.1, -0.2, 0.3]),
        delta_rotation=np.zeros(3),
        gripper=-1.0,
        gripper_dof=1,
    )

    assert set(robot.received) == {"right", "right_gripper"}
    np.testing.assert_allclose(robot.received["right"], [0.1, -0.2, 0.3, 0, 0, 0])
    np.testing.assert_allclose(robot.received["right_gripper"], [-1.0])
    np.testing.assert_allclose(action, [0.1, -0.2, 0.3, 0, 0, 0, -1.0])

from expert_demos.robosuite_adapter import world_delta_to_base


def test_world_delta_is_rotated_into_controller_base_frame():
    # Base x axis points along world y (90 degree yaw).
    base_to_world = np.array([
        [0.0, -1.0, 0.0],
        [1.0,  0.0, 0.0],
        [0.0,  0.0, 1.0],
    ])
    world_delta = np.array([0.0, 1.0, 0.0])
    np.testing.assert_allclose(world_delta_to_base(world_delta, base_to_world), [1.0, 0.0, 0.0], atol=1e-8)
