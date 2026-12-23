import numpy as np

from expert_demos.planner import LiftPlan, LiftPlanConfig


def test_lift_target_is_fixed_in_world_space_after_object_moves():
    cfg = LiftPlanConfig(hover_height=0.12, grasp_offset_z=0.002, lift_delta_z=0.16)
    initial_cube = np.array([0.02, -0.01, 0.832])
    plan = LiftPlan.from_initial_cube(initial_cube, cfg, lateral_offset=np.array([0.001, -0.001]))

    expected = np.array([0.021, -0.011, 0.992])
    np.testing.assert_allclose(plan.lift, expected)

    moved_cube = initial_cube + np.array([0.0, 0.0, 0.08])
    # Moving the object must not move the goal; otherwise the expert chases it forever.
    np.testing.assert_allclose(plan.target_for("lift", moved_cube), expected)


def test_grasp_lateral_offset_is_bounded_by_cube_safe_margin():
    cfg = LiftPlanConfig(max_lateral_jitter=0.003)
    plan = LiftPlan.from_initial_cube(
        np.array([0.0, 0.0, 0.832]),
        cfg,
        lateral_offset=np.array([0.02, -0.02]),
    )
    np.testing.assert_allclose(plan.lateral_offset, np.array([0.003, -0.003]))
