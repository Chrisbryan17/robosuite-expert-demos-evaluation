from expert_demos.fsm import ExpertConfig, run_lift_episode
from expert_demos.testing import FakeLiftAdapter


def test_unreachable_hover_times_out_and_is_rejected():
    env = FakeLiftAdapter(frozen_eef=True)
    result = run_lift_episode(env, ExpertConfig(max_steps_per_move=4, settle_steps=0))
    assert result.success is False
    assert result.failure_reason == "timeout:hover"
    assert result.num_steps == 4


def test_success_requires_consecutive_hold_steps():
    env = FakeLiftAdapter(success_after_step=12)
    cfg = ExpertConfig(success_hold_steps=5, max_steps_per_move=80, settle_steps=0)
    result = run_lift_episode(env, cfg)
    assert result.success is True
    assert result.success_hold_count >= 5
    assert len(result.actions) == len(result.states)


def test_each_recorded_state_is_pre_action_state():
    env = FakeLiftAdapter(success_after_step=8)
    result = run_lift_episode(env, ExpertConfig(success_hold_steps=2, settle_steps=0))
    assert result.success
    assert result.states[0][0] == 0.0
    assert result.next_states[0][0] == 1.0
    assert result.states[1][0] == 1.0
