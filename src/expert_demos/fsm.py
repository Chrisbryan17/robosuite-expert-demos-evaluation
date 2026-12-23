from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .planner import LiftPlan, LiftPlanConfig
from .protocols import LiftAdapter


@dataclass(frozen=True)
class ExpertConfig:
    plan: LiftPlanConfig = field(default_factory=LiftPlanConfig)
    position_step_m: float = 0.05
    move_tolerance_m: float = 0.012
    hover_tolerance_m: float = 0.018
    grasp_tolerance_m: float = 0.009
    max_steps_per_move: int = 80
    settle_steps: int = 5
    close_steps: int = 14
    success_hold_steps: int = 10
    max_total_steps: int = 350
    open_gripper: float = -1.0
    close_gripper: float = 1.0
    action_noise_std: float = 0.0
    lateral_jitter_std: float = 0.0015


@dataclass
class EpisodeResult:
    success: bool
    failure_reason: str | None
    actions: np.ndarray
    states: np.ndarray
    next_states: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    phases: list[str]
    success_hold_count: int
    observations: list[dict[str, np.ndarray]]
    next_observations: list[dict[str, np.ndarray]]

    @property
    def num_steps(self) -> int:
        return int(len(self.actions))


def _numeric_observation(observation: Mapping[str, Any]) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for key, value in observation.items():
        arr = np.asarray(value)
        if arr.size and np.issubdtype(arr.dtype, np.number):
            # State demonstrations should not silently balloon by storing RGB frames.
            if arr.ndim >= 2 and ("image" in key.lower() or "depth" in key.lower() or "segmentation" in key.lower()):
                continue
            result[key] = arr.copy()
    return result


def _empty_result(reason: str, action_dim: int = 0, state_dim: int = 0) -> EpisodeResult:
    return EpisodeResult(
        success=False,
        failure_reason=reason,
        actions=np.zeros((0, action_dim), dtype=np.float32),
        states=np.zeros((0, state_dim), dtype=np.float64),
        next_states=np.zeros((0, state_dim), dtype=np.float64),
        rewards=np.zeros(0, dtype=np.float32),
        dones=np.zeros(0, dtype=np.bool_),
        phases=[],
        success_hold_count=0,
        observations=[],
        next_observations=[],
    )


def run_lift_episode(
    env: LiftAdapter,
    config: ExpertConfig | None = None,
    *,
    seed: int | None = None,
) -> EpisodeResult:
    cfg = config or ExpertConfig()
    rng = np.random.default_rng(seed)
    observation = env.reset(seed=seed)
    initial_cube = np.asarray(env.cube_position(observation), dtype=np.float64)
    lateral = rng.normal(0.0, cfg.lateral_jitter_std, size=2) if cfg.lateral_jitter_std else np.zeros(2)
    plan = LiftPlan.from_initial_cube(initial_cube, cfg.plan, lateral_offset=lateral)

    actions: list[np.ndarray] = []
    states: list[np.ndarray] = []
    next_states: list[np.ndarray] = []
    rewards: list[float] = []
    dones: list[bool] = []
    phases: list[str] = []
    observations: list[dict[str, np.ndarray]] = []
    next_observations: list[dict[str, np.ndarray]] = []
    success_hold_count = 0

    def result(success: bool, reason: str | None) -> EpisodeResult:
        action_width = actions[0].size if actions else 0
        state_width = states[0].size if states else 0
        return EpisodeResult(
            success=success,
            failure_reason=reason,
            actions=np.stack(actions).astype(np.float32) if actions else np.zeros((0, action_width), dtype=np.float32),
            states=np.stack(states).astype(np.float64) if states else np.zeros((0, state_width), dtype=np.float64),
            next_states=np.stack(next_states).astype(np.float64) if next_states else np.zeros((0, state_width), dtype=np.float64),
            rewards=np.asarray(rewards, dtype=np.float32),
            dones=np.asarray(dones, dtype=np.bool_),
            phases=list(phases),
            success_hold_count=success_hold_count,
            observations=observations,
            next_observations=next_observations,
        )

    def take_step(target: np.ndarray, gripper: float, phase: str) -> None:
        nonlocal observation
        current = np.asarray(env.eef_position(observation), dtype=np.float64)
        normalized = (target - current) / cfg.position_step_m
        if cfg.action_noise_std:
            normalized += rng.normal(0.0, cfg.action_noise_std, size=3)
        normalized = np.clip(normalized, -1.0, 1.0)
        action = np.asarray(env.action(normalized, gripper), dtype=np.float32)

        pre_state = np.asarray(env.state(), dtype=np.float64).ravel().copy()
        pre_obs = _numeric_observation(observation)
        new_observation, reward, done, _info = env.step(action)
        post_state = np.asarray(env.state(), dtype=np.float64).ravel().copy()

        actions.append(action.copy())
        states.append(pre_state)
        next_states.append(post_state)
        rewards.append(float(reward))
        dones.append(bool(done))
        phases.append(phase)
        observations.append(pre_obs)
        next_observations.append(_numeric_observation(new_observation))
        observation = new_observation

    def move(phase: str, target: np.ndarray, gripper: float, tolerance: float) -> bool:
        for _ in range(cfg.max_steps_per_move):
            if len(actions) >= cfg.max_total_steps:
                return False
            take_step(target, gripper, phase)
            if np.linalg.norm(np.asarray(env.eef_position(observation)) - target) <= tolerance:
                return True
        return False

    # Settle while already moving toward a safe hover point.
    for _ in range(cfg.settle_steps):
        if len(actions) >= cfg.max_total_steps:
            return result(False, "timeout:settle")
        take_step(plan.hover, cfg.open_gripper, "settle")

    phases_to_move = (
        ("hover", plan.hover, cfg.open_gripper, cfg.hover_tolerance_m),
        ("pregrasp", plan.pregrasp, cfg.open_gripper, cfg.move_tolerance_m),
        ("grasp", plan.grasp, cfg.open_gripper, cfg.grasp_tolerance_m),
    )
    for phase, target, gripper, tolerance in phases_to_move:
        if not move(phase, target, gripper, tolerance):
            return result(False, f"timeout:{phase}")

    for _ in range(cfg.close_steps):
        if len(actions) >= cfg.max_total_steps:
            return result(False, "timeout:close")
        take_step(plan.grasp, cfg.close_gripper, "close")

    if not move("lift", plan.lift, cfg.close_gripper, cfg.move_tolerance_m * 2.0):
        return result(False, "timeout:lift")

    # Success must remain latched for consecutive timesteps. This rejects unstable slips.
    while len(actions) < cfg.max_total_steps:
        take_step(plan.lift, cfg.close_gripper, "hold")
        if env.success():
            success_hold_count += 1
            if success_hold_count >= cfg.success_hold_steps:
                return result(True, None)
        else:
            success_hold_count = 0

    return result(False, "timeout:success_hold")
