from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Mapping

import numpy as np


class FakeLiftAdapter:
    env_name = "Lift"
    repository_version = "1.5.2-fake"
    env_info = {"env_name": "Lift", "robots": ["Panda"], "controller_configs": {"type": "BASIC"}}

    def __init__(
        self,
        *,
        frozen_eef: bool = False,
        success_after_step: int | None = None,
        forced_outcome: bool | None = None,
    ) -> None:
        self.frozen_eef = frozen_eef
        self.success_after_step = success_after_step
        self.forced_outcome = forced_outcome
        self.closed = False
        self.reset()

    def reset(self, seed: int | None = None) -> Mapping[str, Any]:
        del seed
        self.step_count = 0
        self.eef = np.array([0.0, 0.0, 1.08], dtype=np.float64)
        self.cube = np.array([0.0, 0.0, 0.832], dtype=np.float64)
        self.gripper = -1.0
        self.grasped = False
        return self._obs()

    def _obs(self) -> dict[str, np.ndarray]:
        return {
            "robot0_eef_pos": self.eef.copy(),
            "cube_pos": self.cube.copy(),
            "cube_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        }

    def eef_position(self, observation: Mapping[str, Any]) -> np.ndarray:
        return np.asarray(observation["robot0_eef_pos"], dtype=np.float64)

    def cube_position(self, observation: Mapping[str, Any]) -> np.ndarray:
        return np.asarray(observation["cube_pos"], dtype=np.float64)

    def action(self, delta_position: np.ndarray, gripper: float) -> np.ndarray:
        return np.concatenate([np.asarray(delta_position), np.zeros(3), [gripper]]).astype(np.float32)

    def step(self, action: np.ndarray):
        self.step_count += 1
        previous_eef = self.eef.copy()
        if not self.frozen_eef:
            self.eef = self.eef + np.asarray(action[:3], dtype=np.float64) * 0.05
        self.gripper = float(action[-1])
        distance = np.linalg.norm(self.eef - self.cube)
        if self.gripper > 0.5 and distance < 0.035:
            self.grasped = True
        if self.grasped:
            self.cube = self.cube + (self.eef - previous_eef)
        return self._obs(), float(self.success()), False, {}

    def state(self) -> np.ndarray:
        return np.concatenate([[float(self.step_count)], self.eef, self.cube, [self.gripper]])

    def model_xml(self) -> str:
        return "<mujoco model='fake_lift'/>"

    def success(self) -> bool:
        if self.forced_outcome is False:
            return False
        threshold = self.success_after_step
        if threshold is not None:
            return self.step_count >= threshold
        return bool(self.grasped and self.cube[2] > 0.90)

    def close(self) -> None:
        self.closed = True


class FakeLiftFactory:
    def __init__(self, outcomes: Iterable[bool]) -> None:
        self.outcomes = iter(outcomes)

    def __call__(self, seed: int) -> FakeLiftAdapter:
        del seed
        outcome = next(self.outcomes)
        return FakeLiftAdapter(forced_outcome=outcome, success_after_step=1 if outcome else None)
