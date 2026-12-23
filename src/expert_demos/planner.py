from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LiftPlanConfig:
    hover_height: float = 0.12
    pregrasp_height: float = 0.045
    grasp_offset_z: float = 0.002
    lift_delta_z: float = 0.16
    max_lateral_jitter: float = 0.003


@dataclass(frozen=True)
class LiftPlan:
    initial_cube: np.ndarray
    lateral_offset: np.ndarray
    hover: np.ndarray
    pregrasp: np.ndarray
    grasp: np.ndarray
    lift: np.ndarray

    @classmethod
    def from_initial_cube(
        cls,
        initial_cube: np.ndarray,
        config: LiftPlanConfig,
        lateral_offset: np.ndarray | None = None,
    ) -> "LiftPlan":
        cube = np.asarray(initial_cube, dtype=np.float64).reshape(3).copy()
        raw_offset = np.zeros(2, dtype=np.float64) if lateral_offset is None else np.asarray(lateral_offset, dtype=np.float64).reshape(2)
        offset = np.clip(raw_offset, -config.max_lateral_jitter, config.max_lateral_jitter)
        xy = cube[:2] + offset

        hover = np.array([xy[0], xy[1], cube[2] + config.hover_height], dtype=np.float64)
        pregrasp = np.array([xy[0], xy[1], cube[2] + config.pregrasp_height], dtype=np.float64)
        grasp = np.array([xy[0], xy[1], cube[2] + config.grasp_offset_z], dtype=np.float64)
        # Critical: this is fixed in world space from the initial object pose.
        # Recomputing it from the current cube position makes the target rise with the cube.
        lift = np.array([xy[0], xy[1], cube[2] + config.lift_delta_z], dtype=np.float64)
        return cls(cube, offset.copy(), hover, pregrasp, grasp, lift)

    def target_for(self, phase: str, current_cube: np.ndarray | None = None) -> np.ndarray:
        del current_cube  # Targets are intentionally fixed for the complete episode.
        try:
            return np.asarray(getattr(self, phase), dtype=np.float64).copy()
        except AttributeError as exc:
            raise KeyError(f"unknown lift phase: {phase}") from exc
