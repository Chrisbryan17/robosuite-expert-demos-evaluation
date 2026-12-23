from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class ReplayReport:
    demo: str
    steps: int
    max_state_error: float
    final_success: bool
    valid: bool


def replay_demo(
    dataset: str | Path,
    *,
    demo: str = "demo_1",
    state_tolerance: float = 1e-7,
    render: bool = False,
) -> ReplayReport:
    try:
        import robosuite
    except ImportError as exc:
        raise RuntimeError(
            "robosuite is required for physics replay; install "
            "'robosuite==1.5.2' and 'mujoco>=3.3.0,<3.10'"
        ) from exc

    with h5py.File(dataset, "r") as file:
        data = file["data"]
        env_info = json.loads(data.attrs["env_info"])
        if demo not in data:
            raise KeyError(f"dataset has no demonstration named {demo!r}")
        group = data[demo]
        model_xml = str(group.attrs["model_file"])
        states = np.asarray(group["states"], dtype=np.float64)
        actions = np.asarray(group["actions"], dtype=np.float32)

    env = robosuite.make(
        **env_info,
        has_renderer=render,
        has_offscreen_renderer=False,
        ignore_done=True,
        use_camera_obs=False,
        reward_shaping=True,
        control_freq=20,
        lite_physics=True,
    )
    max_error = 0.0
    try:
        env.reset()
        xml = env.edit_model_xml(model_xml)
        env.reset_from_xml_string(xml)
        env.sim.reset()
        env.sim.set_state_from_flattened(states[0])
        env.sim.forward()

        for index, action in enumerate(actions):
            before = np.asarray(env.sim.get_state().flatten(), dtype=np.float64)
            max_error = max(max_error, float(np.linalg.norm(before - states[index])))
            env.step(action)
            if render:
                env.render()

        final_success = bool(env._check_success())
    finally:
        env.close()

    return ReplayReport(
        demo=demo,
        steps=len(actions),
        max_state_error=max_error,
        final_success=final_success,
        valid=max_error <= state_tolerance and final_success,
    )
