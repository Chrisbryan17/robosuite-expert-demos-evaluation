#!/usr/bin/env python3
"""Generate, structurally validate, and physically replay one real Panda Lift demo."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from expert_demos.dataset import validate_dataset
from expert_demos.generate import GenerationConfig, generate_demonstrations
from expert_demos.replay import replay_demo
from expert_demos.robosuite_adapter import RobosuiteLiftAdapter


def version_tuple(value: str) -> tuple[int, ...]:
    result = []
    for piece in value.split("."):
        digits = "".join(char for char in piece if char.isdigit())
        if not digits:
            break
        result.append(int(digits))
    return tuple(result)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/probe-demo.hdf5"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    import mujoco
    import robosuite

    if version_tuple(robosuite.__version__) != (1, 5, 2):
        raise RuntimeError(f"expected robosuite 1.5.2, got {robosuite.__version__}")
    if version_tuple(mujoco.__version__) >= (3, 10):
        raise RuntimeError(
            f"MuJoCo {mujoco.__version__} is incompatible with robosuite 1.5.2; install mujoco<3.10"
        )

    factory = lambda seed: RobosuiteLiftAdapter(seed=seed, renderer=args.render)
    generation = generate_demonstrations(
        factory,
        GenerationConfig(
            num_demos=1,
            max_attempts=10,
            output=args.output,
            seed=args.seed,
            overwrite=True,
        ),
    )
    structure = validate_dataset(args.output)
    replay = replay_demo(args.output, render=args.render)
    report = {
        "robosuite": robosuite.__version__,
        "mujoco": mujoco.__version__,
        "generation": {
            "accepted": generation.accepted,
            "attempts": generation.attempts,
            "rejected": generation.rejected,
        },
        "structure": {
            "valid": structure.valid,
            "demos": structure.num_demos,
            "transitions": structure.num_transitions,
            "errors": list(structure.errors),
        },
        "replay": {
            "valid": replay.valid,
            "steps": replay.steps,
            "max_state_error": replay.max_state_error,
            "final_success": replay.final_success,
        },
    }
    print(json.dumps(report, indent=2))
    return 0 if structure.valid and replay.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
