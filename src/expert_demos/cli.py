from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import validate_dataset
from .fsm import ExpertConfig, LiftPlanConfig
from .generate import GenerationConfig, generate_demonstrations
from .robosuite_adapter import RobosuiteLiftAdapter


def generate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate successful scripted Panda Lift demonstrations")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-demos", type=int, default=1000)
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--robot", default="Panda")
    parser.add_argument("--controller", default="BASIC")
    parser.add_argument("--horizon", type=int, default=350)
    parser.add_argument("--render", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true")
    mode.add_argument("--resume", action="store_true", help="append until --num-demos total is reached")
    parser.add_argument("--action-noise", type=float, default=0.0)
    parser.add_argument("--lateral-jitter", type=float, default=0.0015)
    args = parser.parse_args(argv)

    expert = ExpertConfig(
        action_noise_std=args.action_noise,
        lateral_jitter_std=args.lateral_jitter,
        max_total_steps=args.horizon,
        plan=LiftPlanConfig(),
    )

    def factory(seed: int):
        return RobosuiteLiftAdapter(
            robot=args.robot,
            controller=args.controller,
            seed=seed,
            horizon=args.horizon,
            renderer=args.render,
        )

    def progress(accepted: int, attempts: int, reason: str | None) -> None:
        status = "accepted" if reason is None else f"rejected:{reason}"
        print(f"[{attempts}] {status} | accepted={accepted}/{args.num_demos}", flush=True)

    summary = generate_demonstrations(
        factory,
        GenerationConfig(
            num_demos=args.num_demos,
            max_attempts=args.max_attempts,
            output=args.output,
            seed=args.seed,
            overwrite=args.overwrite,
            resume=args.resume,
            expert=expert,
        ),
        progress=progress,
    )
    print(json.dumps({
        "output": str(summary.output),
        "accepted": summary.accepted,
        "attempts": summary.attempts,
        "rejected": summary.rejected,
        "rejection_reasons": summary.rejection_reasons,
    }, indent=2))
    return 0


def validate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a robosuite demonstration HDF5 dataset")
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args(argv)
    report = validate_dataset(args.dataset)
    print(json.dumps({
        "valid": report.valid,
        "num_demos": report.num_demos,
        "num_transitions": report.num_transitions,
        "errors": list(report.errors),
    }, indent=2))
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(generate_main())
