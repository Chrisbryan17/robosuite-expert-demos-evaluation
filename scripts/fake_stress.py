#!/usr/bin/env python3
"""Dependency-free stress test of FSM -> rejection filter -> HDF5 -> validator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from expert_demos.dataset import validate_dataset
from expert_demos.generate import GenerationConfig, generate_demonstrations
from expert_demos.testing import FakeLiftAdapter


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-demos", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("artifacts/fake-1000.hdf5"))
    args = parser.parse_args()

    summary = generate_demonstrations(
        lambda seed: FakeLiftAdapter(forced_outcome=True),
        GenerationConfig(
            num_demos=args.num_demos,
            max_attempts=args.num_demos,
            output=args.output,
            seed=1234,
            overwrite=True,
        ),
    )
    report = validate_dataset(args.output)
    print(json.dumps({
        "accepted": summary.accepted,
        "attempts": summary.attempts,
        "rejected": summary.rejected,
        "valid": report.valid,
        "demos": report.num_demos,
        "transitions": report.num_transitions,
        "errors": list(report.errors),
    }, indent=2))
    return 0 if report.valid and report.num_demos == args.num_demos else 1


if __name__ == "__main__":
    raise SystemExit(main())
