from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .dataset import DemonstrationWriter
from .fsm import ExpertConfig, run_lift_episode
from .protocols import LiftAdapter


@dataclass(frozen=True)
class GenerationConfig:
    num_demos: int
    output: Path
    max_attempts: int | None = None
    seed: int = 0
    overwrite: bool = False
    resume: bool = False
    expert: ExpertConfig = field(default_factory=ExpertConfig)


@dataclass(frozen=True)
class GenerationSummary:
    output: Path
    accepted: int
    attempts: int
    rejected: int
    rejection_reasons: dict[str, int]


def generate_demonstrations(
    adapter_factory: Callable[[int], LiftAdapter],
    config: GenerationConfig,
    *,
    progress: Callable[[int, int, str | None], None] | None = None,
) -> GenerationSummary:
    if config.num_demos <= 0:
        raise ValueError("num_demos must be positive")
    if config.overwrite and config.resume:
        raise ValueError("overwrite and resume are mutually exclusive")

    first = adapter_factory(config.seed)
    attempts = 0
    accepted_this_run = 0
    rejection_reasons: dict[str, int] = {}
    first_consumed = False
    try:
        with DemonstrationWriter(
            config.output,
            env_name=first.env_name,
            env_info=first.env_info,
            repository_version=first.repository_version,
            overwrite=config.overwrite,
            resume=config.resume,
            generator_config={
                "target_num_demos": config.num_demos,
                "seed": config.seed,
                "expert": asdict(config.expert),
            },
        ) as writer:
            initial_count = writer.count
            remaining = max(0, config.num_demos - initial_count)
            max_attempts = config.max_attempts or max(remaining * 5, remaining + 50)
            if max_attempts < remaining:
                raise ValueError(
                    f"max_attempts={max_attempts} cannot produce the {remaining} remaining demonstrations"
                )

            while writer.count < config.num_demos and attempts < max_attempts:
                episode_seed = config.seed + attempts
                if not first_consumed:
                    adapter = first
                    first_consumed = True
                else:
                    adapter = adapter_factory(episode_seed)
                attempts += 1
                try:
                    episode = run_lift_episode(adapter, config.expert, seed=episode_seed)
                    if episode.success:
                        writer.append(episode, model_xml=adapter.model_xml(), episode_seed=episode_seed)
                        accepted_this_run += 1
                        reason = None
                    else:
                        reason = episode.failure_reason or "unknown"
                        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
                    if progress is not None:
                        progress(writer.count, attempts, reason)
                finally:
                    adapter.close()

            if writer.count < config.num_demos:
                raise RuntimeError(
                    f"dataset contains only {writer.count}/{config.num_demos} demonstrations after "
                    f"{attempts} new attempts; rejections={rejection_reasons}"
                )
            total_accepted = writer.count
    finally:
        if not first_consumed:
            first.close()

    return GenerationSummary(
        output=Path(config.output),
        accepted=total_accepted,
        attempts=attempts,
        rejected=attempts - accepted_this_run,
        rejection_reasons=rejection_reasons,
    )
