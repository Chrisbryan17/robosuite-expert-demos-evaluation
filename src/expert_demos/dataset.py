from __future__ import annotations

import datetime as dt
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np

from .fsm import EpisodeResult


GENERATOR_VERSION = "0.1.0"


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    num_demos: int
    num_transitions: int
    errors: tuple[str, ...]


def _write_obs_group(parent: h5py.Group, name: str, observations: list[dict[str, np.ndarray]]) -> None:
    group = parent.create_group(name)
    if not observations:
        return
    common_keys = set(observations[0])
    for obs in observations[1:]:
        common_keys.intersection_update(obs)
    for key in sorted(common_keys):
        try:
            values = np.stack([np.asarray(obs[key]) for obs in observations])
        except (ValueError, TypeError):
            continue
        group.create_dataset(key, data=values, compression="gzip", compression_opts=2, shuffle=True)


class DemonstrationWriter:
    """Atomic writer for successful robosuite-compatible demonstrations."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        env_name: str,
        env_info: Mapping[str, Any],
        repository_version: str,
        overwrite: bool = False,
        resume: bool = False,
        generator_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and resume:
            raise ValueError("overwrite and resume are mutually exclusive")

        expected_env_info = json.dumps(dict(env_info), sort_keys=True)
        self._uses_temp = not resume
        if resume and self.path.exists():
            self.temp_path = self.path
            self.file = h5py.File(self.path, "r+")
            if "data" not in self.file:
                self.file.close()
                raise ValueError("cannot resume: existing file has no /data group")
            self.data = self.file["data"]
            if str(self.data.attrs.get("env", "")) != str(env_name):
                self.file.close()
                raise ValueError("cannot resume: environment name differs")
            if str(self.data.attrs.get("env_info", "")) != expected_env_info:
                self.file.close()
                raise ValueError("cannot resume: env_info differs")
            names = [name for name in self.data.keys() if name.startswith("demo_")]
            self._count = max((int(name.split("_")[-1]) for name in names), default=0)
            self.data.attrs["total"] = len(names)
        else:
            if self.path.exists() and not overwrite and not resume:
                raise FileExistsError(f"dataset exists: {self.path}; pass overwrite=True or resume=True")
            self.temp_path = self.path if resume else self.path.with_name(f".{self.path.name}.partial-{os.getpid()}")
            if self.temp_path.exists():
                self.temp_path.unlink()
            self.file = h5py.File(self.temp_path, "w")
            self.data = self.file.create_group("data")
            now = dt.datetime.now(dt.timezone.utc)
            self.data.attrs["date"] = now.date().isoformat()
            self.data.attrs["time"] = now.time().isoformat(timespec="seconds")
            self.data.attrs["repository_version"] = str(repository_version)
            self.data.attrs["env"] = str(env_name)
            self.data.attrs["env_info"] = expected_env_info
            self.data.attrs["generator"] = "robosuite-expert-demos"
            self.data.attrs["generator_version"] = GENERATOR_VERSION
            self.data.attrs["generator_config"] = json.dumps(dict(generator_config or {}), sort_keys=True)
            self.data.attrs["total"] = 0
            self._count = 0
        self._closed = False

    @property
    def count(self) -> int:
        return int(self.data.attrs.get("total", self._count))

    def append(self, episode: EpisodeResult, *, model_xml: str, episode_seed: int) -> str:
        if not episode.success:
            raise ValueError("only successful expert episodes may be written")
        n = episode.num_steps
        if n <= 0:
            raise ValueError("successful episode has no transitions")
        if not (len(episode.states) == len(episode.next_states) == len(episode.rewards) == len(episode.dones) == n):
            raise ValueError("episode arrays have inconsistent transition counts")
        if len(episode.phases) != n:
            raise ValueError("phase count does not match action count")

        self._count += 1
        name = f"demo_{self._count}"
        group = self.data.create_group(name)
        group.attrs["model_file"] = str(model_xml)
        group.attrs["num_samples"] = n
        group.attrs["successful"] = True
        group.attrs["episode_seed"] = int(episode_seed)
        group.attrs["success_hold_count"] = int(episode.success_hold_count)

        group.create_dataset("states", data=np.asarray(episode.states, dtype=np.float64), compression="gzip", compression_opts=2, shuffle=True)
        group.create_dataset("next_states", data=np.asarray(episode.next_states, dtype=np.float64), compression="gzip", compression_opts=2, shuffle=True)
        group.create_dataset("actions", data=np.asarray(episode.actions, dtype=np.float32), compression="gzip", compression_opts=2, shuffle=True)
        group.create_dataset("rewards", data=np.asarray(episode.rewards, dtype=np.float32), compression="gzip", compression_opts=2)
        group.create_dataset("dones", data=np.asarray(episode.dones, dtype=np.bool_), compression="gzip", compression_opts=2)
        string_dtype = h5py.string_dtype(encoding="utf-8")
        group.create_dataset("phases", data=np.asarray(episode.phases, dtype=object), dtype=string_dtype, compression="gzip", compression_opts=2)
        _write_obs_group(group, "obs", episode.observations)
        _write_obs_group(group, "next_obs", episode.next_observations)

        self.data.attrs["total"] = self._count
        self.file.flush()
        return name

    def close(self, *, commit: bool = True) -> None:
        if self._closed:
            return
        self.file.flush()
        self.file.close()
        self._closed = True
        if self._uses_temp:
            if commit:
                os.replace(self.temp_path, self.path)
            elif self.temp_path.exists():
                self.temp_path.unlink()

    def __enter__(self) -> "DemonstrationWriter":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close(commit=exc_type is None)


def validate_dataset(path: str | os.PathLike[str]) -> ValidationReport:
    errors: list[str] = []
    num_demos = 0
    transitions = 0
    source = Path(path)
    if not source.exists():
        return ValidationReport(False, 0, 0, (f"file not found: {source}",))

    try:
        with h5py.File(source, "r") as file:
            if "data" not in file:
                return ValidationReport(False, 0, 0, ("missing /data group",))
            data = file["data"]
            for attr in ("date", "time", "repository_version", "env", "env_info"):
                if attr not in data.attrs:
                    errors.append(f"missing /data attribute: {attr}")
            if "env_info" in data.attrs:
                try:
                    json.loads(data.attrs["env_info"])
                except Exception as exc:
                    errors.append(f"invalid env_info JSON: {exc}")

            demos = sorted((name for name in data.keys() if name.startswith("demo_")), key=lambda x: int(x.split("_")[-1]))
            num_demos = len(demos)
            if int(data.attrs.get("total", num_demos)) != num_demos:
                errors.append("/data total attribute does not match demo count")

            for name in demos:
                group = data[name]
                if "model_file" not in group.attrs:
                    errors.append(f"{name}: missing model_file attribute")
                for key in ("states", "actions"):
                    if key not in group:
                        errors.append(f"{name}: missing {key} dataset")
                if "states" not in group or "actions" not in group:
                    continue
                states = group["states"]
                actions = group["actions"]
                if states.ndim != 2:
                    errors.append(f"{name}: states must be rank 2")
                if actions.ndim != 2:
                    errors.append(f"{name}: actions must be rank 2")
                if len(states) != len(actions):
                    errors.append(f"{name}: states/actions length mismatch")
                n = len(actions)
                transitions += n
                for optional in ("next_states", "rewards", "dones", "phases"):
                    if optional in group and len(group[optional]) != n:
                        errors.append(f"{name}: {optional}/actions length mismatch")
                if int(group.attrs.get("num_samples", n)) != n:
                    errors.append(f"{name}: num_samples attribute mismatch")
                if group.attrs.get("successful", True) not in (True, np.bool_(True)):
                    errors.append(f"{name}: contains an unsuccessful demonstration")
    except OSError as exc:
        errors.append(f"cannot open HDF5: {exc}")

    return ValidationReport(not errors and num_demos > 0, num_demos, transitions, tuple(errors))
