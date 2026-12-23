import json
from pathlib import Path

import h5py
import numpy as np

from expert_demos.dataset import DemonstrationWriter, validate_dataset
from expert_demos.fsm import EpisodeResult


def successful_episode():
    return EpisodeResult(
        success=True,
        failure_reason=None,
        actions=np.zeros((3, 7), dtype=np.float32),
        states=np.arange(6, dtype=np.float64).reshape(3, 2),
        next_states=np.arange(2, 8, dtype=np.float64).reshape(3, 2),
        rewards=np.array([0.0, 0.1, 1.0], dtype=np.float32),
        dones=np.array([False, False, False]),
        phases=["hover", "grasp", "hold"],
        success_hold_count=2,
        observations=[{"cube_pos": np.ones(3, dtype=np.float32)} for _ in range(3)],
        next_observations=[{"cube_pos": np.ones(3, dtype=np.float32) * 2} for _ in range(3)],
    )


def test_writer_emits_official_robosuite_playback_fields(tmp_path: Path):
    output = tmp_path / "demo.hdf5"
    env_info = {"env_name": "Lift", "robots": ["Panda"], "controller_configs": {"type": "BASIC"}}
    with DemonstrationWriter(
        output,
        env_name="Lift",
        env_info=env_info,
        repository_version="1.5.2",
        overwrite=True,
    ) as writer:
        writer.append(successful_episode(), model_xml="<mujoco/>", episode_seed=17)

    with h5py.File(output, "r") as f:
        data = f["data"]
        assert data.attrs["repository_version"] == "1.5.2"
        assert json.loads(data.attrs["env_info"])["env_name"] == "Lift"
        demo = data["demo_1"]
        assert demo.attrs["model_file"] == "<mujoco/>"
        assert demo["states"].shape == demo["actions"].shape[:1] + (2,)
        assert demo["actions"].shape == (3, 7)
        assert "obs" in demo and "next_obs" in demo

    report = validate_dataset(output)
    assert report.valid, report.errors
    assert report.num_demos == 1
    assert report.num_transitions == 3


def test_writer_refuses_unsuccessful_episode(tmp_path: Path):
    episode = successful_episode()
    episode.success = False
    output = tmp_path / "demo.hdf5"
    with DemonstrationWriter(
        output,
        env_name="Lift",
        env_info={"env_name": "Lift"},
        repository_version="1.5.2",
        overwrite=True,
    ) as writer:
        try:
            writer.append(episode, model_xml="<mujoco/>", episode_seed=1)
        except ValueError as exc:
            assert "successful" in str(exc).lower()
        else:
            raise AssertionError("unsuccessful episode was written")
