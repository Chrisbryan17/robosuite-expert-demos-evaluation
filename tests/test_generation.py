from pathlib import Path

from expert_demos.dataset import validate_dataset
from expert_demos.generate import GenerationConfig, generate_demonstrations
from expert_demos.testing import FakeLiftFactory


def test_end_to_end_generation_retries_failures_and_writes_requested_successes(tmp_path: Path):
    output = tmp_path / "demo.hdf5"
    factory = FakeLiftFactory(outcomes=[False, True, False, True, True])
    summary = generate_demonstrations(
        factory,
        GenerationConfig(
            num_demos=3,
            max_attempts=5,
            output=output,
            seed=100,
            overwrite=True,
        ),
    )

    assert summary.accepted == 3
    assert summary.attempts == 5
    assert summary.rejected == 2
    report = validate_dataset(output)
    assert report.valid, report.errors
    assert report.num_demos == 3


def test_resume_appends_to_existing_dataset_until_total_target(tmp_path: Path):
    output = tmp_path / "demo.hdf5"
    first = generate_demonstrations(
        FakeLiftFactory(outcomes=[True, True]),
        GenerationConfig(num_demos=2, max_attempts=2, output=output, seed=50, overwrite=True),
    )
    assert first.accepted == 2

    resumed = generate_demonstrations(
        FakeLiftFactory(outcomes=[True]),
        GenerationConfig(num_demos=3, max_attempts=1, output=output, seed=100, resume=True),
    )
    assert resumed.accepted == 3
    report = validate_dataset(output)
    assert report.valid
    assert report.num_demos == 3
