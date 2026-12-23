# MuJoCo / robosuite expert demonstrations

A source-available evaluation of a staged Franka Panda Lift demonstration generator: fixed world-frame waypoints, coordinate conversion into the controller frame, success filtering, HDF5 persistence/resume, and deterministic state replay. For simulation only; not deployment on a physical robot.

## Evidence

This is a bounded recovery of the original July 2026 source bundle and the exact adapter patch and diagnostic scripts used by the historical real-physics probe. The source archive SHA-256 and each source byte hash are in source-manifest.json. Historical [GitHub Actions run](https://github.com/Chrisbryan17/hello-world/actions/runs/30217767944) at the exact recorded snapshot has provider-reported success; the historical report recorded 25 accepted lifts, 1,453 transitions, and three zero-divergence replays. Those numerical results are historical, not freshly reproduced.

On 2026-12-23, 11 original CPU-side tests passed using Python 3.13; 11 also passed with Python -O under pytest assertion rewriting. The local reproduction exercised synthetic adapter, planner, state machine, dataset and resume logic, not real MuJoCo physics. No current physics runtime or hardware claim is made. The historical physics workflow pinned robosuite 1.5.2 and MuJoCo 3.3.7.

## Evaluate

Install the declared dependencies in an isolated environment. To run the original tests: set PYTHONPATH=src (or install the package), then run python -m pytest tests. The real-physics probe is scripts/integration_probe.py; see its arguments. The historical scale/replay diagnostics retain their original relative output paths, intended for the original project-parent layout. They are provided as provenance, not a newly verified standalone workflow.

The package metadata retains the original v0.1.0 value; the recovered adapter patch was used in the subsequent v0.1.1 historical verification. This release does not include any generated trajectories, datasets, renderer assets, unrelated source, or original repository history.

Source available for noncommercial evaluation only under LICENSE and NOTICE.md; no OSI open-source claim.
