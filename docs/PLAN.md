# robot-data-gate plan (2026-12-17)

Goal: check robot datasets from different sources against one registry of robot types, convert them to one
schema, and gate dataset releases on the results. Targets the Miko Robotics Systems JD (data pipelines,
embodiment registry, frames/units/timestamps/rates, quality metrics, snapshot validation, release framework).

Not this: single-dataset packaging checks (covered by lerobot PR #2936/#5054 and lerobot-quality-gates).
This tool compares datasets with each other and with what the robot is known to be.

## Parts
1. `registry` — `embodiments.toml`: canonical robot id, aliases, joint names, DOF, joint units, action space
   (joint_pos / ee_abs / ee_delta), rotation convention, gripper range, nominal fps.
2. `source` — read `meta/info.json` and a bounded sample of data parquet from the Hub or a local folder.
3. `checks` — each returns `Finding(code, severity, feature, message, evidence)`:
   robot type resolves; names present; dims match registry; units (degrees vs radians by range);
   timestamps (monotonic, dt vs 1/fps, jitter, gaps, duplicates, frame_index continuity);
   NaN/Inf; dead episodes; constant or saturated channels; quaternion norm; Euler wrap jumps;
   action->state lag by cross-correlation (frames and ms).
4. `harmonise` — rename to canonical joints, convert units, resample to a target fps; record every transform.
5. `release` — snapshot manifest (dataset revision, file hashes, findings, tool version); fail on high
   severity; diff two manifests.
6. `cli` — `rdgate check`, `rdgate sweep`, `rdgate release`, `rdgate diff`.
7. Field sweep over ~15 public LeRobot datasets -> `results/sweep.md`; real findings become upstream issues
   (drafted, posted only with approval).

## Rules
TDD with synthetic frames; ruff, ruff format, mypy, pytest in CI; commits as akshit9162, no attribution.
