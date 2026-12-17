# robot-data-gate

[![CI](https://github.com/akshit9162/robot-data-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/akshit9162/robot-data-gate/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Checks robot datasets from different sources against one registry of robot types, converts them to one
schema, and blocks a dataset release when a check fails.

Other LeRobot dataset checkers look at one dataset at a time: missing files, timestamp order, episode
quality. This one also asks whether the data matches what the robot is known to be, and whether two datasets
of the same robot agree with each other on units, frame rate, channel layout and timing.

It reads `meta/info.json` and the numeric columns of a LeRobot dataset (v2.x or v3), either from a local
folder or straight from the Hugging Face Hub over HTTP range requests, so images are never downloaded.

## What it checks

| check | finds |
|---|---|
| robot type | `robot_type` missing, or not in the registry (`Franka`, `panda` and `fr3` all resolve to one robot) |
| names and widths | vectors with no channel names, name count different from the data, width the robot can't have |
| units | joint angles in degrees on a robot whose datasets use radians, or the reverse (inferred from range) |
| timestamps | intervals that go backwards, gaps over 1.5 frames, a median interval that disagrees with `fps`, `frame_index` jumps |
| values | NaN or inf |
| dead episodes | episodes whose actions never change |
| rotations | channels named as a quaternion that aren't unit length (and a hint when they look like axis-angle), Euler angles that wrap by more than π between frames |
| lag | how many frames the measured state trails the commanded action, by cross-correlation, in frames and ms |

Every finding has a code, a severity (`high`, `medium`, `low`, `info`), the feature it's about and the evidence.

## Use

```bash
uv sync
uv run rdgate check lerobot/svla_so100_pickplace           # Hub id or local folder
uv run rdgate sweep results/datasets.txt --out results     # many datasets + cross-dataset comparison
uv run rdgate release ./my_dataset --version 1.2.0 --harmonise --out manifest.json   # exit 1 if the gate fails
uv run rdgate diff manifest-1.1.0.json manifest-1.2.0.json # changed files, new and resolved findings
```

`release` writes a manifest: the dataset revision, every data file with its size and SHA-256, the findings,
the gate result and, with `--harmonise`, each conversion step (channel renames, degrees to radians,
resampling) needed to bring the dataset to the registry's schema. `diff` compares two manifests, so a dataset
update shows which files changed and which findings appeared or went away.

The robot registry is `src/rdgate/embodiments.toml`: aliases, joint names, allowed widths, joint units and
nominal frame rate for SO-100, SO-101, Koch, ALOHA, Franka Panda, MetaWorld's Sawyer and WidowX.

## Found on public datasets

**LIBERO state labels.** Five `lerobot/*` LIBERO datasets name the 8-value `observation.state` as
`x, y, z, rx, ry, rz, rw, gripper`: position, quaternion, gripper. The quaternion check fired with a median
norm of 3.12, where a quaternion has norm 1. LeRobot's own LIBERO integration
(`src/lerobot/sim/integrations/libero.py`) builds this state from position, axis-angle and the two finger
positions, and channels 6 and 7 mirror each other as two fingers would. Across 19 LIBERO copies on the Hub the
same 8 numbers carry 6 different labelings. This had been reported once (huggingface/lerobot#940) and closed
without a fix.

**Lag between command and state.** `lerobot/svla_so100_pickplace`: 3 frames (100 ms at 30 fps), the same
latency [so100-sysid](https://github.com/akshit9162/so100-sysid) identified from those logs with a MuJoCo
model. `lerobot/droid_1.0.1`: 3 frames (200 ms at 15 fps).

**Not every finding is a bug.** 6 of 1,074 sampled DROID episodes have actions that never change. They are
all short, have no instruction and are marked `is_episode_successful = False`. DROID 1.0.1 ships failed
episodes on purpose, so the fix is to filter on that column, not to change the dataset.

## Sweep of 20 public datasets

`rdgate sweep results/datasets.txt` over 20 datasets: SO-100 and SO-101 (official and community), Koch,
simulated ALOHA, LIBERO from four publishers, DROID, Bridge from two publishers, MetaWorld and xArm. Full table
and findings: [results/sweep.md](results/sweep.md).

Same robot, different datasets:

- Five Franka datasets use three `robot_type` spellings (`Franka`, `franka`, `panda`), three frame rates
  (10, 15, 20 fps) and two action widths (7 for end-effector deltas, 8 for DROID's joint targets).
- `lerobot/svla_so101_pickplace` records an SO-101 as `so100_follower`.
- Lag from command to measured state: 100 ms on all four real SO-100 datasets, 100-133 ms on the two real
  SO-101 datasets, 33 ms on the simulated `so101_sim_blue_cube`, 20-40 ms on simulated ALOHA. The simulated
  SO-101 lags a quarter to a third as much as the real ones.

Problems in single datasets:

- `lerobot/libero` and `HuggingFaceVLA/libero` name the 8-value state and the 7-value action with a single
  name each (`["state"]`, `["actions"]`).
- `lerobot/svla_so100_stacking`, one of the datasets SmolVLA was fine-tuned on: 5 of 56 episodes (618 of
  22,956 frames) have a commanded action that never changes, including a full-length one (episode 39, 434
  frames). This matches an existing report on the dataset's discussion page, which lists the same episodes.
- `lerobot/metaworld_mt50`: the 4-value state has no names.
- `physical-intelligence/libero` uses `state` and `actions` instead of LeRobot's `observation.state` and
  `action`. The sweep now says so; the first sweep passed it silently because no check ran.

The first sweep also had false alarms that changed the tool: a WidowX state width of 8 (Bridge declares a
`pad` channel), and a 600 ms "lag" on Bridge, where the action is a per-step end-effector change rather than a
target, so lag is only measured now when the action tracks the state.

## Limits

- Unit inference works from value ranges. Degrees and LeRobot's -100..100 range normalisation look the same,
  so the check can tell radians from either but not the two apart.
- The rotation checks trust channel names to find the rotation channels. If a rotation is named
  `state_3..state_5`, nothing checks it.
- Euler angles and robosuite's axis-angle (whose length runs up to 2π) overlap in range, so a dataset that labels
  axis-angle as `roll, pitch, yaw` passes.
- Checks read a sample, not the whole dataset: whole parquet row groups in file order until `--max-frames` is reached, so the sample can be larger than asked.

## Layout

```
src/rdgate/registry.py, embodiments.toml   robot registry
src/rdgate/source.py                       local and Hub loaders (numeric columns only)
src/rdgate/checks.py                       the checks
src/rdgate/harmonise.py                    conversion to the registry schema, with a step log
src/rdgate/release.py                      manifest, gate, diff
src/rdgate/cli.py                          rdgate check | sweep | release | diff
results/datasets.txt                       the 20 public datasets in the sweep
```
