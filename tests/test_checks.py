import numpy as np
from conftest import make_snapshot

from rdgate.checks import (
    check_dead_episodes,
    check_euler_wraps,
    check_lag,
    check_names_and_dims,
    check_non_finite,
    check_quaternions,
    check_robot_type,
    check_timestamps,
    check_units,
    estimate_lag,
    infer_angle_units,
    run_all,
)
from rdgate.registry import load_registry

REG = load_registry()


def codes(findings):
    return {f.code for f in findings}


def test_clean_synthetic_dataset_has_no_high_findings(snap):
    assert not [f for f in run_all(snap, REG) if f.severity == "high"]


def test_unknown_robot_type_is_flagged():
    assert "robot_type.unknown" in codes(check_robot_type(make_snapshot(robot_type="hovercraft"), REG))


def test_missing_names_are_flagged(snap):
    snap.info["features"]["observation.state"]["names"] = None
    assert "names.missing" in codes(check_names_and_dims(snap, REG))


def test_dimension_mismatch_against_registry_is_high():
    s = make_snapshot(names=["a", "b", "c"])
    f = [x for x in check_names_and_dims(s, REG) if x.code == "dims.mismatch"]
    assert f and f[0].severity == "high"


def test_infer_angle_units():
    assert infer_angle_units(np.array([[-3.0, 1.0], [2.9, -1.2]])) == "rad"
    assert infer_angle_units(np.array([[-120.0, 45.0], [90.0, 10.0]])) == "deg"
    assert infer_angle_units(np.array([[5000.0]])) == "unknown"


def test_degrees_on_a_radian_robot_are_flagged():
    joints = [f"joint_{i}" for i in range(7)] + ["gripper"]
    s = make_snapshot(robot_type="Franka", names=joints, scale=150.0)  # DROID-style joints: rad only
    assert "units.mismatch" in codes(check_units(s, REG))


def test_degrees_allowed_when_registry_lists_them():
    s = make_snapshot(robot_type="so100", scale=150.0)  # so100 registry allows deg
    assert "units.mismatch" not in codes(check_units(s, REG))


def test_timestamps_clean_when_dt_matches_fps(snap):
    assert not check_timestamps(snap)


def test_fps_mismatch_gap_and_nonmonotonic_are_found():
    dt = np.full(89, 1 / 30)
    dt[10] = 0.5  # gap
    dt[20] = -0.01  # goes backwards
    s = make_snapshot(dt_override=dt)
    c = codes(check_timestamps(s))
    assert {"timestamps.gap", "timestamps.non_monotonic"} <= c
    s2 = make_snapshot(dt_override=np.full(89, 1 / 15))
    assert "timestamps.fps_mismatch" in codes(check_timestamps(s2))


def test_frame_index_jump_is_found(snap):
    snap.frame_index[5] = 99
    assert "frame_index.discontinuous" in codes(check_timestamps(snap))


def test_non_finite_values_are_high(snap):
    snap.arrays["action"][3, 1] = np.nan
    f = check_non_finite(snap)
    assert f and f[0].severity == "high"


def test_dead_episode_is_found(snap):
    snap.arrays["action"][snap.episode_index == 1] = 0.25
    assert "episode.dead" in codes(check_dead_episodes(snap))


def test_estimate_lag_recovers_shift():
    s = make_snapshot(lag=3)
    assert estimate_lag(s.arrays["action"], s.arrays["observation.state"], s.episode_index) == 3


def test_lag_check_reports_frames_and_ms():
    f = check_lag(make_snapshot(lag=3))
    assert f and f[0].code == "lag.action_to_state" and f[0].evidence["frames"] == 3
    assert abs(f[0].evidence["ms"] - 100.0) < 1e-6


def test_bad_quaternion_norm_is_high():
    s = make_snapshot(robot_type="panda", names=["x", "y", "z", "rx", "ry", "rz", "rw", "gripper"])
    assert "rotation.quat_norm" in codes(check_quaternions(s))


def test_euler_wrap_jump_is_found():
    s = make_snapshot(robot_type="panda", names=["x", "y", "z", "roll", "pitch", "yaw", "gripper"])
    s.arrays["action"][40, 5] = 3.1
    s.arrays["action"][41, 5] = -3.1
    assert "rotation.euler_wrap" in codes(check_euler_wraps(s))


def test_mislabelled_axis_angle_is_named_in_evidence():
    s = make_snapshot(robot_type="panda", names=["x", "y", "z", "rx", "ry", "rz", "rw", "gripper"])
    a = s.arrays["observation.state"]
    a[:, 3:6] = [3.0, 0.5, 0.1]  # axis-angle near pi, as LIBERO stores it
    a[:, 6] = 0.03  # a gripper finger, not w
    f = next(x for x in check_quaternions(s) if x.feature == "observation.state")
    assert f.evidence["looks_like_axis_angle"] is True


def test_robosuite_axis_angle_beyond_pi_still_counts_as_axis_angle():
    # robosuite's quat2axisangle does not flip w to >= 0, so LIBERO rotation vectors reach up to 2*pi
    s = make_snapshot(robot_type="panda", names=["x", "y", "z", "rx", "ry", "rz", "rw", "gripper"])
    a = s.arrays["observation.state"]
    a[:, 3:6] = [4.0, 1.0, 0.2]  # |v| ~ 4.13 > pi
    a[:, 6] = 0.03
    f = next(x for x in check_quaternions(s) if x.feature == "observation.state")
    assert f.evidence["looks_like_axis_angle"] is True


def test_dataset_without_standard_vector_features_is_flagged():
    from rdgate.checks import check_standard_features

    s = make_snapshot()
    s.arrays = {"state": s.arrays["observation.state"], "actions": s.arrays["action"]}
    f = check_standard_features(s)
    assert f and f[0].code == "features.nonstandard" and f[0].evidence["found"] == ["actions", "state"]
    assert not check_standard_features(make_snapshot())


def test_lag_is_skipped_when_actions_are_deltas_not_targets():
    s = make_snapshot(lag=3)
    a = s.arrays["observation.state"]
    s.arrays["action"] = np.vstack([np.diff(a, axis=0), a[-1:] * 0])  # per-step change, same names
    assert check_lag(s) == []


def test_bimanual_joint_prefixes_are_recognised_for_units():
    names = [
        f"{side}_{j}"
        for side in ("left", "right")
        for j in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper")
    ]
    s = make_snapshot(robot_type="aloha", names=names)
    assert any(f.code == "units.inferred" for f in check_units(s, REG))
