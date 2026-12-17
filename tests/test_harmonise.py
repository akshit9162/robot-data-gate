import numpy as np
from conftest import make_snapshot

from rdgate.harmonise import harmonise
from rdgate.registry import load_registry

SO100 = load_registry().resolve("so100")


def test_renames_channels_to_registry_joints():
    s = make_snapshot(
        names=[
            "main_shoulder_pan",
            "main_shoulder_lift",
            "main_elbow_flex",
            "main_wrist_flex",
            "main_wrist_roll",
            "main_gripper",
        ]
    )
    h, steps = harmonise(s, SO100)
    assert h.names("action")[0] == "shoulder_pan"
    assert any(t["op"] == "rename" for t in steps)


def test_degrees_become_radians_but_gripper_is_untouched():
    s = make_snapshot(scale=100.0)
    h, steps = harmonise(s, SO100)
    assert np.allclose(h.arrays["action"][:, 0], np.deg2rad(s.arrays["action"][:, 0]))
    assert np.allclose(h.arrays["action"][:, 5], s.arrays["action"][:, 5])
    assert any(t["op"] == "deg_to_rad" for t in steps)


def test_radians_are_left_alone():
    _h, steps = harmonise(make_snapshot(), SO100)
    assert not any(t["op"] == "deg_to_rad" for t in steps)


def test_resample_to_lower_fps():
    s = make_snapshot(fps=30.0, n_frames=91)
    h, steps = harmonise(s, SO100, target_fps=10.0)
    assert h.fps == 10.0
    assert len(h.episodes()) == 2 and len(h.episodes()[0]) == 31
    assert np.allclose(np.diff(h.timestamp[h.episodes()[0]]), 0.1)
    assert np.all(np.diff(h.frame_index[h.episodes()[0]]) == 1)
    assert any(t["op"] == "resample" for t in steps)
