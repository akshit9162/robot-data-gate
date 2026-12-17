import json

from test_source import _write_dataset

from rdgate.cli import cross_dataset, main


def test_release_writes_manifest_and_passes_clean_data(tmp_path):
    _write_dataset(tmp_path / "ds")
    out = tmp_path / "m.json"
    assert main(["release", str(tmp_path / "ds"), "--version", "0.1", "--out", str(out)]) == 0
    m = json.loads(out.read_text())
    assert m["gate"]["passed"] and m["files"]


def test_cross_dataset_flags_unit_and_fps_disagreement():
    base = {"registry": "so100", "action_dim": 6, "robot_type": "so100", "lag_ms": 100}
    rows = [
        {**base, "dataset": "a", "units": "deg", "fps": 30.0},
        {**base, "dataset": "b", "units": "rad", "fps": 15.0},
    ]
    notes = cross_dataset(rows)
    assert any("units" in n for n in notes) and any("fps" in n for n in notes)


def test_unchecked_values_are_not_disagreements():
    base = {"registry": "franka_panda", "robot_type": "panda", "fps": 10.0, "lag_ms": None}
    rows = [
        {**base, "dataset": "a", "units": "-", "action_dim": None},
        {**base, "dataset": "b", "units": "rad", "action_dim": 7},
    ]
    assert cross_dataset(rows) == []
