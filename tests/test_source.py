import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rdgate.source import load_local


def _write_dataset(root, n_eps=3, n=40):
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    info = {
        "codebase_version": "v3.0",
        "robot_type": "so100",
        "fps": 30,
        "features": {
            "action": {"dtype": "float32", "shape": [6], "names": names},
            "observation.state": {"dtype": "float32", "shape": [6], "names": names},
            "observation.images.top": {"dtype": "video", "shape": [480, 640, 3], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    for part in range(2):
        rows = []
        for e in range(n_eps):
            for i in range(n):
                rows.append(
                    {
                        "episode_index": part * n_eps + e,
                        "frame_index": i,
                        "timestamp": i / 30,
                        "action": [float(i)] * 5 + [1.0],
                        "observation.state": [float(i)] * 5 + [1.0],
                    }
                )
        tbl = pa.Table.from_pylist(rows)
        pq.write_table(tbl, root / "data" / "chunk-000" / f"file-{part:03d}.parquet", row_group_size=50)


def test_load_local_reads_vectors_and_skips_images(tmp_path):
    _write_dataset(tmp_path)
    s = load_local(tmp_path)
    assert s.arrays["action"].shape == (240, 6)
    assert "observation.images.top" not in s.arrays
    assert len(s.episodes()) == 6
    assert s.files and all("sha256" in f for f in s.files)


def test_frame_cap_keeps_whole_row_groups_only(tmp_path):
    _write_dataset(tmp_path)
    s = load_local(tmp_path, max_frames=100)
    assert 100 <= len(s.timestamp) < 240
    assert np.all(np.diff(s.frame_index[s.episode_index == 0]) == 1)
