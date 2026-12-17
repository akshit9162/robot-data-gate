"""Convert one dataset sample to the registry's schema, recording every step so it can be audited."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from rdgate.checks import infer_angle_units
from rdgate.registry import Embodiment
from rdgate.source import Snapshot


def harmonise(s: Snapshot, emb: Embodiment, target_fps: float | None = None) -> tuple[Snapshot, list[dict[str, Any]]]:
    info = copy.deepcopy(s.info)
    arrays = {k: v.copy() for k, v in s.arrays.items()}
    steps: list[dict[str, Any]] = []

    for f in ("observation.state", "action"):
        names = s.names(f)
        if f not in arrays or names is None:
            continue
        canon = [emb.canonical_joint(n) or n for n in names]
        if canon != names:
            info["features"][f]["names"] = canon
            steps.append({"op": "rename", "feature": f, "from": names, "to": canon})
        cols = [i for i, n in enumerate(canon) if n in emb.joints and n != "gripper"]
        if cols and infer_angle_units(arrays[f][:, cols]) == "deg":
            arrays[f][:, cols] = np.deg2rad(arrays[f][:, cols])
            steps.append({"op": "deg_to_rad", "feature": f, "channels": [canon[i] for i in cols]})

    ep, fi, ts = s.episode_index, s.frame_index, s.timestamp
    if target_fps and target_fps != s.fps:
        new_ep, new_fi, new_ts = [], [], []
        new_arr: dict[str, list[np.ndarray]] = {k: [] for k in arrays}
        for rows in s.episodes():
            t = s.timestamp[rows] - s.timestamp[rows][0]
            grid = np.arange(0.0, t[-1] + 1e-9, 1.0 / target_fps)
            new_ep.append(np.full(len(grid), s.episode_index[rows[0]]))
            new_fi.append(np.arange(len(grid)))
            new_ts.append(grid)
            for k, a in arrays.items():
                new_arr[k].append(np.stack([np.interp(grid, t, a[rows, j]) for j in range(a.shape[1])], axis=1))
        ep, fi, ts = np.concatenate(new_ep), np.concatenate(new_fi), np.concatenate(new_ts)
        arrays = {k: np.concatenate(v) for k, v in new_arr.items()}
        steps.append({"op": "resample", "from_fps": s.fps, "to_fps": target_fps, "method": "linear"})
        info["fps"] = target_fps

    out = Snapshot(s.repo_id, s.revision, info, ep, fi, ts, arrays, list(s.files))
    return out, steps
