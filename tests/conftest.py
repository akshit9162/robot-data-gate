import numpy as np
import pytest

from rdgate.source import Snapshot


def make_snapshot(
    *,
    fps: float = 30.0,
    n_episodes: int = 2,
    n_frames: int = 90,
    robot_type: str = "so100",
    names: list[str] | None = None,
    scale: float = 1.0,
    lag: int = 0,
    dt_override: np.ndarray | None = None,
) -> Snapshot:
    """Synthetic episodes: state follows the commanded action `lag` frames later."""
    names = names or ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    d = len(names)
    rng = np.random.default_rng(0)
    ep, fi, ts, act, st = [], [], [], [], []
    for e in range(n_episodes):
        t = np.arange(n_frames) / fps
        a = np.stack([0.8 * np.sin(2 * np.pi * (0.3 + 0.1 * j) * t + e) for j in range(d)], axis=1)
        a += 0.01 * rng.standard_normal(a.shape)
        s = np.concatenate([np.repeat(a[:1], lag, axis=0), a[: n_frames - lag]]) if lag else a.copy()
        ep.append(np.full(n_frames, e))
        fi.append(np.arange(n_frames))
        ts.append(t if dt_override is None else np.concatenate([[0.0], np.cumsum(dt_override)])[:n_frames])
        act.append(a * scale)
        st.append(s * scale)
    feats = {
        "action": {"dtype": "float32", "shape": [d], "names": names},
        "observation.state": {"dtype": "float32", "shape": [d], "names": names},
    }
    return Snapshot(
        repo_id="test/synthetic",
        revision=None,
        info={"robot_type": robot_type, "fps": fps, "features": feats, "codebase_version": "v3.0"},
        episode_index=np.concatenate(ep),
        frame_index=np.concatenate(fi),
        timestamp=np.concatenate(ts),
        arrays={"action": np.concatenate(act), "observation.state": np.concatenate(st)},
    )


@pytest.fixture
def snap() -> Snapshot:
    return make_snapshot()
