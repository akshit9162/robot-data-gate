"""A bounded, in-memory sample of one dataset: metadata plus the numeric (non-image) columns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Snapshot:
    repo_id: str
    revision: str | None
    info: dict[str, Any]
    episode_index: np.ndarray
    frame_index: np.ndarray
    timestamp: np.ndarray
    arrays: dict[str, np.ndarray]  # feature name -> (n_frames, width) float array
    files: list[dict[str, Any]] = field(default_factory=list)  # [{path, size, sha256}] for the release manifest

    @property
    def fps(self) -> float:
        return float(self.info.get("fps") or 0.0)

    def names(self, feature: str) -> list[str] | None:
        n = self.info.get("features", {}).get(feature, {}).get("names")
        if isinstance(n, dict):  # older LeRobot: {"motors": [...]}
            n = next(iter(n.values()), None)
        return list(n) if isinstance(n, list) else None

    def episodes(self) -> list[np.ndarray]:
        """Row indices of each episode, in order of first appearance."""
        _, first = np.unique(self.episode_index, return_index=True)
        return [np.flatnonzero(self.episode_index == self.episode_index[i]) for i in sorted(first)]


# ---- loading ---------------------------------------------------------------------------------------------

import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402

INDEX_COLUMNS = ("episode_index", "frame_index", "timestamp")


def _numeric_vectors(info: dict[str, Any]) -> list[str]:
    feats = info.get("features", {})
    return [
        k
        for k, v in feats.items()
        if v.get("dtype") in ("float32", "float64") and len(v.get("shape", [])) == 1 and k not in INDEX_COLUMNS
    ]


def _read(open_file: Any, paths: list[str], info: dict[str, Any], max_frames: int) -> dict[str, np.ndarray]:
    """Read whole row groups, in file order, until at least max_frames rows are in hand."""
    wanted = list(INDEX_COLUMNS) + _numeric_vectors(info)
    cols: dict[str, list[np.ndarray]] = {}
    total = 0
    for p in paths:
        with open_file(p) as fh:
            pf = pq.ParquetFile(fh)
            present = [c for c in wanted if c in pf.schema_arrow.names]
            for g in range(pf.num_row_groups):
                t = pf.read_row_group(g, columns=present)
                for c in present:
                    col = t.column(c).to_numpy(zero_copy_only=False)
                    if col.dtype == object:
                        col = np.stack(col).astype(np.float64)
                    cols.setdefault(c, []).append(col)
                total += t.num_rows
                if total >= max_frames:
                    break
        if total >= max_frames:
            break
    out = {c: np.concatenate(v) for c, v in cols.items()}
    for c, a in out.items():
        if a.ndim == 1 and c not in INDEX_COLUMNS:
            out[c] = a[:, None]
    return out


def _snapshot(
    repo_id: str, revision: str | None, info: dict[str, Any], cols: dict[str, np.ndarray], files: list[dict[str, Any]]
) -> Snapshot:
    n = len(next(iter(cols.values())))
    return Snapshot(
        repo_id=repo_id,
        revision=revision,
        info=info,
        episode_index=cols.pop("episode_index", np.zeros(n, dtype=np.int64)).astype(np.int64).ravel(),
        frame_index=cols.pop("frame_index", np.arange(n)).astype(np.int64).ravel(),
        timestamp=cols.pop("timestamp", np.arange(n, dtype=np.float64)).astype(np.float64).ravel(),
        arrays={k: v.astype(np.float64) for k, v in cols.items()},
        files=files,
    )


def load_local(root: str | Path, max_frames: int = 200_000) -> Snapshot:
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    paths = sorted(str(p) for p in root.glob("data/**/*.parquet"))
    files = [
        {
            "path": str(Path(p).relative_to(root)),
            "size": Path(p).stat().st_size,
            "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest(),
        }
        for p in paths
    ]
    cols = _read(lambda p: open(p, "rb"), paths, info, max_frames)
    return _snapshot(str(root), None, info, cols, files)


def load_hub(repo_id: str, revision: str | None = None, max_frames: int = 200_000) -> Snapshot:
    """Read meta/info.json and a sample of data parquet over HTTP range requests (no full download)."""
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

    api = HfApi()
    meta = api.dataset_info(repo_id, revision=revision, files_metadata=True)
    sha = meta.sha
    info = json.loads(Path(hf_hub_download(repo_id, "meta/info.json", repo_type="dataset", revision=sha)).read_text())
    sib = sorted(
        (s for s in meta.siblings or [] if s.rfilename.startswith("data/") and s.rfilename.endswith(".parquet")),
        key=lambda s: s.rfilename,
    )
    files = [
        {"path": s.rfilename, "size": s.size, "sha256": getattr(s.lfs, "sha256", None) if s.lfs else None} for s in sib
    ]
    fs = HfFileSystem()
    paths = [f"datasets/{repo_id}@{sha}/{s.rfilename}" for s in sib]
    cols = _read(lambda p: fs.open(p, "rb", block_size=2**20), paths, info, max_frames)
    return _snapshot(repo_id, sha, info, cols, files)
