"""Snapshot manifests, the release gate, and manifest diffs."""

from __future__ import annotations

import datetime as dt
from collections import Counter
from dataclasses import asdict
from typing import Any

from rdgate import __version__
from rdgate.checks import Finding
from rdgate.source import Snapshot

ORDER = ["high", "medium", "low", "info"]


def make_manifest(
    s: Snapshot, findings: list[Finding], version: str, steps: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    counts: Counter[str] = Counter(f.severity for f in findings)
    return {
        "dataset": s.repo_id,
        "revision": s.revision,
        "version": version,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "tool": f"rdgate {__version__}",
        "robot_type": s.info.get("robot_type"),
        "fps": s.fps,
        "sampled_frames": len(s.timestamp),
        "sampled_episodes": len(s.episodes()),
        "files": s.files,
        "counts": {k: counts.get(k, 0) for k in ORDER},
        "findings": [asdict(f) for f in findings],
        "transforms": steps or [],
    }


def gate(manifest: dict[str, Any], fail_on: str = "high") -> bool:
    """True if the snapshot may be released: no finding at or above `fail_on`."""
    blocking = ORDER[: ORDER.index(fail_on) + 1]
    return not any(manifest["counts"].get(k, 0) for k in blocking)


def _keys(m: dict[str, Any]) -> set[str]:
    return {f"{f['code']}@{f['feature']}" for f in m["findings"]}


def diff_manifests(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    fa = {f["path"]: f.get("sha256") for f in a["files"]}
    fb = {f["path"]: f.get("sha256") for f in b["files"]}
    return {
        "from": a["version"],
        "to": b["version"],
        "files": {
            "added": sorted(fb.keys() - fa.keys()),
            "removed": sorted(fa.keys() - fb.keys()),
            "changed": sorted(p for p in fa.keys() & fb.keys() if fa[p] != fb[p]),
        },
        "findings": {"new": sorted(_keys(b) - _keys(a)), "resolved": sorted(_keys(a) - _keys(b))},
    }
