"""Checks that compare one dataset sample with itself and with the registry entry for its robot.

Each check returns a list of Findings; an empty list means the check passed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from rdgate.registry import Embodiment, Registry
from rdgate.source import Snapshot

Severity = Literal["high", "medium", "low", "info"]
VECTOR_FEATURES = ("observation.state", "action")
QUAT_SETS = (("rx", "ry", "rz", "rw"), ("qx", "qy", "qz", "qw"), ("qw", "qx", "qy", "qz"))
EULER = ("roll", "pitch", "yaw")


@dataclass(frozen=True)
class Finding:
    code: str
    severity: Severity
    feature: str | None
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)


def _vector_features(s: Snapshot) -> list[str]:
    return [f for f in VECTOR_FEATURES if f in s.arrays]


def check_standard_features(s: Snapshot) -> list[Finding]:
    """Most checks key on `observation.state` and `action`; say so when a dataset uses other names."""
    if any(f in s.arrays for f in VECTOR_FEATURES):
        return []
    found = sorted(k for k, v in s.arrays.items() if v.shape[1] > 1)
    msg = f"no observation.state or action; vector features are {found}, so most checks did not run"
    return [Finding("features.nonstandard", "medium", None, msg, {"found": found})]


def check_robot_type(s: Snapshot, reg: Registry) -> list[Finding]:
    rt = s.info.get("robot_type")
    if not rt:
        return [Finding("robot_type.missing", "medium", None, "meta/info.json has no robot_type")]
    if reg.resolve(rt) is None:
        return [
            Finding(
                "robot_type.unknown", "medium", None, f"robot_type {rt!r} is not in the registry", {"robot_type": rt}
            )
        ]
    return []


def check_names_and_dims(s: Snapshot, reg: Registry) -> list[Finding]:
    out: list[Finding] = []
    emb = reg.resolve(s.info.get("robot_type"))
    for f in _vector_features(s):
        width = s.arrays[f].shape[1]
        names = s.names(f)
        if names is None and width > 1:
            out.append(Finding("names.missing", "medium", f, f"{f} has {width} channels and no names"))
        elif names is not None and len(names) != width:
            out.append(Finding("names.count", "high", f, f"{f} names {len(names)} channels, data has {width}"))
        if emb is not None and emb.dims and width not in emb.dims:
            out.append(
                Finding(
                    "dims.mismatch",
                    "high",
                    f,
                    f"{f} width {width}; {emb.id} expects {list(emb.dims)}",
                    {"width": width, "expected": list(emb.dims)},
                )
            )
    return out


def infer_angle_units(x: np.ndarray) -> str:
    """Guess joint-angle units from the largest magnitude seen. Degrees and LeRobot's -100..100 overlap."""
    m = float(np.nanmax(np.abs(x))) if x.size else 0.0
    if m <= 2 * np.pi + 0.3:
        return "rad"
    if m <= 400:
        return "deg"
    return "unknown"


def _joint_columns(s: Snapshot, feature: str, emb: Embodiment) -> list[int]:
    names = s.names(feature) or []
    return [i for i, n in enumerate(names) if (j := emb.canonical_joint(n)) and j != "gripper"]


def check_units(s: Snapshot, reg: Registry) -> list[Finding]:
    emb = reg.resolve(s.info.get("robot_type"))
    if emb is None or not emb.angle_units:
        return []
    out: list[Finding] = []
    for f in _vector_features(s):
        cols = _joint_columns(s, f, emb)
        if not cols:
            continue
        unit = infer_angle_units(s.arrays[f][:, cols])
        allowed = set(emb.angle_units) | ({"deg"} if "m100" in emb.angle_units else set())
        sev: Severity = "high" if unit not in allowed else "info"
        code = "units.mismatch" if unit not in allowed else "units.inferred"
        out.append(
            Finding(
                code,
                sev,
                f,
                f"{f} joint angles look like {unit}; {emb.id} allows {list(emb.angle_units)}",
                {"inferred": unit, "max_abs": float(np.nanmax(np.abs(s.arrays[f][:, cols])))},
            )
        )
    return out


def check_timestamps(s: Snapshot, gap_factor: float = 1.5, fps_tol: float = 0.05) -> list[Finding]:
    if s.fps <= 0:
        return [Finding("fps.missing", "high", None, "meta/info.json has no fps")]
    expected = 1.0 / s.fps
    bad: dict[str, list[int]] = {k: [] for k in ("non_monotonic", "gap", "fps_mismatch", "frame_index")}
    medians: list[float] = []
    for rows in s.episodes():
        ep = int(s.episode_index[rows[0]])
        dt = np.diff(s.timestamp[rows].astype(np.float64))
        if dt.size == 0:
            continue
        med = float(np.median(dt))
        medians.append(med)
        if (dt <= 0).any():
            bad["non_monotonic"].append(ep)
        if (dt > gap_factor * expected).any():
            bad["gap"].append(ep)
        if abs(med - expected) > fps_tol * expected:
            bad["fps_mismatch"].append(ep)
        if (np.diff(s.frame_index[rows]) != 1).any():
            bad["frame_index"].append(ep)
    spec = {
        "non_monotonic": ("timestamps.non_monotonic", "high", "timestamps go backwards or repeat"),
        "gap": ("timestamps.gap", "medium", f"a frame interval is over {gap_factor}x 1/fps"),
        "fps_mismatch": ("timestamps.fps_mismatch", "high", f"median interval differs from 1/fps={expected:.4f}s"),
        "frame_index": ("frame_index.discontinuous", "medium", "frame_index does not step by 1"),
    }
    out = []
    for k, eps in bad.items():
        if eps:
            code, sev, msg = spec[k]
            ev: dict[str, Any] = {"episodes": len(eps), "examples": eps[:5]}
            if k == "fps_mismatch":
                ev["median_dt"] = float(np.median(medians))
                ev["implied_fps"] = 1.0 / float(np.median(medians))
            out.append(Finding(code, sev, "timestamp", f"{len(eps)} episode(s): {msg}", ev))  # type: ignore[arg-type]
    return out


def check_non_finite(s: Snapshot) -> list[Finding]:
    out = []
    for f, a in s.arrays.items():
        n = int((~np.isfinite(a)).sum())
        if n:
            out.append(Finding("values.non_finite", "high", f, f"{n} NaN/inf values in {f}", {"count": n}))
    return out


def check_dead_episodes(s: Snapshot, rel_tol: float = 1e-3) -> list[Finding]:
    if "action" not in s.arrays:
        return []
    a = s.arrays["action"]
    span = np.nanmax(a, axis=0) - np.nanmin(a, axis=0)
    dead = [
        int(s.episode_index[r[0]])
        for r in s.episodes()
        if (np.nanmax(a[r], axis=0) - np.nanmin(a[r], axis=0) <= rel_tol * span + 1e-9).all()
    ]
    if not dead:
        return []
    return [
        Finding(
            "episode.dead",
            "medium",
            "action",
            f"{len(dead)} episode(s) with no action change",
            {"episodes": len(dead), "examples": dead[:5]},
        )
    ]


def estimate_lag(action: np.ndarray, state: np.ndarray, episode_index: np.ndarray, max_lag: int = 15) -> int:
    """Frames by which the measured state trails the commanded action (argmax of summed correlation)."""
    score = np.zeros(max_lag + 1)
    for e in np.unique(episode_index):
        rows = episode_index == e
        da, ds = np.diff(action[rows], axis=0), np.diff(state[rows], axis=0)
        n = len(da)
        for k in range(min(max_lag, n - 2) + 1):
            x, y = da[: n - k], ds[k:]
            x = x - x.mean(0)
            y = y - y.mean(0)
            denom = np.sqrt((x * x).sum(0) * (y * y).sum(0)) + 1e-12
            score[k] += float(np.nansum((x * y).sum(0) / denom))
    return int(np.argmax(score))


def _tracks(action: np.ndarray, state: np.ndarray, min_corr: float = 0.8) -> bool:
    """Position targets move with the state; per-step deltas with the same names do not."""
    a, b = action - action.mean(0), state - state.mean(0)
    corr = (a * b).sum(0) / (np.sqrt((a * a).sum(0) * (b * b).sum(0)) + 1e-12)
    return bool(np.nanmedian(corr) >= min_corr)


def check_lag(s: Snapshot) -> list[Finding]:
    """Only meaningful when the action is a position target for the same channels as the state."""
    if not {"action", "observation.state"} <= s.arrays.keys():
        return []
    if s.names("action") is None or s.names("action") != s.names("observation.state"):
        return []
    if not _tracks(s.arrays["action"], s.arrays["observation.state"]):
        return []
    k = estimate_lag(s.arrays["action"], s.arrays["observation.state"], s.episode_index)
    ms = 1000.0 * k / s.fps if s.fps else float("nan")
    return [
        Finding(
            "lag.action_to_state",
            "info",
            "observation.state",
            f"state follows the commanded action by {k} frame(s) (~{ms:.0f} ms)",
            {"frames": k, "ms": ms},
        )
    ]


def _find_set(names: list[str], wanted: tuple[str, ...]) -> list[int] | None:
    low = [n.lower() for n in names]
    return [low.index(w) for w in wanted] if all(w in low for w in wanted) else None


def check_quaternions(s: Snapshot, tol: float = 1e-2) -> list[Finding]:
    out = []
    for f in _vector_features(s):
        names = s.names(f) or []
        for qs in QUAT_SETS:
            idx = _find_set(names, qs)
            if idx is None:
                continue
            q = s.arrays[f][:, idx]
            norm = np.linalg.norm(q, axis=1)
            bad = float(np.mean(np.abs(norm - 1) > tol))
            if bad > 0:
                # robosuite axis-angle has |v| <= 2*pi (its quat2axisangle does not flip w >= 0).
                # If the first three channels fit that, the names are probably wrong.
                aa = bool(np.mean(np.linalg.norm(q[:, :3], axis=1) <= 2 * np.pi + 0.05) > 0.99)
                hint = " (first three channels look like axis-angle, so the names are probably wrong)" if aa else ""
                out.append(
                    Finding(
                        "rotation.quat_norm",
                        "high",
                        f,
                        f"{bad:.0%} of {f} quaternions are not unit length{hint}",
                        {"fraction": bad, "median_norm": float(np.median(norm)), "looks_like_axis_angle": aa},
                    )
                )
            break
    return out


def check_euler_wraps(s: Snapshot) -> list[Finding]:
    out = []
    for f in _vector_features(s):
        idx = _find_set(s.names(f) or [], EULER)
        if idx is None:
            continue
        jumps = 0
        for r in s.episodes():
            jumps += int((np.abs(np.diff(s.arrays[f][r][:, idx], axis=0)) > np.pi).sum())
        if jumps:
            out.append(
                Finding(
                    "rotation.euler_wrap",
                    "medium",
                    f,
                    f"{jumps} jump(s) over pi between frames in {f}: angles wrap and need unwrapping",
                    {"jumps": jumps},
                )
            )
    return out


def run_all(s: Snapshot, reg: Registry) -> list[Finding]:
    checks: list[Callable[[], list[Finding]]] = [
        lambda: check_standard_features(s),
        lambda: check_robot_type(s, reg),
        lambda: check_names_and_dims(s, reg),
        lambda: check_units(s, reg),
        lambda: check_timestamps(s),
        lambda: check_non_finite(s),
        lambda: check_dead_episodes(s),
        lambda: check_lag(s),
        lambda: check_quaternions(s),
        lambda: check_euler_wraps(s),
    ]
    return [f for c in checks for f in c()]
