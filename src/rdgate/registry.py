"""Registry of physical robots: names, widths and units that a dataset for that robot should use."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REGISTRY = Path(__file__).with_name("embodiments.toml")
_PREFIXES = ("main_", "follower_", "robot_", "left_", "right_")  # left_/right_: bimanual rigs
_SUFFIXES = (".pos", "_pos", ".position")


@dataclass(frozen=True)
class Embodiment:
    id: str
    aliases: tuple[str, ...]
    joints: tuple[str, ...]
    dims: tuple[int, ...]
    angle_units: tuple[str, ...]
    fps: float | None

    def canonical_joint(self, name: str) -> str | None:
        """Map a dataset's channel name (e.g. `main_shoulder_pan`, `shoulder_pan.pos`) to this robot's joint."""
        n = name.lower()
        for p in _PREFIXES:
            n = n.removeprefix(p)
        for s in _SUFFIXES:
            n = n.removesuffix(s)
        return n if n in self.joints else None


@dataclass(frozen=True)
class Registry:
    embodiments: tuple[Embodiment, ...]

    def resolve(self, robot_type: str | None) -> Embodiment | None:
        if not robot_type:
            return None
        key = robot_type.strip().lower()
        for e in self.embodiments:
            if key == e.id or key in e.aliases:
                return e
        return None


def load_registry(path: Path = DEFAULT_REGISTRY) -> Registry:
    raw = tomllib.loads(path.read_text())
    return Registry(
        tuple(
            Embodiment(
                id=k,
                aliases=tuple(a.lower() for a in v.get("aliases", [])),
                joints=tuple(v.get("joints", [])),
                dims=tuple(v.get("dims", [])),
                angle_units=tuple(v.get("angle_units", [])),
                fps=v.get("fps"),
            )
            for k, v in raw.items()
        )
    )
