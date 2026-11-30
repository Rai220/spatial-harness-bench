"""Typed, evaluator-owned requirements, distinct from SVG serialization."""

from __future__ import annotations

from dataclasses import dataclass, field

from .template import ENVELOPE_V1, Point, Template

TASKS = ("pf01", "pf02")
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Tolerances:
    tile_size: float = 1.0
    tile_tolerance: float = 0.02
    position: float = 0.10
    axis: float = 0.10
    containment: float = 1e-6
    minimum_visible: float = 0.99
    maximum_hidden: float = 0.01


@dataclass(frozen=True)
class Requirement:
    marker: str  # SVG group ID, mark-a or mark-b
    state: str
    visible: bool
    anchor: Point | None = None
    x_axis: Point | None = None  # displacement, not absolute position
    y_axis: Point | None = None


@dataclass(frozen=True)
class Instance:
    task: str
    seed: int
    requirements: tuple[Requirement, ...]
    template: Template = ENVELOPE_V1
    tolerances: Tolerances = field(default_factory=Tolerances)

    @property
    def markers(self) -> tuple[str, ...]:
        return tuple(sorted({requirement.marker for requirement in self.requirements}))
