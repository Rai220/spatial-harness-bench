"""Typed, evaluator-owned requirements, distinct from SVG serialization."""

from __future__ import annotations

from dataclasses import dataclass, field

from .template import Bounds, ENVELOPE_V1, Point, Polygon, PrintTemplate

TASKS = ("pf01", "pf02")  # Stable, calibrated V0 suite.
WINDOW_TASK = "pf02-window"
EDGE_TASK = "pf02-edge"
BAND_TASK = "pf02-band"
AREA_TASK = "pf02-area"
CONTRAST_TASK = "pf02-contrast"
PF03_TASK = "pf03"
PF04_TASK = "pf04"
PF05_TASK = "pf05"
PF06_TASK = "pf06"
PF07_TASK = "pf07"
PAIR_TASKS = (WINDOW_TASK, EDGE_TASK, BAND_TASK, AREA_TASK, CONTRAST_TASK, PF05_TASK, PF06_TASK)
SUPPORTED_TASKS = (*TASKS, *PAIR_TASKS, PF03_TASK, PF04_TASK, PF07_TASK)
SCHEMA_VERSION = 1
WINDOW_SCHEMA_VERSION = 2
EDGE_SCHEMA_VERSION = 3
BAND_SCHEMA_VERSION = 4
AREA_SCHEMA_VERSION = 5
CONTRAST_SCHEMA_VERSION = 6
PF03_SCHEMA_VERSION = 7
PF04_SCHEMA_VERSION = 8
PF05_SCHEMA_VERSION = 9
PF06_SCHEMA_VERSION = 10
PF07_SCHEMA_VERSION = 11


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
    anchor_window: Bounds | None = None  # Inclusive V bounds, alternative to an exact anchor.
    origin_visible_fraction_range: tuple[float, float] | None = None  # Replaces all-tile visibility.


@dataclass(frozen=True)
class SeamRequirement:
    """Inclusive local endpoint windows along the same assembled edge."""

    east_window: tuple[float, float]
    bottom_window: tuple[float, float]


@dataclass(frozen=True)
class BoxRequirement:
    dimensions: tuple[int, int, int]
    stock: tuple[int, int]
    max_cut_area: int
    ink_centers: tuple[Point, Point, Point]


@dataclass(frozen=True)
class ColorTarget:
    state: str
    part: str
    color: str
    polygon_V: Polygon


@dataclass(frozen=True)
class Instance:
    task: str
    seed: int
    requirements: tuple[Requirement, ...]
    template: PrintTemplate = ENVELOPE_V1
    tolerances: Tolerances = field(default_factory=Tolerances)
    seam: SeamRequirement | None = None
    construction: BoxRequirement | None = None
    color_targets: tuple[ColorTarget, ...] = ()

    @property
    def markers(self) -> tuple[str, ...]:
        return tuple(sorted({requirement.marker for requirement in self.requirements}))
