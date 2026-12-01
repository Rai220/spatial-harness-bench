"""Trusted six-face box net for the PF04 cut-edge seam task."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property

from .fold_program import FoldProgram, FoldStep, Hinge
from .geometry import rectangle
from .rigid import Point3, Rigid
from .template import Bounds, Panel, Surface


@dataclass(frozen=True)
class BoxLayout:
    length: int
    width: int
    height: int

    def __post_init__(self) -> None:
        for value, allowed in (
            (self.length, (36, 40, 44)),
            (self.width, (26, 30, 34)),
            (self.height, (10, 12, 14)),
        ):
            if type(value) is not int or value not in allowed:
                raise ValueError("unsupported PF04 box dimensions")

    @property
    def id(self) -> str:
        return "box-net-v1"

    @property
    def print_bounds(self) -> Bounds:
        length, width, height = self.length, self.width, self.height
        return -height, -height, length + height, 2 * width + height

    @property
    def view_bounds(self) -> Bounds:
        return self.print_bounds

    @cached_property
    def _hinges(self) -> tuple[Hinge, ...]:
        length, width, height = self.length, self.width, self.height
        return (
            Hinge("top", "north", (0, 0, 0), (length, 0, 0)),
            Hinge("top", "south", (0, width, 0), (length, width, 0)),
            Hinge("top", "west", (0, 0, 0), (0, width, 0)),
            Hinge("top", "east", (length, 0, 0), (length, width, 0)),
            Hinge("south", "bottom", (0, width + height, 0), (length, width + height, 0)),
        )

    @property
    def _sequence(self) -> tuple[FoldStep, ...]:
        return (
            FoldStep("north", 90),
            FoldStep("south", -90),
            FoldStep("west", -90),
            FoldStep("east", 90),
            FoldStep("bottom", -90),
        )

    @property
    def _root_translation(self) -> Point3:
        return 0, 0, self.height

    @property
    def panels(self) -> tuple[Panel, ...]:
        return self._panels

    @cached_property
    def _panels(self) -> tuple[Panel, ...]:
        length, width, height = self.length, self.width, self.height
        bounds: tuple[tuple[str, Bounds], ...] = (
            ("top", (0, 0, length, width)),
            ("north", (0, -height, length, 0)),
            ("south", (0, width, length, width + height)),
            ("west", (-height, 0, 0, width)),
            ("east", (length, 0, length + height, width)),
            ("bottom", (0, width + height, length, 2 * width + height)),
        )
        creases = {
            hinge.child: ((hinge.start[0], hinge.start[1]), (hinge.end[0], hinge.end[1]))
            for hinge in self._hinges
        }
        return tuple(Panel(name, rectangle(bound), creases.get(name)) for name, bound in bounds)

    @cached_property
    def _poses(self) -> dict[str, Rigid]:
        lift = Rigid(translation=self._root_translation)
        flat_root = FoldProgram("top", self._hinges).trace(self._sequence)[-1]
        return {panel: lift.compose(pose) for panel, pose in flat_root.items()}

    def pose(self, panel_id: str) -> Rigid:
        """Return the final, outward-oriented material pose in W."""
        if panel_id not in self._poses:
            raise ValueError(f"PF04 has no face {panel_id!r}")
        return self._poses[panel_id]

    def surfaces(self, state_id: str) -> tuple[Surface, ...]:
        raise ValueError(f"PF04 uses a developed seam preview rather than a surface stack ({state_id!r})")

    def public_fold_spec(self) -> dict:
        """Publish only the crease tree and assembly motion, not the composed poses."""
        return {
            "root": "top",
            "root_translation": self._root_translation,
            "flat_print_normal": (0, 0, 1),
            "hinges": [asdict(hinge) for hinge in self._hinges],
            "sequence": [asdict(step) for step in self._sequence],
        }
