"""PF03 fixed uncut dart; its final views use an explicit material stack."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .fold_program import FoldProgram, FoldStep, Hinge
from .rigid import Rigid
from .template import Affine, Bounds, Panel, Polygon, Surface
from .views import OrthographicView

_ROOT = "left-body"
_ORIGIN = (0, 0, 0)
_HINGES = (
    Hinge(_ROOT, "right-body", _ORIGIN, (0, 120, 0)),
    Hinge(_ROOT, "left-wing", _ORIGIN, (-22, 120, 0)),
    Hinge("right-body", "right-wing", _ORIGIN, (22, 120, 0)),
    Hinge("left-wing", "left-nose", _ORIGIN, (-48, 24, 0)),
    Hinge("right-wing", "right-nose", _ORIGIN, (48, 24, 0)),
)
_STEPS = (
    FoldStep("left-nose", -180),
    FoldStep("right-nose", 180),
    FoldStep("right-body", -180),
    FoldStep("left-wing", -90),
    FoldStep("right-wing", 90),
)

_RIGHT_FACETS: tuple[tuple[str, Polygon], ...] = (
    ("body", ((0, 0), (22, 120), (0, 120))),
    ("wing", ((0, 0), (48, 24), (48, 120), (22, 120))),
    ("nose", ((0, 0), (48, 0), (48, 24))),
)


def _panels() -> tuple[Panel, ...]:
    by_child = {hinge.child: hinge for hinge in _HINGES}
    result = []
    for side, sign in (("left", -1), ("right", 1)):
        for name, right in _RIGHT_FACETS:
            panel_id = f"{side}-{name}"
            polygon = tuple((sign * x, y) for x, y in right)
            if sign == -1:
                polygon = (polygon[0], *reversed(polygon[1:]))
            hinge = by_child.get(panel_id)
            edge = ((hinge.start[0], hinge.start[1]), (hinge.end[0], hinge.end[1])) if hinge else None
            result.append(Panel(panel_id, polygon, edge))
    return tuple(result)


_TOP = OrthographicView((0, 0, 1), (-11 / 61, 60 / 61, 0), (-60 / 61, -11 / 61, 0))
_BOTTOM = OrthographicView((0, 0, -1), _TOP.y_axis, (60 / 61, 11 / 61, 0))

# Wings and their underfolds are coplanar at the end; the two halves
# occupy opposite sides of the span, and the body is edge-on. Layer order
# within an overlapping wing/nose pair is material topology, not depth noise.
_TOP_ORDER = ("left-body", "right-body", "left-nose", "right-nose", "left-wing", "right-wing")
_VIEWS = {"top": (_TOP, _TOP_ORDER), "bottom": (_BOTTOM, _TOP_ORDER[::-1])}


@dataclass(frozen=True)
class _Dart:
    id: str = "dart-v1"
    panels: tuple[Panel, ...] = _panels()
    print_bounds: Bounds = (-48, 0, 48, 120)
    view_bounds: Bounds = (-65, -5, 65, 135)

    def _final_pose(self) -> dict[str, Rigid]:
        return FoldProgram(_ROOT, _HINGES).trace(_STEPS)[-1]

    def _view(self, state_id: str) -> tuple[OrthographicView, tuple[str, ...]]:
        if state_id not in _VIEWS:
            raise ValueError(f"PF03 has no view {state_id!r}; choose top or bottom")
        return _VIEWS[state_id]

    def surfaces(self, state_id: str) -> tuple[Surface, ...]:
        camera, order = self._view(state_id)
        poses = self._final_pose()
        panels = {panel.id: panel for panel in self.panels}
        return tuple(camera.surface(panels[panel], poses[panel]) for panel in order)

    def affine(self, panel_id: str, state_id: str) -> Affine:
        camera, _ = self._view(state_id)
        return camera.affine(self._final_pose()[panel_id])

    def public_fold_spec(self) -> dict:
        """Describe the raw folds and cameras, not their composed maps."""
        return {
            "root": _ROOT,
            "flat_print_normal": (0, 0, 1),
            "hinges": [asdict(hinge) for hinge in _HINGES],
            "sequence": [asdict(step) for step in _STEPS],
            "cameras": {name: {**asdict(camera), "panels_far_to_near": order}
                        for name, (camera, order) in _VIEWS.items()},
        }


DART = _Dart()
