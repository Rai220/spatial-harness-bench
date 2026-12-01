"""One double-blintz material chart with three fixed poses for PF05."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cache
from math import sqrt
from typing import TYPE_CHECKING

from .rigid import Point3, Rigid, rotation_about
from .template import Affine, Bounds, Panel, Point
from .views import OrthographicView

if TYPE_CHECKING:
    from .views import DepthSurface

HALF_WIDTH = 200
_L = HALF_WIDTH
_STATES = ("aperture-a", "aperture-b", "reveal")
_Q: dict[str, Point] = {
    "o": (0, 0),
    "east": (_L, 0), "west": (-_L, 0), "north": (0, _L), "south": (0, -_L),
    "ne": (_L, _L), "nw": (-_L, _L), "se": (_L, -_L), "sw": (-_L, -_L),
}
_SIDE_VIEW = OrthographicView((0, 1, 0), (0, 0, 1), (1, 0, 0))
_REVEAL_VIEW = OrthographicView((1, 0, 0), (0, 1, 0), (0, 0, 1))
_REVEAL_HINGE: tuple[Point3, Point3] = ((-_L, _L, 0), (_L, _L, 0))
_REVEAL_ANGLE = -60
_LAYER_NAMES = ("corner-under", "middle", "tip", "corner-over")


def _cross(a: Point3, b: Point3) -> Point3:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _columns(origin: Point3, x: Point3, y: Point3) -> Rigid:
    return Rigid(x, y, _cross(x, y), origin)


@dataclass(frozen=True)
class _Facet:
    panel: Panel
    corner: str
    cardinal: str
    stack_rank: int
    to_unfolded: Affine

    @property
    def vertex_ids(self) -> tuple[str, str, str]:
        return "o", self.cardinal, self.corner

    @property
    def is_raised(self) -> bool:
        return self.cardinal == "north" and self.stack_rank >= 2


def _facets() -> tuple[_Facet, ...]:
    result = []
    for corner in ("ne", "nw", "se", "sw"):
        sx = 1 if "e" in corner else -1
        sy = 1 if "n" in corner else -1
        # Inverse first (under) fold across sx*x + sy*y = 2L.
        first = Affine(0, -sx * sy, -sx * sy, 0, 2 * _L * sx, 2 * _L * sy)
        for cardinal, second in (
            ("east" if sx > 0 else "west", Affine(a=-1, tx=2 * _L * sx)),
            ("north" if sy > 0 else "south", Affine(d=-1, ty=2 * _L * sy)),
        ):
            folded_sector = (_Q["o"], _Q[cardinal], _Q[corner])
            # The second fold turns a two-ply tip over, exchanging its layers.
            for rank, (label, transform) in enumerate(zip(
                _LAYER_NAMES, (first, Affine(), second, first.compose(second)), strict=True
            )):
                panel = Panel(f"{corner}-{cardinal}-{label}", transform.polygon(folded_sector))
                result.append(_Facet(panel, corner, cardinal, rank, transform))
    return tuple(result)


_FACETS = _facets()
_PANEL_INDEX = {f.panel.id: f for f in _FACETS}


def _aperture(swapped: bool) -> dict[str, Point3]:
    """Fix both cardinal axes, then find the common corner by three distances."""
    k = 12 / 25
    t = sqrt(2 * k / (1 - k))
    # E=(4/5,0,3/5), N=(0,3/5,4/5), E×N=(-9/25,-16/25,12/25).
    # K must satisfy |K|²=2 and E·K=N·K=1. Choose the exterior branch
    # with a non-overlapping XY projection of the eight sectors.
    x = (4 / 5 + t * 9 / 25) / (1 + k)
    y = (3 / 5 + t * 16 / 25) / (1 + k)
    z = (7 / 5 - t * 12 / 25) / (1 + k)
    ex, ez, ny, nz = 4 / 5, 3 / 5, 3 / 5, 4 / 5
    if swapped:
        x, y = y, x
        ex, ez, ny, nz = ny, nz, ex, ez
    return {
        "o": (0, 0, 0),
        "east": (_L * ex, 0, _L * ez), "west": (-_L * ex, 0, _L * ez),
        "north": (0, _L * ny, _L * nz), "south": (0, -_L * ny, _L * nz),
        "ne": (_L * x, _L * y, _L * z), "nw": (-_L * x, _L * y, _L * z),
        "se": (_L * x, -_L * y, _L * z), "sw": (-_L * x, -_L * y, _L * z),
    }


_RAISED = rotation_about(*_REVEAL_HINGE, _REVEAL_ANGLE)
_WORLD = {
    "aperture-a": _aperture(False),
    "aperture-b": _aperture(True),
    "reveal": {key: (x, y, 0) for key, (x, y) in _Q.items()},
}
_CAMERA = {"aperture-a": _SIDE_VIEW, "aperture-b": _SIDE_VIEW, "reveal": _REVEAL_VIEW}


def _q_pose(facet: _Facet, state: str) -> Rigid:
    if state == "reveal":
        return _RAISED if facet.is_raised else Rigid()
    worlds = _WORLD[state]
    mid, corner = worlds[facet.cardinal], worlds[facet.corner]
    a, b = _Q[facet.cardinal]
    qx, qy = _Q[facet.corner]
    if a:
        x = tuple(v / a for v in mid)
        y = tuple((w - v) / qy for w, v in zip(corner, mid, strict=True))
    else:
        x = tuple((w - v) / qx for w, v in zip(corner, mid, strict=True))
        y = tuple(v / b for v in mid)
    return _columns(worlds["o"], (x[0], x[1], x[2]), (y[0], y[1], y[2]))


def _u_pose(facet: _Facet, q_pose: Rigid) -> Rigid:
    inv = facet.to_unfolded.inverse()
    into_q = _columns((inv.tx, inv.ty, 0), (inv.a, inv.c, 0), (inv.b, inv.d, 0))
    return q_pose.compose(into_q)


@cache
def _surfaces(state: str) -> tuple[DepthSurface, ...]:
    camera = _CAMERA[state]
    result = []
    for facet in _FACETS:
        q_pose = _q_pose(facet, state)
        front = sum(a * b for a, b in zip(q_pose.z, camera.toward_camera, strict=True)) > 0
        rank = facet.stack_rank if front else 3 - facet.stack_rank
        result.append(camera.depth_surface(facet.panel, _u_pose(facet, q_pose), rank))
    return tuple(result)


class _Gadget:
    @property
    def id(self) -> str:
        return "gadget-v1"

    @property
    def print_bounds(self) -> Bounds:
        return -2 * _L, -2 * _L, 2 * _L, 2 * _L

    @property
    def view_bounds(self) -> Bounds:
        return -240, -240, 240, 240

    @property
    def panels(self) -> tuple[Panel, ...]:
        return tuple(facet.panel for facet in _FACETS)

    def surfaces(self, state_id: str) -> tuple[DepthSurface, ...]:
        if state_id not in _STATES:
            raise ValueError(f"PF05 has no view {state_id!r}")
        return _surfaces(state_id)

    def pose(self, panel_id: str, state_id: str) -> Rigid:
        if state_id not in _STATES:
            raise ValueError(f"PF05 has no view {state_id!r}")
        facet = _PANEL_INDEX[panel_id]
        return _u_pose(facet, _q_pose(facet, state_id))

    def public_fold_spec(self) -> dict:
        states: dict[str, dict] = {
            state: {"camera": asdict(_CAMERA[state]), "vertices_W": _WORLD[state].copy()}
            for state in _STATES
        }
        states["reveal"]["lift"] = {
            "hinge_W": _REVEAL_HINGE,
            "degrees": _REVEAL_ANGLE,
            "raised_panels": [f.panel.id for f in _FACETS if f.is_raised],
        }
        return {
            "half_width_Q": _L,
            "q_vertices": _Q.copy(),
            "facets": [
                {
                    "panel": facet.panel.id,
                    "sector": f"{facet.corner}-{facet.cardinal}",
                    "layer_bottom_to_top": facet.stack_rank,
                    "vertices_Q": facet.vertex_ids,
                    "vertices_U": facet.panel.polygon,
                }
                for facet in _FACETS
            ],
            "states": states,
        }


GADGET = _Gadget()
