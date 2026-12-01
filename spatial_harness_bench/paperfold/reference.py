"""Offline analytical baseline, independent of the verifier and its geometry.

For the V0 template, invert the visible pose on each candidate panel. The
search only needs clear regions or a single fully covering occluder: generated
and manual cases have no threshold/union-of-masks placements. This is not a
general acceptance oracle for arbitrary user answers.
"""

from __future__ import annotations

from itertools import combinations, product

from .model import Instance, Requirement
from .svg import Rect, encode_answer
from .template import ENVELOPE_V1, Point, Polygon

ROLES = ("origin", "x-tip", "y-tip")
_STACK = ("base", "left", "right", "bottom", "top")
# When occlusion is ignored, prefer bottom over top to diagnose the overlap.
_CANDIDATES = ("base", "bottom", "top", "left", "right")
_FRAME: Polygon = ((0, 0), (100, 0), (100, 70), (0, 70))


def _project(panel: str, state: str, point: Point, *, inverse: bool = False) -> Point:
    x, y = point
    if panel == "left":
        return (x - 100 if inverse else x + 100), y
    if panel == "right":
        return (x + 100 if inverse else x - 100), y
    if panel == "top" and state == "closed":
        return 100 - x, -y
    if panel == "bottom":
        return 100 - x, 140 - y
    return 100 - x, y


def _edges(polygon: Polygon) -> zip:
    return zip(polygon, polygon[1:] + polygon[:1], strict=True)


def _contains(outer: Polygon, inner: Polygon) -> bool:
    def cross(a: Point, b: Point, p: Point) -> float:
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    for p in inner:
        sides = [cross(a, b, p) for a, b in _edges(outer)]
        if min(sides) < -1e-9 and max(sides) > 1e-9:
            return False
    return True


def _intersects(left: Polygon, right: Polygon) -> bool:
    # Separating-axis theorem for convex shapes; contact alone has no area.
    for poly in (left, right):
        for (ax, ay), (bx, by) in _edges(poly):
            dx, dy = bx - ax, by - ay
            left_projection = [dx * y - dy * x for x, y in left]
            right_projection = [dx * y - dy * x for x, y in right]
            if min(max(left_projection), max(right_projection)) <= max(
                min(left_projection), min(right_projection)
            ) + 1e-9:
                return False
    return True


def _rects(anchor: Point, x_axis: Point, y_axis: Point) -> dict[str, Rect]:
    x, y = anchor
    centers = (anchor, (x + x_axis[0], y + x_axis[1]), (x + y_axis[0], y + y_axis[1]))
    return {role: Rect(cx - .5, cy - .5, 1, 1) for role, (cx, cy) in zip(ROLES, centers, strict=True)}


def _target(rule: Requirement) -> tuple[Point, Point, Point]:
    if rule.anchor is None or rule.x_axis is None or rule.y_axis is None:
        raise ValueError("reference solver needs a complete visible pose")
    return rule.anchor, rule.x_axis, rule.y_axis


def target_overlay(instance: Instance) -> dict[str, dict[str, Rect]]:
    """Partial baseline: treat observation coordinates as print coordinates."""
    return {r.marker: _rects(*_target(r)) for r in instance.requirements if r.visible}


def base_overlay(instance: Instance) -> dict[str, dict[str, Rect]]:
    """Partial baseline: invert the camera on the unfolded base for every pose."""
    markers = {}
    for rule in instance.requirements:
        if rule.visible:
            (x, y), (xx, xy), (yx, yy) = _target(rule)
            markers[rule.marker] = _rects((100 - x, y), (-xx, xy), (-yx, yy))
    return markers


def placement(instance: Instance, *, account_for_occlusion: bool = True) -> dict[str, dict[str, Rect]]:
    """Search exact poses on known panels; optional flags define partial strategies."""
    if instance.template != ENVELOPE_V1:
        raise ValueError("reference solver only supports envelope-v1")
    panels = {p.id: p.polygon for p in ENVELOPE_V1.panels}
    projected = {(state.id, name): tuple(_project(name, state.id, p) for p in poly)
                 for state in ENVELOPE_V1.states for name, poly in panels.items()}

    def works(panel: str, rule: Requirement, tiles: dict[str, Rect]) -> bool:
        front = panel != "base" and (panel != "top" or rule.state == "closed")
        if not front:
            return not rule.visible
        above = _STACK[_STACK.index(panel) + 1:] if account_for_occlusion else ()
        for tile in tiles.values():
            footprint = tuple(_project(panel, rule.state, p) for p in tile.polygon)
            if rule.visible:
                if not _contains(_FRAME, footprint) or any(
                    _intersects(footprint, projected[rule.state, other]) for other in above
                ):
                    return False
            elif _intersects(_FRAME, footprint) and not any(
                _contains(projected[rule.state, other], footprint) for other in above
            ):
                return False
        return True

    candidates = []
    for marker in instance.markers:
        rules = [r for r in instance.requirements if r.marker == marker]
        rule = next(r for r in rules if r.visible)
        anchor, ux, uy = _target(rule)
        vx, vy = anchor
        options = []
        for panel in _CANDIDATES:
            a = _project(panel, rule.state, anchor, inverse=True)
            x = _project(panel, rule.state, (vx + ux[0], vy + ux[1]), inverse=True)
            y = _project(panel, rule.state, (vx + uy[0], vy + uy[1]), inverse=True)
            tiles = _rects(a, (x[0] - a[0], x[1] - a[1]), (y[0] - a[0], y[1] - a[1]))
            if all(_contains(panels[panel], tile.polygon) for tile in tiles.values()) and all(
                works(panel, r, tiles) for r in (rules if account_for_occlusion else [rule])
            ):
                options.append(tiles)
        candidates.append(options)

    for chosen in product(*candidates):
        polygons = [tile.polygon for marker in chosen for tile in marker.values()]
        if not any(_intersects(a, b) for a, b in combinations(polygons, 2)):
            return dict(zip(instance.markers, chosen, strict=True))
    raise ValueError("no clear analytical placement for this instance")


def solve(instance: Instance) -> bytes:
    """Encode the complete analytical solution as a standalone print layer."""
    return encode_answer(instance.template, placement(instance))
