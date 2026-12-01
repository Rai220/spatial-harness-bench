"""Per-point occlusion of planar material in an orthographic camera."""

from __future__ import annotations

from dataclasses import dataclass

from math import fsum

from .geometry import AREA_EPS, MAX_FRAGMENTS, GeometryLimit, _subtract, area, intersection, rectangle
from .template import Bounds, Point, Polygon

_DEPTH_EPS = 1e-9  # mm, for trusted coplanar surfaces
_SLOPE_EPS = 1e-12  # depth mm per unit in each view axis


@dataclass(frozen=True)
class DepthPlane:
    """Affine camera depth over a projected face; larger is nearer."""

    x: float = 0
    y: float = 0
    constant: float = 0

    def at(self, point: Point) -> float:
        return self.x * point[0] + self.y * point[1] + self.constant

    def coincides(self, other: DepthPlane) -> bool:
        delta = self.minus(other)
        return max(abs(delta.x), abs(delta.y)) <= _SLOPE_EPS and abs(delta.constant) <= _DEPTH_EPS

    def minus(self, other: DepthPlane) -> DepthPlane:
        return DepthPlane(self.x - other.x, self.y - other.y, self.constant - other.constant)


@dataclass(frozen=True)
class OpaqueProjection:
    polygon: Polygon
    depth: DepthPlane
    layer: int  # Only used for coincident depth; higher is in front.


def _positive_polygon(subject: Polygon, values: tuple[float, ...]) -> Polygon:
    """Clip a convex projected polygon to the nonnegative side of a depth line."""
    result: list[Point] = []
    previous, dp = subject[-1], values[-1]
    for point, d in zip(subject, values, strict=True):
        if (dp >= 0) != (d >= 0):
            t = dp / (dp - d)
            result.append((previous[0] + t * (point[0] - previous[0]),
                           previous[1] + t * (point[1] - previous[1])))
        if d >= 0:
            result.append(point)
        previous, dp = point, d
    points = tuple(p for i, p in enumerate(result) if i == 0 or p != result[i - 1])
    return points[:-1] if len(points) > 1 and points[0] == points[-1] else points


def nearer_mask(clipped: Polygon, depth: DepthPlane, layer: int, mask: OpaqueProjection) -> Polygon:
    overlap = intersection(clipped, mask.polygon)
    if not overlap:
        return ()
    # Classify planes, not the size of a submitted overlap: a thin sliver
    # along the intersection of two different planes is not a layer tie.
    if mask.depth.coincides(depth):
        if mask.layer == layer:
            raise GeometryLimit("coincident material needs a declared layer order")
        return overlap if mask.layer > layer else ()
    delta = mask.depth.minus(depth)
    values = tuple(delta.at(p) for p in overlap)
    positive = _positive_polygon(overlap, values)
    return positive if area(positive) > AREA_EPS else ()


def projected_visible_fragments(tile: Polygon, depth: DepthPlane, layer: int,
                                masks: tuple[OpaqueProjection, ...], viewport: Bounds) -> tuple[Polygon, ...]:
    """Subtract the union of locally nearer opaque material from a projected polygon."""
    clipped = intersection(tile, rectangle(viewport))
    if not clipped:
        return ()
    fragments = [clipped]
    for mask in masks:
        upper = nearer_mask(clipped, depth, layer, mask)
        if not upper:
            continue
        fragments = [piece for part in fragments for piece in _subtract(part, upper)]
        if len(fragments) > MAX_FRAGMENTS:
            raise GeometryLimit("too many visible fragments")
        if not fragments:
            return ()
    return tuple(fragments)


def projected_visible_fraction(tile: Polygon, depth: DepthPlane, layer: int,
                               masks: tuple[OpaqueProjection, ...], viewport: Bounds) -> float:
    """Visible area divided by the full projected area, including anything clipped."""
    original = area(tile)
    if original <= AREA_EPS:
        return 0.0
    parts = projected_visible_fragments(tile, depth, layer, masks, viewport)
    return min(1.0, max(0.0, fsum(map(area, parts)) / original))
