"""Per-point occlusion of planar material in an orthographic camera."""

from __future__ import annotations

from dataclasses import dataclass

from .geometry import AREA_EPS, GeometryLimit, area, intersection, rectangle, visible_fraction
from .template import Bounds, Point, Polygon

_DEPTH_EPS = 1e-9  # mm in camera depth; trusted, idealized coplanar surfaces.


@dataclass(frozen=True)
class DepthPlane:
    """Affine camera depth over a projected face; larger is nearer."""

    x: float = 0
    y: float = 0
    constant: float = 0

    def at(self, point: Point) -> float:
        return self.x * point[0] + self.y * point[1] + self.constant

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


def projected_visible_fraction(tile: Polygon, depth: DepthPlane, layer: int,
                               masks: tuple[OpaqueProjection, ...], viewport: Bounds) -> float:
    """Subtract the union of locally nearer footprints from a projected tile.

    Every mask is paper, whether or not its observer-facing side carries ink.
    Viewport-clipped area still uses the full projected tile as denominator.
    """
    clipped = intersection(tile, rectangle(viewport))
    if not clipped:
        return 0.0
    in_front = []
    for mask in masks:
        overlap = intersection(clipped, mask.polygon)
        if not overlap:
            continue
        delta = mask.depth.minus(depth)
        values = tuple(delta.at(p) for p in overlap)
        if max(map(abs, values)) <= _DEPTH_EPS:
            if mask.layer == layer:
                raise GeometryLimit("coincident material needs a declared layer order")
            if mask.layer > layer:
                in_front.append(overlap)
            continue
        positive = _positive_polygon(overlap, values)
        if area(positive) > AREA_EPS:
            in_front.append(positive)
    return visible_fraction(tile, tuple(in_front), viewport)
