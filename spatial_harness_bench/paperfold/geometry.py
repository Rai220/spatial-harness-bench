"""Deterministic convex polygon operations for flattened, opaque paper panels."""

from __future__ import annotations

from itertools import pairwise
from math import fsum, hypot

from .template import Bounds, Point, Polygon, Template, reflection

AREA_EPS = 1e-12
MAX_FRAGMENTS = 2048


def rectangle(bounds: Bounds) -> Polygon:
    x0, y0, x1, y1 = bounds
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def difference(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1]


def edges(polygon: Polygon):
    return pairwise(polygon + polygon[:1])


def signed_area(polygon: Polygon) -> float:
    if len(polygon) < 3:
        return 0.0
    origin = polygon[0]
    vectors = tuple(difference(point, origin) for point in polygon[1:])
    return 0.5 * fsum(cross(a, b) for a, b in pairwise(vectors))


def area(polygon: Polygon) -> float:
    return abs(signed_area(polygon))


def _ccw(polygon: Polygon) -> Polygon:
    return polygon if signed_area(polygon) >= 0 else polygon[::-1]


def contains(container: Polygon, subject: Polygon, epsilon: float = 0.0) -> bool:
    """Closed convex containment, with epsilon expressed as physical distance."""
    if area(container) <= AREA_EPS or not subject:
        return False
    for a, b in edges(_ccw(container)):
        direction = difference(b, a)
        slack = epsilon * hypot(*direction)
        if any(cross(direction, difference(point, a)) < -slack for point in subject):
            return False
    return True


def touches_segment(polygon: Polygon, segment: tuple[Point, Point], epsilon: float) -> bool:
    """Include tangent contact with the finite crease, not only its infinite line."""
    a, b = segment
    direction = difference(b, a)
    length = hypot(*direction)
    if length == 0:
        return False
    for start, end in edges(polygon):
        start_dist = cross(direction, difference(start, a)) / length
        end_dist = cross(direction, difference(end, a)) / length
        starts = abs(start_dist) <= epsilon
        ends = abs(end_dist) <= epsilon
        points = []
        if starts:
            points.append(start)
        if ends:
            points.append(end)
        if starts and ends:
            # Coincident segments: an endpoint of the crease can be strictly
            # between both endpoints of the tile edge.
            if min(start[0], end[0]) - epsilon <= a[0] <= max(start[0], end[0]) + epsilon and (
                min(start[1], end[1]) - epsilon <= a[1] <= max(start[1], end[1]) + epsilon
            ):
                return True
        elif start_dist * end_dist < 0:
            t = start_dist / (start_dist - end_dist)
            points.append((start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1])))
        for point in points:
            delta = difference(point, a)
            along = (delta[0] * direction[0] + delta[1] * direction[1]) / length
            if -epsilon <= along <= length + epsilon:
                return True
    return False


def _halfplane(subject: Polygon, a: Point, b: Point, sign: int) -> Polygon:
    if not subject:
        return ()
    direction = difference(b, a)
    result = []
    before = subject[-1]
    d_before = sign * cross(direction, difference(before, a))
    for point in subject:
        d_point = sign * cross(direction, difference(point, a))
        if (d_before >= 0) != (d_point >= 0):
            fraction = d_before / (d_before - d_point)
            result.append((before[0] + fraction * (point[0] - before[0]),
                           before[1] + fraction * (point[1] - before[1])))
        if d_point >= 0:
            result.append(point)
        before, d_before = point, d_point
    # Keep exact duplicates from making later edge and area calculations noisy.
    points = tuple(p for n, p in enumerate(result) if n == 0 or p != result[n - 1])
    return points[:-1] if len(points) > 1 and points[0] == points[-1] else points


def intersection(subject: Polygon, clip: Polygon) -> Polygon:
    """Intersect a convex subject with a convex clip of either winding."""
    if area(clip) <= AREA_EPS:
        return ()
    for a, b in edges(_ccw(clip)):
        subject = _halfplane(subject, a, b, 1)
        if area(subject) <= AREA_EPS:
            return ()
    return subject


def _subtract(subject: Polygon, opaque: Polygon) -> list[Polygon]:
    if not intersection(subject, opaque):
        return [subject]
    remainder = []
    for a, b in edges(_ccw(opaque)):
        outside = _halfplane(subject, a, b, -1)
        if area(outside) > AREA_EPS:
            remainder.append(outside)
        subject = _halfplane(subject, a, b, 1)
        if area(subject) <= AREA_EPS:
            break
    return remainder


class GeometryLimit(ValueError):
    """Trusted template outside the supported finite clipping arrangement."""


def visible_fraction(tile: Polygon, masks: tuple[Polygon, ...], view_bounds: Bounds) -> float:
    original = area(tile)
    if original <= AREA_EPS:
        return 0.0
    initial = intersection(tile, rectangle(view_bounds))
    if not initial:
        return 0.0
    fragments = [initial]
    for mask in masks:
        fragments = [piece for fragment in fragments for piece in _subtract(fragment, mask)]
        if len(fragments) > MAX_FRAGMENTS:
            raise GeometryLimit("too many visible fragments")
        if not fragments:
            return 0.0
    return min(1.0, max(0.0, fsum(map(area, fragments)) / original))


def validate_template(template: Template) -> None:
    """Validate the trusted fixed configuration, not an agent-supplied fold graph."""
    panels = template.panels
    ids = {panel.id for panel in panels}
    if len(ids) != len(panels) or not panels:
        raise ValueError("template has missing or duplicate panels")
    print_region = rectangle(template.print_bounds)
    if area(print_region) <= AREA_EPS or area(rectangle(template.view_bounds)) <= AREA_EPS:
        raise ValueError("invalid template bounds")
    for i, panel in enumerate(panels):
        poly = _ccw(panel.polygon)
        if not contains(print_region, poly) or area(poly) <= AREA_EPS or any(
            cross(difference(b, a), difference(c, b)) <= 0
            for (a, b), (_, c) in pairwise(tuple(edges(poly)) + tuple(edges(poly))[:1])
        ):
            raise ValueError(f"template panel {panel.id} is not a strictly convex polygon in the print chart")
        for other in panels[:i]:
            if intersection(poly, other.polygon):
                raise ValueError(f"template panels {panel.id} and {other.id} overlap before folding")
        if panel.hinge is not None:
            r = reflection(panel.hinge)
            if any(hypot(*difference(r.point(p), p)) > 1e-8 for p in panel.hinge) or not (
                contains(poly, panel.hinge, 1e-8) and any(
                    other.id != panel.id and contains(other.polygon, panel.hinge, 1e-8) for other in panels
                )
            ):
                raise ValueError(f"template hinge of {panel.id} is not shared")
    if len({state.id for state in template.states}) != len(template.states):
        raise ValueError("duplicate fold state")
    for state in template.states:
        if len(state.poses) != len(ids) or {pose.panel for pose in state.poses} != ids:
            raise ValueError(f"incomplete fold state: {state.id}")
        template.surfaces(state.id)
