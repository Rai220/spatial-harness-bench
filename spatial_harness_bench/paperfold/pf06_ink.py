"""Scoreable paint fragments of one planar layer in the trusted crane views."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
from math import fsum

from .depth import OpaqueProjection, projected_visible_fragments
from .geometry import AREA_EPS, area, contains, cross, difference, intersection
from .svg import SVGError, _SEPARATOR, _XML_SPACE, _element, _number, _required, _viewport, _xml
from .template import Polygon, PrintTemplate
from .views import DepthSurface

PALETTE = ("#e53935", "#1769c2", "#11804d", "#f59d0a", "#7b46ae", "#795548")
_MAX_PAINT = 16
_MEASUREMENT_EPS = 1e-10


@dataclass(frozen=True)
class Paint:
    color: str
    polygon: Polygon


@dataclass(frozen=True)
class ColorMeasurement:
    coverage: float | None
    leakage: float
    target_area: float
    visible_area: float
    inside_area: float


def _strictly_convex(polygon: Polygon) -> bool:
    if len(set(polygon)) != len(polygon) or not contains(polygon, polygon, _MEASUREMENT_EPS):
        return False
    # The all-vertices half-plane check above rejects self-crossing stars;
    # this turn check additionally excludes redundant collinear vertices.
    turns = [cross(difference(b, a), difference(c, b))
             for a, b, c in zip(polygon, polygon[1:] + polygon[:1], polygon[2:] + polygon[:2], strict=True)]
    return all(t > AREA_EPS for t in turns) or all(t < -AREA_EPS for t in turns)


def parse_paint(data: bytes, template: PrintTemplate) -> tuple[Paint, ...]:
    root = _xml(data)
    _element(root, "svg", {"width", "height", "viewBox"})
    expected = tuple(Decimal(str(value)) for value in _viewport(template))
    nums = _SEPARATOR.split(_required(root, "viewBox").strip(_XML_SPACE))
    if len(nums) != 4 or tuple(map(_number, nums)) != expected:
        raise SVGError("invalid_svg", "viewBox does not match the original sheet")
    for attr, size in zip(("width", "height"), expected[2:], strict=True):
        value = _required(root, attr).strip(_XML_SPACE)
        if not value.endswith("mm") or _number(value[:-2]) != size:
            raise SVGError("invalid_svg", f"{attr} must be {size}mm")
    if not 1 <= len(root) <= _MAX_PAINT:
        raise SVGError("invalid_svg", f"expected 1–{_MAX_PAINT} paint polygons")
    xmin, ymin, xmax, ymax = (Decimal(str(v)) for v in template.print_bounds)
    paint = []
    for node in root:
        _element(node, "polygon", {"points", "fill"})
        if len(node):
            raise SVGError("unsupported_svg", "paint polygon must not have children")
        color = _required(node, "fill").strip(_XML_SPACE).lower()
        if color not in PALETTE:
            raise SVGError("unexpected_color", "paint color is not in the published palette")
        tokens = _SEPARATOR.split(_required(node, "points").strip(_XML_SPACE))
        if not 6 <= len(tokens) <= 32 or len(tokens) % 2:
            raise SVGError("invalid_svg", "paint polygons need 3–16 coordinate pairs")
        coords = tuple(map(_number, tokens))
        bounds = tuple(zip(coords[::2], coords[1::2], strict=True))
        if any(not (xmin <= x <= xmax and ymin <= y <= ymax) for x, y in bounds):
            raise SVGError("paint_outside_sheet", "paint polygon leaves the original sheet")
        polygon = tuple((float(x), float(y)) for x, y in bounds)
        if not _strictly_convex(polygon):
            raise SVGError("invalid_paint_polygon", "paint requires a strictly convex polygon in cyclic order")
        paint.append(Paint(color, polygon))
    if any(area(intersection(a.polygon, b.polygon)) > AREA_EPS for a, b in combinations(paint, 2)):
        raise SVGError("overlapping_paint", "paint polygons may touch but not overlap")
    return tuple(paint)


def projected_paint(template: PrintTemplate, paint: tuple[Paint, ...], state: str) -> dict[str, tuple[Polygon, ...]]:
    """Split at U material boundaries, then project and subtract opaque paper."""
    surfaces = template.surfaces(state)
    depth_surfaces = [s for s in surfaces if isinstance(s, DepthSurface)]
    if len(depth_surfaces) != len(surfaces):
        raise ValueError("color evaluation requires an explicit camera depth for each material face")
    panels = {p.id: p.polygon for p in template.panels}
    opaque: dict[str, OpaqueProjection] = {}
    for surface in depth_surfaces:
        if (projection := surface.opaque_projection()) is not None:
            opaque[surface.panel] = projection
    result: defaultdict[str, list[Polygon]] = defaultdict(list)
    for surface in depth_surfaces:
        if not surface.print_visible or surface.depth is None:
            continue
        masks = tuple(p for panel, p in opaque.items() if panel != surface.panel)
        for item in paint:
            on_face = intersection(item.polygon, panels[surface.panel])
            if not on_face:
                continue
            tile = surface.projection.polygon(on_face)
            result[item.color].extend(projected_visible_fragments(tile, surface.depth, surface.layer, masks,
                                                                 template.view_bounds))
    return {color: tuple(polygons) for color, polygons in result.items()}


def measure_color(visible: tuple[Polygon, ...], target: Polygon | None) -> ColorMeasurement:
    """Measure against one visible target zone; None means nowhere allowed."""
    visible_area = fsum(map(area, visible))
    target_area = area(target) if target is not None else 0.0
    if target is not None:
        if target_area <= AREA_EPS:
            raise ValueError("an obligatory color needs a nonempty target zone")
        inside_area = fsum(area(intersection(poly, target)) for poly in visible)
        coverage = min(1.0, inside_area / target_area)
    else:
        inside_area, coverage = 0.0, None
    leakage = max(0.0, 1 - inside_area / visible_area) if visible_area > AREA_EPS else 0.0
    return ColorMeasurement(coverage, leakage, target_area, visible_area, inside_area)
