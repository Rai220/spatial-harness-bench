"""Grade the two PF04 print strips in local windows and across the assembled seam."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from math import atan2, degrees, dist, hypot

from .geometry import cross, difference
from .model import Instance, SeamRequirement
from .pf04_layout import BoxLayout
from .rigid import Point3, rotation_about
from .svg import SVGError, _element, _number, _required, _SEPARATOR, _viewport, _XML_SPACE, _xml
from .template import Point, Polygon
from .verifier import COMPARE_EPS, Verdict, check_names, format_failure

FILL = "#2166ac"
FACE_IDS = ("east", "bottom")
_EDGE_EPS = 1e-6
_SIZE_TOL = 0.02 + COMPARE_EPS


@dataclass(frozen=True)
class _Strip:
    seam_cap: Point
    interior_cap: Point


class _GeometryError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _box(instance: Instance) -> tuple[BoxLayout, SeamRequirement]:
    if not isinstance(instance.template, BoxLayout) or instance.seam is None:
        raise ValueError("PF04 requires a box layout and both local seam windows")
    return instance.template, instance.seam


def _polygons(data: bytes, layout: BoxLayout) -> dict[str, Polygon]:
    root = _xml(data)
    _element(root, "svg", {"width", "height", "viewBox"})
    tokens = _SEPARATOR.split(_required(root, "viewBox").strip(_XML_SPACE))
    expected = tuple(Decimal(str(value)) for value in _viewport(layout))
    if len(tokens) != 4 or tuple(map(_number, tokens)) != expected:
        raise SVGError("invalid_svg", "viewBox does not match the box net viewport")
    for attr, dimension in zip(("width", "height"), expected[2:], strict=True):
        value = _required(root, attr).strip(_XML_SPACE)
        if not value.endswith("mm") or _number(value[:-2]) != dimension:
            raise SVGError("invalid_svg", f"{attr} must be {dimension}mm")

    ids = {f"{face}-ink": face for face in FACE_IDS}
    xmin, ymin, xmax, ymax = map(Decimal, layout.print_bounds)
    polygons: dict[str, Polygon] = {}
    for node in root:
        _element(node, "polygon", {"id", "fill", "points"})
        if len(node):
            raise SVGError("unsupported_svg", "polygon must not contain elements")
        marker = _required(node, "id", "unexpected_marker")
        if marker not in ids or ids[marker] in polygons:
            raise SVGError("unexpected_marker", "expected distinct east-ink and bottom-ink polygons")
        if _required(node, "fill", "unexpected_marker").strip(_XML_SPACE).lower() != FILL:
            raise SVGError("unexpected_marker", f"{marker} must have fill {FILL}")
        tokens = _SEPARATOR.split(_required(node, "points").strip(_XML_SPACE))
        if len(tokens) != 8:
            raise SVGError("invalid_svg", "polygon points must contain exactly four coordinate pairs")
        coords = tuple(map(_number, tokens))
        points = tuple(zip(coords[::2], coords[1::2], strict=True))
        if any(not (xmin <= x <= xmax and ymin <= y <= ymax) for x, y in points):
            raise SVGError("invalid_svg", "polygon vertices must be inside the print viewport")
        polygons[ids[marker]] = tuple((float(x), float(y)) for x, y in points)
    if polygons.keys() != set(FACE_IDS):
        raise SVGError("unexpected_marker", "answer must contain both ink polygons")
    return polygons


def _local_strip(polygon: Polygon, face: str, layout: BoxLayout) -> _Strip:
    panel = next(p for p in layout.panels if p.id == face)
    xs, ys = zip(*panel.polygon, strict=True)
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    if any(not (min_x - _EDGE_EPS <= x <= max_x + _EDGE_EPS
                and min_y - _EDGE_EPS <= y <= max_y + _EDGE_EPS) for x, y in polygon):
        raise _GeometryError("strip_outside_face", f"{face}-ink leaves its assigned face")
    turns = tuple(cross(difference(polygon[(i + 1) % 4], polygon[i]),
                        difference(polygon[(i + 2) % 4], polygon[(i + 1) % 4])) for i in range(4))
    if not (all(turn > COMPARE_EPS for turn in turns) or all(turn < -COMPARE_EPS for turn in turns)):
        raise _GeometryError("wrong_strip_shape", f"{face}-ink must be a cyclic convex quadrilateral")

    seam_cap = tuple(p for p in polygon if abs(p[0] - max_x) <= _EDGE_EPS)
    inner_cap = tuple(p for p in polygon if abs(p[0] - max_x) > _EDGE_EPS)
    if len(seam_cap) != 2:
        raise _GeometryError("wrong_strip_shape", f"{face}-ink must have a cap on its right cut edge")
    for first, second in (seam_cap, inner_cap):
        if abs(first[0] - second[0]) > _EDGE_EPS or abs(abs(first[1] - second[1]) - 1) > _SIZE_TOL:
            raise _GeometryError("wrong_strip_shape", f"{face}-ink caps must be vertical and 1 mm long")
    cap: Point = ((seam_cap[0][0] + seam_cap[1][0]) / 2, (seam_cap[0][1] + seam_cap[1][1]) / 2)
    inner: Point = ((inner_cap[0][0] + inner_cap[1][0]) / 2, (inner_cap[0][1] + inner_cap[1][1]) / 2)
    if abs(cap[0] - inner[0] - 4) > _SIZE_TOL or abs(abs(cap[1] - inner[1]) - 1) > _SIZE_TOL:
        raise _GeometryError("wrong_strip_shape", f"{face}-ink requires 4 mm cap separation and 1 mm absolute drift")
    return _Strip(cap, inner)


def _world_point(point: Point, face: str, layout: BoxLayout) -> Point3:
    return layout.pose(face).point((*point, 0))


def _direction(a: Point3, b: Point3) -> Point3:
    return b[0] - a[0], b[1] - a[1], b[2] - a[2]


def _angle(a: Point3, b: Point3) -> float:
    ax, ay, az = a
    bx, by, bz = b
    magnitude = hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
    return degrees(atan2(magnitude, ax * bx + ay * by + az * bz))


def _within(t: float, limits: tuple[float, float]) -> bool:
    return limits[0] - COMPARE_EPS <= t <= limits[1] + COMPARE_EPS


def verify_box(instance: Instance, data: bytes | None) -> Verdict:
    """Grade strip shape, local placement, and separate seam position and direction."""
    layout, seam = _box(instance)
    if data is None:
        return format_failure("missing_answer", "Submit answer.svg using the PF04 strip format.", task=instance.task)
    try:
        polygons = _polygons(data, layout)
    except SVGError as exc:
        return format_failure(exc.code, str(exc), task=instance.task)
    checks: dict[str, bool | None] = dict.fromkeys(check_names(instance.task))
    checks["format_valid"] = True
    try:
        east, bottom = (_local_strip(polygons[face], face, layout) for face in FACE_IDS)
    except _GeometryError as exc:
        checks["geometry_valid"] = False
        return Verdict(False, checks, (exc.code,), detail=str(exc),
                       unassessed={key: "invalid_placement" for key in checks if checks[key] is None})
    checks["geometry_valid"] = True

    e_end = _world_point(east.seam_cap, "east", layout)
    b_end = _world_point(bottom.seam_cap, "bottom", layout)
    e_dir = _direction(_world_point(east.interior_cap, "east", layout), e_end)
    b_dir = _direction(b_end, _world_point(bottom.interior_cap, "bottom", layout))
    # Compare an incoming east tangent with the outgoing bottom tangent
    # after rotating the latter onto the east plane around the shared seam (+Y).
    unfold = rotation_about((layout.length, 0, 0), (layout.length, layout.width, 0), -90)
    angle = _angle(e_dir, unfold.vector(b_dir))
    gap = dist(e_end, b_end)
    e_local, b_local = _within(e_end[1], seam.east_window), _within(b_end[1], seam.bottom_window)
    checks.update(position_correct=e_local and b_local, seam_position_correct=gap <= 0.10 + COMPARE_EPS,
                  seam_tangent_correct=angle <= 3 + COMPARE_EPS)
    codes = tuple(code for ok, code in (
        (checks["position_correct"], "wrong_local_window"),
        (checks["seam_position_correct"], "wrong_seam_position"),
        (checks["seam_tangent_correct"], "wrong_seam_tangent"),
    ) if not ok)
    measurements = {
        "east_cap_W": e_end,
        "bottom_cap_W": b_end,
        "east_t_in_window": e_local,
        "bottom_t_in_window": b_local,
        "gap_mm": gap,
        "unfolded_angle_degrees": angle,
    }
    return Verdict(not codes, checks, codes, seam_measurements=measurements)


def preview_box(instance: Instance, data: bytes, state: str = "seam") -> bytes:
    """Develop the east and bottom faces onto one schematic with common t along y."""
    if state != "seam":
        raise ValueError("PF04 has only the seam preview")
    layout, _ = _box(instance)
    polygons = _polygons(data, layout)
    length, width, height = layout.length, layout.width, layout.height
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-height-1} -1 {height+length+2} {width+2}">',
        f'<rect x="{-height}" y="0" width="{height}" height="{width}" fill="#f5f5f5" stroke="#333" stroke-width=".1"/>',
        f'<rect x="0" y="0" width="{length}" height="{width}" fill="#f5f5f5" stroke="#333" stroke-width=".1"/>',
        f'<line x1="0" x2="0" y1="0" y2="{width}" stroke="#333" stroke-width=".2" stroke-dasharray=".5 .5"/>',
    ]
    for face in FACE_IDS:
        points = []
        for point in polygons[face]:
            x, y, z = _world_point(point, face, layout)
            developed_x = -z if face == "east" else length - x
            points.append(f"{developed_x:.9g},{y:.9g}")
        lines.append(f'<polygon id="{face}-ink" fill="{FILL}" points="{" ".join(points)}"/>')
    return ("\n".join([*lines, "</svg>"]) + "\n").encode()
