"""Read only the candidate's print layer; grade targets in trusted fold states."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations

from .depth import nearer_mask, projected_visible_fraction
from .geometry import AREA_EPS, area, contains, cross, difference, intersection, rectangle, touches_segment, visible_fraction
from .model import PF03_TASK, PF04_TASK, PF05_TASK, PF06_TASK, PF07_TASK, Instance, Requirement
from .svg import PALETTES, Rect, SVGError, parse_answer
from .template import Point, Surface
from .views import DepthSurface

type Layer = dict[str, dict[str, Rect]]

CHECKS = (
    "format_valid",
    "geometry_valid",
    "position_correct",
    "orientation_correct",
    "chirality_correct",
    "print_side_correct",
    "visibility_closed_correct",
    "visibility_open_correct",
)
FRACTION_EPS = 1e-9
COMPARE_EPS = 1e-10


def check_names(task: str | None = None) -> tuple[str, ...]:
    if task == PF03_TASK:
        return (*CHECKS[:-2], "visibility_top_correct", "visibility_bottom_correct")
    if task == PF04_TASK:
        return ("format_valid", "geometry_valid", "position_correct", "seam_position_correct", "seam_tangent_correct")
    if task == PF05_TASK:
        return (*CHECKS[:-2], *(f"visibility_{state}_correct" for state in ("aperture-a", "aperture-b", "reveal")))
    if task == PF06_TASK:
        return ("format_valid", "geometry_valid", "color_petal-back_correct", "color_final-front_correct",
                "color_final-rear_correct")
    if task == PF07_TASK:
        return ("format_valid", "flat_geometry_valid", "cut_lines_correct", "stock_fit_correct", "cut_area_correct",
                "assembled_dimensions_correct", "seams_and_tabs_correct", "print_correct")
    return CHECKS


@dataclass(frozen=True)
class Observation:
    marker: str
    state: str
    panel: str
    required_visible: bool
    print_visible: bool
    centers: dict[str, Point]
    visible_fractions: dict[str, float]
    allowed_visible_fraction: tuple[float, float]
    occluders: tuple[str, ...]
    position_error: float | None
    axis_errors: dict[str, float]
    chirality: int | None
    target_chirality: int | None
    visibility_roles: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Verdict:
    passed: bool
    checks: dict[str, bool | None]
    codes: tuple[str, ...]
    observations: tuple[Observation, ...] = ()
    detail: str | None = None
    unassessed: dict[str, str] | None = None
    seam_measurements: dict | None = None
    color_measurements: dict | None = None

    def as_dict(self) -> dict:
        result = asdict(self)
        for optional in ("seam_measurements", "color_measurements"):
            if result[optional] is None:
                del result[optional]  # Preserve previous result shapes.
        for item in result["observations"]:
            if item["visibility_roles"] is None:
                del item["visibility_roles"]  # Legacy observations apply to all three tiles.
        return {**result, "score": int(self.passed), "max_score": 1,
                "status": "passed" if self.passed else "agent_error",
                "code": self.codes[0] if self.codes else "accepted"}


def format_failure(code: str, detail: str, *, task: str | None = None) -> Verdict:
    checks: dict[str, bool | None] = dict.fromkeys(check_names(task))
    checks["format_valid"] = False
    return Verdict(False, checks, (code,), detail=detail,
                   unassessed={k: "unreadable_answer" for k in checks if k != "format_valid"})


def verify(instance: Instance, data: bytes | None) -> Verdict:
    if instance.task == PF06_TASK:
        from .pf06_grade import verify_crane

        return verify_crane(instance, data)
    if instance.task == PF07_TASK:
        from .pf07_grade import verify_construction

        return verify_construction(instance, data)
    if instance.task == PF04_TASK:
        from .pf04_grade import verify_box

        return verify_box(instance, data)
    if data is None:
        return format_failure("missing_answer", "Submit answer.svg using the published SVG subset.", task=instance.task)
    try:
        markers = parse_answer(data, instance.template, instance.markers, instance.tolerances)
    except SVGError as exc:
        return format_failure(exc.code, str(exc), task=instance.task)
    return evaluate(instance, markers)


def _locate(instance: Instance, answer: Layer) -> tuple[dict[str, str], tuple[str, ...]]:
    panels = instance.template.panels
    eps = instance.tolerances.containment
    ownership = {}
    codes = []
    for marker in instance.markers:
        tiles = answer[marker].values()
        if any(touches_segment(tile.polygon, panel.hinge, eps)
               for panel in panels if panel.hinge is not None for tile in tiles):
            codes.append("crosses_hinge")
            continue
        owners = [
            panel.id for panel in panels
            if all(contains(panel.polygon, tile.polygon, eps) for tile in tiles)
        ]
        if len(owners) == 1:
            ownership[marker] = owners[0]
        elif all(
            any(contains(panel.polygon, tile.polygon, eps) for panel in panels)
            or sum(area(intersection(tile.polygon, panel.polygon)) for panel in panels) >= area(tile.polygon) - eps
            for tile in tiles
        ):
            codes.append("crosses_hinge")
        else:
            codes.append("outside_panel")
    all_tiles = [tile for marker in answer.values() for tile in marker.values()]
    if any(area(intersection(a.polygon, b.polygon)) > AREA_EPS for a, b in combinations(all_tiles, 2)):
        codes.append("overlapping_tiles")
    return ownership, tuple(dict.fromkeys(codes))


def _state_surfaces(instance: Instance, state: str) -> tuple[Surface, ...]:
    return instance.template.surfaces(state)


def _sign(value: float) -> int:
    if abs(value) <= AREA_EPS:
        return 0
    return 1 if value > 0 else -1


def _maximum_error(a: Point, b: Point) -> float:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _observe(instance: Instance, requirement: Requirement, tiles: dict[str, Rect],
             panel: str, surfaces: tuple[Surface, ...]) -> Observation:
    index = next(i for i, surface in enumerate(surfaces) if surface.panel == panel)
    carrier = surfaces[index]
    upper = surfaces[index + 1:]
    masks = tuple(surface.polygon for surface in upper)
    centers = {role: carrier.projection.point(tile.center) for role, tile in tiles.items()}
    polygons = {role: carrier.projection.polygon(tile.polygon) for role, tile in tiles.items()}
    viewport = rectangle(instance.template.view_bounds)
    clips = tuple(intersection(polygon, viewport) for polygon in polygons.values())
    if isinstance(carrier, DepthSurface):
        depth = carrier.depth
        candidates = tuple((s.panel, opaque) for s in surfaces
                           if s.panel != carrier.panel and isinstance(s, DepthSurface)
                           and (opaque := s.opaque_projection()) is not None)
        occluders = tuple(name for name, opaque in candidates
                          if depth is not None and any(nearer_mask(clip, depth, carrier.layer, opaque) for clip in clips))
        depth_masks = tuple(opaque for _, opaque in candidates)
        fractions = {
            role: projected_visible_fraction(polygon, depth, carrier.layer, depth_masks, instance.template.view_bounds)
            if carrier.print_visible and depth is not None else 0.0
            for role, polygon in polygons.items()
        }
    else:
        occluders = tuple(surface.panel for surface in upper
                          if any(area(intersection(clip, surface.polygon)) > AREA_EPS for clip in clips))
        fractions = {
            role: visible_fraction(polygon, masks, instance.template.view_bounds) if carrier.print_visible else 0.0
            for role, polygon in polygons.items()
        }
    position_error = None
    axis_errors = {}
    actual_sign = target_sign = None
    center = centers["origin"]
    if requirement.anchor is not None:
        position_error = _maximum_error(center, requirement.anchor)
    elif requirement.anchor_window is not None:
        xmin, ymin, xmax, ymax = requirement.anchor_window
        x, y = center
        position_error = max(0.0, xmin - x, x - xmax, ymin - y, y - ymax)
    if position_error is not None:
        u, v = difference(centers["x-tip"], center), difference(centers["y-tip"], center)
        if requirement.x_axis is None or requirement.y_axis is None:
            raise ValueError("a pose target must have both axes")
        axis_errors = {"x": _maximum_error(u, requirement.x_axis), "y": _maximum_error(v, requirement.y_axis)}
        actual_sign = _sign(cross(u, v))
        target_sign = _sign(cross(requirement.x_axis, requirement.y_axis))
    band = requirement.origin_visible_fraction_range
    allowed = band if band is not None else (
        (instance.tolerances.minimum_visible, 1.0) if requirement.visible else (0.0, instance.tolerances.maximum_hidden)
    )
    return Observation(requirement.marker, requirement.state, panel, requirement.visible, carrier.print_visible,
                       centers, fractions, allowed, occluders, position_error, axis_errors, actual_sign, target_sign,
                       ("origin",) if band is not None else None)


def evaluate(instance: Instance, markers: Layer) -> Verdict:
    """Grade a normalized layer. Reframed internal fixtures bypass SVG parsing here."""
    if set(markers) != set(instance.markers) or any(set(markers[key]) != set(PALETTES[key]) for key in markers):
        return format_failure("unexpected_marker", "The submission must contain exactly the requested markers.",
                              task=instance.task)
    owners, geometry_codes = _locate(instance, markers)
    checks: dict[str, bool | None] = dict.fromkeys(check_names(instance.task))
    checks.update(format_valid=True, geometry_valid=not geometry_codes)
    if geometry_codes:
        return Verdict(False, checks, geometry_codes,
                       unassessed={k: "invalid_placement" for k, ok in checks.items() if ok is None})
    evidence = []
    codes = []
    states = {req.state: _state_surfaces(instance, req.state) for req in instance.requirements}
    tol = instance.tolerances

    def record(key: str, result: bool, code: str) -> None:
        checks[key] = (checks[key] is not False) and result
        if not result and code not in codes:
            codes.append(code)

    for req in instance.requirements:
        seen = _observe(instance, req, markers[req.marker], owners[req.marker], states[req.state])
        evidence.append(seen)
        if req.visible:
            record("print_side_correct", seen.print_visible, "wrong_side")
        if seen.position_error is not None:
            # Exact point targets have an absolute tolerance; a window is
            # already the full permitted region, with only roundoff slack.
            tolerance = 0.0 if req.anchor_window is not None else tol.position
            record("position_correct", seen.position_error <= tolerance + COMPARE_EPS, "wrong_position")
            record("chirality_correct", seen.chirality != 0 and seen.chirality == seen.target_chirality, "mirrored")
            record("orientation_correct", all(err <= tol.axis + COMPARE_EPS for err in seen.axis_errors.values()),
                   "wrong_orientation")
        if req.origin_visible_fraction_range is not None:
            lower, upper = seen.allowed_visible_fraction
            fraction = seen.visible_fractions["origin"]
            record(f"visibility_{req.state}_correct", lower - FRACTION_EPS <= fraction <= upper + FRACTION_EPS,
                   "wrong_visibility_fraction")
        elif req.visible:
            record(f"visibility_{req.state}_correct",
                   all(fraction + FRACTION_EPS >= tol.minimum_visible for fraction in seen.visible_fractions.values()),
                   "wrong_side" if not seen.print_visible else "occluded")
        else:
            record(f"visibility_{req.state}_correct",
                   all(fraction <= tol.maximum_hidden + FRACTION_EPS for fraction in seen.visible_fractions.values()),
                   "visible_when_hidden")
    return Verdict(not codes, checks, tuple(codes), tuple(evidence),
                   unassessed={key: "not_applicable" for key, value in checks.items() if value is None})
