"""Immutable material charts and camera model for the PaperFold envelope."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

type Point = tuple[float, float]
type Polygon = tuple[Point, ...]
type Bounds = tuple[float, float, float, float]


@dataclass(frozen=True)
class Affine:
    """x' = a*x + b*y + tx; y' = c*x + d*y + ty."""

    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 1.0
    tx: float = 0.0
    ty: float = 0.0

    def point(self, p: Point) -> Point:
        x, y = p
        return (self.a * x + self.b * y + self.tx, self.c * x + self.d * y + self.ty)

    def polygon(self, polygon: Polygon) -> Polygon:
        return tuple(map(self.point, polygon))

    def compose(self, inner: Affine) -> Affine:
        """Apply inner first, then self."""
        x, y = self.point((inner.tx, inner.ty))
        return Affine(
            self.a * inner.a + self.b * inner.c,
            self.a * inner.b + self.b * inner.d,
            self.c * inner.a + self.d * inner.c,
            self.c * inner.b + self.d * inner.d,
            x,
            y,
        )

    def inverse(self) -> Affine:
        det = self.a * self.d - self.b * self.c
        if det == 0:
            raise ValueError("singular chart transform")
        a, b, c, d = self.d / det, -self.b / det, -self.c / det, self.a / det
        return Affine(a, b, c, d, -a * self.tx - b * self.ty, -c * self.tx - d * self.ty)


def reflection(hinge: tuple[Point, Point]) -> Affine:
    """Reflect in the affine line through the two endpoints of the hinge."""
    (x, y), (u, v) = hinge
    dx, dy = u - x, v - y
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        raise ValueError("zero-length fold hinge")
    a, b = 2 * dx * dx / length_sq - 1, 2 * dx * dy / length_sq
    d = 2 * dy * dy / length_sq - 1
    return Affine(a, b, b, d, x - a * x - b * y, y - b * x - d * y)


@dataclass(frozen=True)
class Panel:
    id: str
    polygon: Polygon
    hinge: tuple[Point, Point] | None = None


@dataclass(frozen=True)
class Pose:
    panel: str
    angle: int


@dataclass(frozen=True)
class FoldState:
    id: str
    poses: tuple[Pose, ...]  # from farthest to nearest, relative to the camera


@dataclass(frozen=True)
class Surface:
    panel: str
    projection: Affine
    polygon: Polygon
    print_visible: bool


class PrintTemplate(Protocol):
    """Geometry needed by the shared print-layer parser and verifier."""

    @property
    def id(self) -> str: ...

    @property
    def panels(self) -> tuple[Panel, ...]: ...

    @property
    def print_bounds(self) -> Bounds: ...

    @property
    def view_bounds(self) -> Bounds: ...

    def surfaces(self, state_id: str) -> tuple[Surface, ...]: ...


@dataclass(frozen=True)
class Template:
    id: str
    panels: tuple[Panel, ...]
    states: tuple[FoldState, ...]
    camera: Affine
    print_bounds: Bounds  # xmin, ymin, xmax, ymax in the unfolded chart U
    view_bounds: Bounds  # xmin, ymin, xmax, ymax in the observation chart V

    def surfaces(self, state_id: str) -> tuple[Surface, ...]:
        states = {state.id: state for state in self.states}
        panels = {panel.id: panel for panel in self.panels}
        surfaces = []
        for pose in states[state_id].poses:
            panel = panels[pose.panel]
            if pose.angle == 0:
                flattened = Affine()
            elif pose.angle == 180 and panel.hinge is not None:
                flattened = reflection(panel.hinge)
            else:
                raise ValueError("V0 supports only 0° and a 180° fold about a hinge")
            projection = self.camera.compose(flattened)
            # Chart parity is not the physical side of the sheet. A re-expression
            # of U/V can reverse handedness without making the opaque paper transparent.
            surfaces.append(Surface(panel.id, projection, projection.polygon(panel.polygon), pose.angle == 180))
        return tuple(surfaces)


PANELS = (
    Panel("base", ((0, 0), (100, 0), (100, 70), (0, 70))),
    Panel("left", ((0, 12), (0, 58), (-30, 52), (-30, 18)), ((0, 12), (0, 58))),
    Panel("right", ((100, 12), (130, 18), (130, 52), (100, 58)), ((100, 12), (100, 58))),
    Panel("bottom", ((5, 70), (95, 70), (85, 112), (15, 112)), ((5, 70), (95, 70))),
    Panel("top", ((5, 0), (95, 0), (85, -42), (15, -42)), ((5, 0), (95, 0))),
)
CLOSED = FoldState("closed", tuple(Pose(panel.id, 180 if panel.hinge else 0) for panel in PANELS))
OPEN = FoldState("open", CLOSED.poses[:-1] + (Pose("top", 0),))
ENVELOPE_V1 = Template("envelope-v1", PANELS, (CLOSED, OPEN), Affine(a=-1, tx=100), (-30, -42, 130, 112), (0, 0, 100, 70))


EDGE_TEMPLATE_ID = "envelope-edge-v1"
EDGE_PRINT_BOUNDS: Bounds = (-30, -74, 130, 112)


def edge_template(left_depth: int, right_depth: int) -> Template:
    """Change only the top tip; depths are ordered by closed-view x=15,85."""
    if (type(left_depth) is not int or type(right_depth) is not int
            or left_depth + right_depth not in (66, 68, 102, 104)
            or abs(right_depth - left_depth) not in (36, 38, 40, 42)):
        raise ValueError("invalid PaperFold edge depths")
    # U-to-closed-V is (100-x,-y) on this flap. Hinge and x endpoints
    # remain fixed, creating a convex quadrilateral in the enlarged U chart.
    top = replace(PANELS[-1], polygon=((5, 0), (95, 0), (85, -left_depth), (15, -right_depth)))
    return replace(ENVELOPE_V1, id=EDGE_TEMPLATE_ID, panels=PANELS[:-1] + (top,), print_bounds=EDGE_PRINT_BOUNDS)


def edge_depths(template: Template) -> tuple[int, int]:
    """Extract a supported template's parameters; reject other typed geometry."""
    if template.id != EDGE_TEMPLATE_ID or not template.panels or len(template.panels[-1].polygon) != 4:
        raise ValueError("not a supported PaperFold edge template")
    left, right = (-point[1] for point in template.panels[-1].polygon[2:])
    if type(left) is not int or type(right) is not int or template != edge_template(left, right):
        raise ValueError("not a supported PaperFold edge template")
    return left, right


AREA_TEMPLATE_ID = "envelope-area-v1"


def area_template(left_depth: int, right_depth: int) -> Template:
    """Steeper closing edge, ordered by closed-view tip x=22,78."""
    if (type(left_depth) is not int or type(right_depth) is not int
            or left_depth + right_depth not in (88, 90, 92)
            or abs(right_depth - left_depth) not in (48, 50, 52, 54)):
        raise ValueError("invalid PaperFold area depths")
    # The narrower free tip makes the slope steep enough for a corner
    # to be clipped at the assigned 20% and 80% visibility targets.
    top = replace(PANELS[-1], polygon=((5, 0), (95, 0), (78, -left_depth), (22, -right_depth)))
    return replace(ENVELOPE_V1, id=AREA_TEMPLATE_ID, panels=PANELS[:-1] + (top,), print_bounds=EDGE_PRINT_BOUNDS)


def area_depths(template: Template) -> tuple[int, int]:
    """Extract depths only from a supported area template."""
    if template.id != AREA_TEMPLATE_ID or not template.panels or len(template.panels[-1].polygon) != 4:
        raise ValueError("not a supported PaperFold area template")
    left, right = (-point[1] for point in template.panels[-1].polygon[2:])
    if type(left) is not int or type(right) is not int or template != area_template(left, right):
        raise ValueError("not a supported PaperFold area template")
    return left, right


CONTRAST_TEMPLATE_ID = "envelope-contrast-v1"
CONTRAST_PRINT_BOUNDS: Bounds = (-30, -90, 130, 112)


def contrast_template(left_depth: int, right_depth: int) -> Template:
    """Use one of two disjoint slopes, ordered by closed-view tip x=22,78."""
    if type(left_depth) is not int or type(right_depth) is not int:
        raise ValueError("invalid PaperFold contrast depths")
    total = left_depth + right_depth
    span = abs(right_depth - left_depth)
    shallow = total in (82, 86, 90) and span in (4, 6, 8, 10)
    steep = total in (116, 118, 120) and span in (56, 58)
    if not (shallow or steep):
        raise ValueError("invalid PaperFold contrast depths")
    tips = ((78, -left_depth), (22, -right_depth))
    top = replace(PANELS[-1], polygon=((5, 0), (95, 0), *tips))
    return replace(ENVELOPE_V1, id=CONTRAST_TEMPLATE_ID, panels=PANELS[:-1] + (top,), print_bounds=CONTRAST_PRINT_BOUNDS)


def contrast_depths(template: Template) -> tuple[int, int]:
    """Extract depths only from a supported contrast template."""
    if template.id != CONTRAST_TEMPLATE_ID or not template.panels or len(template.panels[-1].polygon) != 4:
        raise ValueError("not a supported PaperFold contrast template")
    left, right = (-point[1] for point in template.panels[-1].polygon[2:])
    if type(left) is not int or type(right) is not int or template != contrast_template(left, right):
        raise ValueError("not a supported PaperFold contrast template")
    return left, right
