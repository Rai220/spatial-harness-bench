"""Immutable material chart and camera model for the PaperFold V0 envelope."""

from __future__ import annotations

from dataclasses import dataclass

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
