"""Verify the three-dimensional assembly specified by a PF07 net."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, pairwise, product
from math import dist

from .fold_program import FoldProgram, FoldStep, Hinge
from .geometry import AREA_EPS, area, contains, intersection
from .pf07_svg import Net
from .rigid import Point3, Rigid, rotation_about
from .svg import Rect
from .template import Point, Polygon

_EPS = 1e-6  # millimetres; same tolerance throughout the assembly proof
_FACE_PLANES: dict[str, tuple[int, int, Point3]] = {
    # For each coordinate axis: lower or upper side, and outward normal.
    "west": (0, 0, (-1, 0, 0)),
    "east": (0, 1, (1, 0, 0)),
    "north": (1, 0, (0, -1, 0)),
    "south": (1, 1, (0, 1, 0)),
    "bottom": (2, 0, (0, 0, -1)),
    "top": (2, 1, (0, 0, 1)),
}

type Edge = tuple[Point, Point]
type Edge3 = tuple[Point3, Point3]
type SeamKey = frozenset[str]


class ConstructionError(ValueError):
    """A graded geometry failure, rather than a parser or infrastructure failure."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Assembly:
    """Canonical poses and already-verified full physical edges of the box."""

    poses: Mapping[str, Rigid]
    seams: Mapping[SeamKey, Edge3]
    hinged_seams: frozenset[SeamKey]
    dimensions: tuple[int, int, int]

    def pose(self, face_id: str) -> Rigid:
        return self.poses[face_id]


def _lift(p: Point) -> Point3:
    return p[0], p[1], 0


def _dot(a: Point3, b: Point3) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _cross(a: Point3, b: Point3) -> Point3:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _edges[T](points: tuple[T, ...]) -> tuple[tuple[T, T], ...]:
    return tuple(pairwise((*points, points[0])))


def _positive_axis(start: Point, end: Point) -> bool:
    dx, dy = end[0] - start[0], end[1] - start[1]
    return (dx > _EPS and abs(dy) <= _EPS) or (dy > _EPS and abs(dx) <= _EPS)


def _same_edge[T: (Point, Point3)](a: tuple[T, T], b: tuple[T, T]) -> bool:
    return (
        dist(a[0], b[0]) <= _EPS and dist(a[1], b[1]) <= _EPS
        or dist(a[0], b[1]) <= _EPS and dist(a[1], b[0]) <= _EPS
    )


def _world_poses(net: Net) -> dict[str, Rigid]:
    faces = {face.id: face for face in net.faces}
    links = sorted(net.hinges, key=lambda hinge: hinge.step)
    if [hinge.step for hinge in links] != list(range(1, 6)):
        raise ConstructionError("wrong_hinge_tree", "main hinge steps must be numbered 1–5")
    joints = []
    for link in links:
        edge = (link.start, link.end)
        if link.angle not in (-90, 90) or not _positive_axis(*edge):
            raise ConstructionError("wrong_hinge", "each hinge needs +x/+y direction and a signed 90° fold")
        for face_id in (link.parent, link.child):
            if face_id not in faces or not any(_same_edge(edge, e) for e in _edges(faces[face_id].rect.polygon)):
                raise ConstructionError("wrong_hinge", f"step {link.step} is not a full side of face {face_id!r}")
        joints.append(Hinge(link.parent, link.child, _lift(link.start), _lift(link.end)))

    roots = faces.keys() - {joint.child for joint in joints}
    if len(roots) != 1:
        raise ConstructionError("wrong_hinge_tree", "the six faces must form a tree with one root")
    try:
        program = FoldProgram(next(iter(roots)), joints)
        frames = program.trace(FoldStep(hinge.child, hinge.angle) for hinge in links)
    except ValueError as exc:
        raise ConstructionError("wrong_hinge_tree", str(exc)) from exc
    return frames[-1]


def _box_coordinates(net: Net, raw: Mapping[str, Rigid]) -> dict[str, Rigid]:
    faces = {face.label: face for face in net.faces}
    x, y, z = (raw[faces[label].id].z for label in ("east", "south", "top"))
    if abs(_dot(_cross(x, y), z) - 1) > _EPS:
        raise ConstructionError("wrong_assembled_box", "east, south and top normals must form a right-handed frame")
    # Each lower face sets the coordinate-zero plane, independent of net root or page placement.
    lower = tuple(raw[faces[label].id].point(_lift(faces[label].rect.polygon[0]))
                  for label in ("west", "north", "bottom"))
    frame = Rigid((x[0], y[0], z[0]), (x[1], y[1], z[1]), (x[2], y[2], z[2]),
                  (-_dot(x, lower[0]), -_dot(y, lower[1]), -_dot(z, lower[2])))
    return {face_id: frame.compose(pose) for face_id, pose in raw.items()}


def fold_panels(net: Net, dimensions: tuple[int, int, int]) -> Assembly:
    """Execute the submitted hinge tree and require the oriented, closed box."""
    if len(net.faces) != 6 or len({face.id for face in net.faces}) != 6 or {
        face.label for face in net.faces
    } != _FACE_PLANES.keys():
        raise ConstructionError("wrong_assembled_box", "six distinct rectangular faces with outward identities are required")
    poses = _box_coordinates(net, _world_poses(net))
    length, width, height = dimensions
    corners: tuple[Point3, ...] = tuple(product((0, length), (0, width), (0, height)))
    observed: dict[frozenset[Point3], list[tuple[str, Edge3]]] = defaultdict(list)
    for face in net.faces:
        axis, side, normal = _FACE_PLANES[face.label]
        pose = poses[face.id]
        world = tuple(pose.point(_lift(p)) for p in face.rect.polygon)
        canonical = tuple(min(corners, key=lambda q: dist(p, q)) for p in world)
        face_corners = {q for q in corners if q[axis] == side * dimensions[axis]}
        if (dist(pose.z, normal) > _EPS or set(canonical) != face_corners
                or any(dist(p, q) > _EPS for p, q in zip(world, canonical, strict=True))):
            raise ConstructionError("wrong_assembled_box",
                                    f"{face.label!r} does not occupy its complete outward box plane")
        for edge, actual in zip(_edges(canonical), _edges(world), strict=True):
            observed[frozenset(edge)].append((face.id, actual))

    seams: dict[SeamKey, Edge3] = {}
    expected = {frozenset((a, b)) for a, b in combinations(corners, 2)
                if sum(x != y for x, y in zip(a, b, strict=True)) == 1}
    if observed.keys() != expected:
        raise ConstructionError("wrong_edge_incidence", "the box must contain the twelve Cartesian edges")
    for endpoints, members in observed.items():
        if len(members) != 2 or not _same_edge(members[0][1], members[1][1]):
            raise ConstructionError("wrong_edge_incidence", "every folded edge must coincide with exactly one other face edge")
        a, b = sorted(endpoints)
        seams[frozenset((members[0][0], members[1][0]))] = a, b
    hinged = frozenset(frozenset((h.parent, h.child)) for h in net.hinges)
    if len(seams) != 12 or len(hinged) != 5 or not hinged <= seams.keys():
        raise ConstructionError("wrong_edge_incidence", "five structural hinges must occupy distinct physical edges")
    return Assembly(poses, seams, hinged, dimensions)


def _on_axis_segment(p: Point3, segment: Edge3) -> bool:
    a, b = segment
    return all(min(x, y) - _EPS <= coord <= max(x, y) + _EPS
               for coord, x, y in zip(p, a, b, strict=True))


def _face_xy(p: Point3, axis: int) -> Point:
    if axis == 0:
        return p[1], p[2]
    if axis == 1:
        return p[0], p[2]
    return p[0], p[1]


def check_tabs(net: Net, assembly: Assembly, bases: Mapping[str, Edge], *, min_area: float = 12.0) -> None:
    """Require one coplanar, non-overlapping receiving patch per free edge."""
    faces = {face.id: face for face in net.faces}
    free = assembly.seams.keys() - assembly.hinged_seams
    covered: set[SeamKey] = set()
    received: dict[str, list[Polygon]] = defaultdict(list)
    for tab in net.tabs:
        seam = frozenset((tab.owner, tab.recipient))
        if seam not in free or seam in covered:
            raise ConstructionError("wrong_tab_seam", f"tab {tab.id!r} is not on a distinct free assembled edge")
        base = bases.get(tab.id)
        if base is None or not _positive_axis(*base) or not any(
            _same_edge(base, edge) for edge in _edges(tab.rect.polygon)
        ):
            raise ConstructionError("wrong_tab_seam", f"tab {tab.id!r} needs its attached flap side as the base")
        owner_pose = assembly.pose(tab.owner)
        edge = assembly.seams[seam]
        a, b = map(_lift, base)
        if not all(_on_axis_segment(owner_pose.point(p), edge) for p in (a, b)):
            raise ConstructionError("wrong_tab_seam", f"tab {tab.id!r} is attached away from its intended shared edge")
        if tab.angle not in (-90, 90):
            raise ConstructionError("wrong_tab_contact", f"tab {tab.id!r} must make a signed 90° fold")
        pose = owner_pose.compose(rotation_about(a, b, tab.angle))
        axis, side, normal = _FACE_PLANES[faces[tab.recipient].label]
        world = tuple(pose.point(_lift(p)) for p in tab.rect.polygon)
        plane = side * assembly.dimensions[axis]
        if dist(pose.z, normal) > _EPS or any(abs(p[axis] - plane) > _EPS for p in world):
            raise ConstructionError("wrong_tab_contact", f"tab {tab.id!r} does not lie on the oriented receiving plane")
        if any(not -_EPS <= coord <= dim + _EPS for p in world
               for coord, dim in zip(p, assembly.dimensions, strict=True)):
            raise ConstructionError("wrong_tab_contact", f"tab {tab.id!r} extends beyond the receiving face")
        patch = tuple(_face_xy(p, axis) for p in world)
        if area(patch) < min_area - _EPS:
            raise ConstructionError("wrong_tab_contact", f"tab {tab.id!r} has too little actual contact area")
        if any(area(intersection(patch, other)) > AREA_EPS for other in received[tab.recipient]):
            raise ConstructionError("overlapping_folded_tabs", f"tab {tab.id!r} overlaps another tab on its receiving face")
        received[tab.recipient].append(patch)
        covered.add(seam)
    if covered != free:
        raise ConstructionError("wrong_tab_seam", "each of the seven free edges needs exactly one attached tab")


def check_ink(net: Net, assembly: Assembly, expected: Mapping[str, Point]) -> None:
    """Check the only permitted marking from its actual outward top-face pose."""
    face = next(face for face in net.faces if face.label == "top")
    pose = assembly.pose(face.id)
    if net.ink.keys() != expected.keys():
        raise ConstructionError("wrong_marking", "the artwork is missing a required color role")
    for role, rect in net.ink.items():
        if (any(abs(dim - 1) > 0.02 + _EPS for dim in (rect.width, rect.height))
                or not contains(face.rect.polygon, rect.polygon, _EPS)):
            raise ConstructionError("wrong_marking", f"{role!r} must be a 1 mm tile on the actual top face")
        center = pose.point(_lift(rect.center))
        if max(abs(a - b) for a, b in zip(center[:2], expected[role], strict=True)) > 0.10 + _EPS:
            raise ConstructionError("wrong_marking", f"{role!r} does not match its assembled top-face target")
    tiles: tuple[Rect, ...] = tuple(net.ink.values())
    if any(area(intersection(a.polygon, b.polygon)) > AREA_EPS for a, b in combinations(tiles, 2)):
        raise ConstructionError("wrong_marking", "artwork tiles must not overlap")
