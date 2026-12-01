#!/usr/bin/env python3
"""Reduce a pinned Origamio crane replay to independently checked material charts.

Input: flat charts from scripts/extract_pf06_source.mjs. Only original U polygons, flat
affines, rank and group identity are read; relaxed solver W/corner/normal data
are deliberately ignored. A later runtime uses the two certified atomic wing
components and their prescribed analytic rotations, not the solver mesh.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, pairwise
import json
from math import cos, dist, fsum, hypot, isfinite, radians, sin, sqrt
from pathlib import Path

type Point = tuple[float, float]
type Polygon = tuple[Point, ...]
type Affine = tuple[float, float, float, float, float, float]
type Segment = tuple[Point, Point]

REPOSITORY = "https://github.com/hannesgao/Origamio"
REVISION = "c28937855e8d4b08cd10c83b66689f3e94b924b2"
GEOMETRY_SHA256 = "1a4834c8b16603d4b2de1563ace8a2c8c253b9cd94b1275591e32484dc3500df"
SHEET_SIDE_MM = 200
STAGE_LABELS = (
    "Pre-crease", "Pre-crease", "Square base", "Petal fold front",
    "Petal fold back", "Narrow front point", "Narrow back point",
    "Close along centre", "Reverse fold neck", "Reverse fold tail",
    "Reverse fold head", "Spread wings",
)
GROUP_PARTS = (2, 2, 4, 3, 3, 2, 2, 1, 1, 1, 1, 2)
ATOM_COUNT = 144
MAP_TOL = 1e-8  # normalized by sheet side; source crease inputs use 9 decimals
POINT_TOL = 1e-9
AREA_TOL = 1e-10
HINGE_Y = sqrt(1 / 8)


@dataclass(frozen=True)
class Carrier:
    poly: Polygon
    affine: Affine
    layer: int


def _p(raw: dict) -> Point:
    result = float(raw["x"]), float(raw["y"])
    if not all(isfinite(value) for value in result):
        raise ValueError("nonfinite material vertex")
    return result


def _diff(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1]


def _cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _edges(poly: Polygon) -> Iterable[Segment]:
    return pairwise(poly + poly[:1])


def _signed_area(poly: Polygon) -> float:
    if len(poly) < 3:
        return 0.0
    origin = poly[0]
    return fsum(_cross(_diff(a, origin), _diff(b, origin)) for a, b in pairwise(poly[1:])) / 2


def _distances(poly: Polygon, p: Point) -> tuple[float, ...]:
    orient = 1 if _signed_area(poly) > 0 else -1
    distances = []
    for a, b in _edges(poly):
        ab = _diff(b, a)
        length = hypot(*ab)
        if length > POINT_TOL:
            distances.append(orient * _cross(ab, _diff(p, a)) / length)
    return tuple(distances)


def _contains(poly: Polygon, p: Point, *, interior: bool = False) -> bool:
    distance = min(_distances(poly, p))
    return distance > POINT_TOL if interior else distance >= -POINT_TOL


def _intersection_area(subject: Polygon, clip: Polygon) -> float:
    """Independent convex half-plane clipping for positive area overlap."""
    orient = 1 if _signed_area(clip) > 0 else -1
    previous = subject
    for a, b in _edges(clip):
        edge = _diff(b, a)
        if hypot(*edge) <= POINT_TOL:
            continue
        clipped = []
        for p, q in _edges(previous):
            left = orient * _cross(edge, _diff(p, a))
            right = orient * _cross(edge, _diff(q, a))
            if left >= 0:
                clipped.append(p)
            if (left >= 0) != (right >= 0):
                frac = left / (left - right)
                clipped.append((p[0] + frac * (q[0] - p[0]), p[1] + frac * (q[1] - p[1])))
        if len(clipped) < 3:
            return 0.0
        previous = tuple(clipped)
    return abs(_signed_area(previous))


def _common_edge(left: Segment, right: Segment) -> Segment | None:
    a, b = left
    c, d = right
    ab = _diff(b, a)
    length = hypot(*ab)
    if length <= POINT_TOL or dist(c, d) <= POINT_TOL:
        return None
    along = ab[0] / length, ab[1] / length
    offsets = _diff(c, a), _diff(d, a)
    if any(abs(_cross(along, p)) > POINT_TOL for p in offsets):
        return None
    first, second = sorted(_dot(along, p) for p in offsets)
    lo, hi = max(0.0, first), min(length, second)
    if hi - lo <= POINT_TOL:
        return None
    return (a[0] + lo * along[0], a[1] + lo * along[1]), (a[0] + hi * along[0], a[1] + hi * along[1])


def _atlas_interfaces(
    atoms: tuple[Polygon, ...],
) -> tuple[tuple[tuple[int, int, Segment], ...], tuple[tuple[int, int, Point], ...]]:
    interfaces = []
    contacts = []
    if abs(fsum(abs(_signed_area(p)) for p in atoms) - 1) > AREA_TOL:
        raise ValueError("stable material polygons do not have unit sheet area")
    for i, atom in enumerate(atoms):
        if any(not -POINT_TOL <= coordinate <= 1 + POINT_TOL for vertex in atom for coordinate in vertex):
            raise ValueError(f"material atom {i} is outside the square sheet")
        for j, other in enumerate(atoms[:i]):
            if _intersection_area(atom, other) > AREA_TOL:
                raise ValueError(f"material atoms {i} and {j} overlap")
            # Include point-only contacts and T-junctions in the continuity
            # proof; only positive-length edges connect wing components.
            points = {p for p in atom if _contains(other, p)} | {p for p in other if _contains(atom, p)}
            contacts.extend((i, j, p) for p in sorted(points))
            for a in _edges(atom):
                for b in _edges(other):
                    common = _common_edge(a, b)
                    if common is not None:
                        interfaces.append((i, j, common))
    return tuple(interfaces), tuple(contacts)


def _apply(a: Affine, p: Point) -> Point:
    x, y = p
    return a[0] * x + a[1] * y + a[4], a[2] * x + a[3] * y + a[5]


def _carriers(raw: dict) -> tuple[Carrier, ...]:
    result = []
    for panel in raw["panels"]:
        poly = tuple(_p(point) for point in panel["U"])
        if len(poly) < 3 or abs(_signed_area(poly)) <= AREA_TOL:
            raise ValueError("degenerate source material polygon")
        if not all(_contains(poly, p) for p in poly):
            raise ValueError("nonconvex source material polygon")
        m = panel["flat_transform"]
        # Origamio's a,b,c,d,e,f uses the SVG column-major convention.
        a, b, c, d, tx, ty = (float(m[k]) for k in ("a", "c", "b", "d", "e", "f"))
        if not all(isfinite(value) for value in (a, b, c, d, tx, ty)):
            raise ValueError("nonfinite source flat affine")
        if (abs(hypot(a, c) - 1) > MAP_TOL or abs(hypot(b, d) - 1) > MAP_TOL
                or abs(a * b + c * d) > MAP_TOL):
            raise ValueError("source flat affine is not an isometry")
        layer = panel["layer"]
        if type(layer) is not int:
            raise ValueError("source material order is not an integer")
        result.append(Carrier(poly, (a, b, c, d, tx, ty), layer))
    if len(result) != raw["facets"]:
        raise ValueError("source facet count mismatch")
    return tuple(result)


def _assign(atoms: tuple[Polygon, ...], stage: tuple[Carrier, ...]) -> tuple[Carrier, ...]:
    assigned = []
    for atom in atoms:
        # The vertex barycenter of a positive-area convex atom is strictly
        # inside it. Temporal identity uses material U, never source facet ids.
        center = fsum(p[0] for p in atom) / len(atom), fsum(p[1] for p in atom) / len(atom)
        matches = [carrier for carrier in stage if _contains(carrier.poly, center, interior=True)]
        if len(matches) != 1 or any(not _contains(matches[0].poly, p) for p in atom):
            raise ValueError("stable atom crosses or ambiguously belongs to a source carrier")
        assigned.append(matches[0])
    return tuple(assigned)


def _wing_labels(
    atoms: tuple[Polygon, ...], before: tuple[Carrier, ...], after: tuple[Carrier, ...],
    interfaces: tuple[tuple[int, int, Segment], ...],
) -> tuple[tuple[str | None, ...], float, float]:
    moving = {i for i, atom in enumerate(atoms) if any(
        dist(_apply(before[i].affine, p), _apply(after[i].affine, p)) > MAP_TOL for p in atom
    )}
    if len(moving) != 72:
        raise ValueError(f"expected exactly 72 moving atoms, got {len(moving)}")
    neighbors: dict[int, set[int]] = {i: set() for i in moving}
    max_hinge_error = 0.0
    for i, j, edge in interfaces:
        if i in moving and j in moving:
            neighbors[i].add(j)
            neighbors[j].add(i)
        if (i in moving) != (j in moving):
            for p in edge:
                max_hinge_error = max(max_hinge_error, abs(_apply(before[i].affine, p)[1] - HINGE_Y),
                                      abs(_apply(before[j].affine, p)[1] - HINGE_Y))
    labels: list[str | None] = [None] * len(atoms)
    remaining = moving.copy()
    for label, corner in (("A", (0., 0.)), ("C", (1., 1.))):
        todo = [i for i in remaining if any(dist(p, corner) <= POINT_TOL for p in atoms[i])]
        if not todo:
            raise ValueError(f"no moving material touches source corner {label}")
        visited = {todo[0]}
        frontier = [todo[0]]
        while frontier:
            current = frontier.pop()
            for next_id in neighbors[current] - visited:
                visited.add(next_id)
                frontier.append(next_id)
        if len(visited) != 36 or not set(todo) <= visited or not visited <= remaining:
            raise ValueError(f"corner {label} is not on the expected 36-atom material component")
        remaining -= visited
        for i in visited:
            labels[i] = label
    if remaining:
        raise ValueError("extra moving material component")
    error = 0.0
    for i, atom in enumerate(atoms):
        for p in atom:
            x, y = _apply(before[i].affine, p)
            if labels[i] is not None:
                y = 2 * HINGE_Y - y
            error = max(error, dist((x, y), _apply(after[i].affine, p)))
    if max(max_hinge_error, error) > MAP_TOL:
        raise ValueError("the declared analytic wing hinge does not reproduce the source flat spread")
    return tuple(labels), max_hinge_error, error


def _rounded(values: Iterable[float]) -> list[float]:
    return [round(value, 12) or 0 for value in values]


def _lifted_point(affine: Affine, point: Point, label: str | None) -> tuple[float, float, float]:
    x, y = _apply(affine, point)
    if label is None:
        return x, y, 0
    angle = radians(-100 if label == "A" else 100)
    return x, HINGE_Y + (y - HINGE_Y) * cos(angle), (y - HINGE_Y) * sin(angle)


def _check_layers(atoms: tuple[Polygon, ...], stage: tuple[Carrier, ...]) -> None:
    projected = [(c.layer, tuple(_apply(c.affine, p) for p in atom))
                 for c, atom in zip(stage, atoms, strict=True)]
    if any(
        _intersection_area(a, b) > AREA_TOL
        for (rank_a, a), (rank_b, b) in combinations(projected, 2) if rank_a == rank_b
    ):
        raise ValueError("source stack order is ambiguous across overlapping atoms")


def build_atlas(replay: dict) -> dict:
    rows = replay["traces"]
    if (replay["name"] != "Crane" or tuple(r["step"] for r in rows) != tuple(range(1, 13))
            or tuple(r["label"] for r in rows) != STAGE_LABELS
            or tuple(r["parts"] for r in rows) != GROUP_PARTS):
        raise ValueError("expected the pinned 12-group Crane replay")
    source = tuple(_carriers(stage) for stage in rows)
    atoms = tuple(facet.poly for facet in source[-1])
    if len(atoms) != ATOM_COUNT:
        raise ValueError(f"expected {ATOM_COUNT} stable final material atoms")
    interfaces, vertex_contacts = _atlas_interfaces(atoms)
    material = tuple(_assign(atoms, stage) for stage in source)
    contact_points = vertex_contacts + tuple((i, j, p) for i, j, edge in interfaces for p in edge)
    max_seam_error = 0.0
    for stage in material:
        _check_layers(atoms, stage)
        for i, j, p in contact_points:
            max_seam_error = max(max_seam_error, dist(_apply(stage[i].affine, p), _apply(stage[j].affine, p)))
    if max_seam_error > MAP_TOL:
        raise ValueError(f"material continuity error {max_seam_error} exceeds tolerance")
    labels, hinge_error, spread_error = _wing_labels(atoms, material[-2], material[-1], interfaces)
    before_lift = material[-2]
    lifted_error = max(
        dist(_lifted_point(before_lift[i].affine, p, labels[i]), _lifted_point(before_lift[j].affine, p, labels[j]))
        for i, j, p in contact_points
    )
    if lifted_error > MAP_TOL:
        raise ValueError("analytic lifted wings tear the shared material boundary")
    stages = [
        {"step": row["step"], "label": row["label"], "parts": row["parts"],
         "material": [{"affine": _rounded(c.affine), "layer": c.layer} for c in stage]}
        for row, stage in zip(rows[:-1], material[:-1], strict=True)
    ]
    geometry = {
        "atoms": [{"id": f"m{i:03d}", "polygon_U": [_rounded(p) for p in poly], "wing": labels[i]}
                  for i, poly in enumerate(atoms)],
        "stages": stages,
        "wing_lift": {
            "step": 12, "label": "Spread wings", "parts": 2, "hinge_y_folded": round(HINGE_Y, 12),
            "angles_degrees": {"A": -100, "C": 100},
        },
    }
    digest = sha256(_json(geometry)).hexdigest()
    if digest != GEOMETRY_SHA256:
        raise ValueError(f"the replay does not match the pinned stable geometry ({digest})")
    return {
        "schema_version": 1,
        "source": {"repository": REPOSITORY, "revision": REVISION, "preset": "presets/crane.json",
                   "license": "MIT", "license_file": "pf06_LICENSE.txt",
                   "stable_geometry_sha256": digest},
        "sheet_side_mm": SHEET_SIDE_MM,
        "coordinates": "Unit sheet; affine order a,b,c,d,tx,ty: (a*x+b*y+tx,c*x+d*y+ty)",
        **geometry,
        "audit": {
            "shared_edge_fragments": len(interfaces),
            "max_shared_endpoint_error": max_seam_error,
            "max_wing_axis_error": hinge_error,
            "max_source_flat_lift_error": spread_error,
            "max_lifted_shared_endpoint_error": lifted_error,
        },
    }


def _json(value: object) -> bytes:
    return (json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="flat replay produced by extract_pf06_source.mjs")
    parser.add_argument("--output", type=Path, required=True, help="New atlas destination")
    args = parser.parse_args()
    atlas = build_atlas(json.loads(args.replay.read_bytes()))
    with args.output.open("xb") as stream:
        stream.write(_json(atlas))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
