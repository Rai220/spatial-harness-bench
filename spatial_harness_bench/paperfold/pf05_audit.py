"""Independent witnesses and analytic camera-ray controls for PF05."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from math import atan2, fsum, sqrt
from pathlib import Path

PUBLIC_PAIRS = tuple(range(0, 10, 2))
OFFLINE_PAIRS = range(1000, 1200, 2)
_STATES = ("aperture-a", "aperture-b", "reveal")
_COLORS = ("#e53935", "#43a047", "#1e88e5")
_FAILURE_CHECK = "visibility_aperture-b_correct"
_EPS = 1e-8

type Point = tuple[float, float]
type Point3 = tuple[float, float, float]
type Polygon = tuple[Point, ...]
type Bounds = tuple[float, float, float, float]


def _sub(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1]


def _cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _sides(polygon: Polygon) -> Iterable[tuple[Point, Point]]:
    return zip(polygon, polygon[1:] + polygon[:1], strict=True)


def _area(polygon: Polygon) -> float:
    if len(polygon) < 3:
        return 0
    origin = polygon[0]
    return abs(fsum(_cross(_sub(a, origin), _sub(b, origin)) for a, b in _sides(polygon))) / 2


def _contains(polygon: Polygon, point: Point) -> bool:
    products = [_cross(_sub(b, a), _sub(point, a)) for a, b in _sides(polygon)]
    return min(products) >= -_EPS or max(products) <= _EPS


def _segment_intersect(a: Point, b: Point, c: Point, d: Point) -> Point | None:
    ab, cd, ac = _sub(b, a), _sub(d, c), _sub(c, a)
    den = _cross(ab, cd)
    if abs(den) < _EPS:
        return None  # Any overlapping endpoints are found by containment.
    t, s = _cross(ac, cd) / den, _cross(ac, ab) / den
    if -_EPS <= t <= 1 + _EPS and -_EPS <= s <= 1 + _EPS:
        return a[0] + t * ab[0], a[1] + t * ab[1]
    return None


def _overlap(a: Polygon, b: Polygon) -> Polygon:
    """Enumerate convex intersection vertices, not half-plane clipping."""
    vertices = [p for p in a if _contains(b, p)] + [p for p in b if _contains(a, p)]
    for p, q in _sides(a):
        for r, s in _sides(b):
            if (intersection := _segment_intersect(p, q, r, s)) is not None:
                vertices.append(intersection)
    if len(vertices) < 3:
        return ()
    center = (fsum(p[0] for p in vertices) / len(vertices), fsum(p[1] for p in vertices) / len(vertices))
    return tuple(sorted(vertices, key=lambda p: atan2(p[1] - center[1], p[0] - center[0])))


@dataclass(frozen=True)
class _Triangle:
    """Corresponding folded-packet and observer 3-D vertices; the third V axis is depth."""

    q: tuple[Point, Point, Point]
    v: tuple[Point3, Point3, Point3]

    @property
    def polygon(self) -> Polygon:
        a, b, c = self.v
        return ((a[0], a[1]), (b[0], b[1]), (c[0], c[1]))

    def ray_depth(self, point: Point) -> float:
        a, b, c = self.polygon
        u, v = _barycentric(a, b, c, point)
        return (1 - u - v) * self.v[0][2] + u * self.v[1][2] + v * self.v[2][2]

    def project(self, q: Point) -> Point:
        u, v = _barycentric(*self.q, q)
        a, b, c = self.polygon
        return a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]), a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1])

    @property
    def upper_side_faces_view(self) -> bool:
        a, b, c = self.polygon
        d, e, f = self.q
        return _cross(_sub(b, a), _sub(c, a)) * _cross(_sub(e, d), _sub(f, d)) > 0


def _barycentric(a: Point, b: Point, c: Point, p: Point) -> Point:
    ab, ac, ap = _sub(b, a), _sub(c, a), _sub(p, a)
    den = _cross(ab, ac)
    return _cross(ap, ac) / den, _cross(ab, ap) / den


def _aperture_corner(state: str) -> tuple[Point3, Point3, Point3]:
    # Solve |K|²=2 and K·E=K·N=1 in a basis consisting of E+N
    # and E×N. Choose the external branch continuous with the flat square.
    # For A, E=(.8,0,.6), N=(0,.6,.8), E×N=(-.36,-.64,.48).
    k = 12 / 25
    c = sqrt(2 * k / (1 - k))
    x, y, z = ((0.8 + 0.36 * c) / (1 + k), (0.6 + 0.64 * c) / (1 + k), (1.4 - 0.48 * c) / (1 + k))
    if state == "aperture-a":
        return (0.8, 0, 0.6), (0, 0.6, 0.8), (x, y, z)
    return (0.6, 0, 0.8), (0, 0.8, 0.6), (y, x, z)


@lru_cache(maxsize=9)
def _triangles(state: str, length: float) -> tuple[_Triangle, tuple[_Triangle, ...]]:
    north_east = None
    all_triangles = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for north in (False, True):
                a = (0., 0.)
                b = (0., sy * length) if north else (sx * length, 0.)
                c = (sx * length, sy * length)
                if state == "reveal":
                    flat = _Triangle((a, b, c), ((*a, 0.), (*b, 0.), (*c, 0.)))
                    all_triangles.append(flat)
                    if not (north and sy == 1):
                        continue

                    def lift(q: Point) -> Point3:
                        return q[0], (length + q[1]) / 2, (length - q[1]) * sqrt(3) / 2

                    triangle = _Triangle((a, b, c), (lift(a), lift(b), lift(c)))
                else:
                    east, north_point, corner = _aperture_corner(state)

                    def view(p: Point3) -> Point3:
                        # Project from +W-x so V-x=W-y, V-y=W-z, depth=W-x.
                        return sy * length * p[1], length * p[2], sx * length * p[0]

                    origin: Point3 = (0., 0., 0.)
                    triangle = _Triangle((a, b, c), (origin, view(north_point if north else east), view(corner)))
                if sx == sy == 1 and north:
                    north_east = triangle
                else:
                    all_triangles.append(triangle)
    if north_east is None:
        raise ValueError("no upper north-east carrier")
    return north_east, tuple(all_triangles)


def _u_to_q(point: Point, length: float) -> Point:
    return 2 * length - point[1], point[0]


def _rect(center: Point, half: float) -> Polygon:
    x, y = center
    return ((x-half, y-half), (x+half, y-half), (x+half, y+half), (x-half, y+half))


def _in_bounds(bounds: Bounds, point: Point) -> bool:
    x0, y0, x1, y1 = bounds
    return x0 - _EPS <= point[0] <= x1 + _EPS and y0 - _EPS <= point[1] <= y1 + _EPS


def _tile_exposure(center: Point, half: float, state: str, length: float, bounds: Bounds) -> str:
    """Classify exact all-visible/single-cover hidden cases, not partial unions."""
    carrier, others = _triangles(state, length)
    tile = tuple(_u_to_q(p, length) for p in _rect(center, half))
    if not all(_contains(carrier.q, p) for p in tile):
        return "outside_carrier"
    projected = tuple(map(carrier.project, tile))
    if not all(_in_bounds(bounds, p) for p in projected):
        return "clipped"
    if not carrier.upper_side_faces_view:
        return "backside"
    partial = False
    for other in others:
        footprint = other.polygon
        if _area(footprint) <= _EPS:
            continue
        overlap = _overlap(projected, footprint)
        if _area(overlap) <= _EPS:
            continue
        farther = tuple(other.ray_depth(p) - carrier.ray_depth(p) for p in overlap)
        # Since depth difference is affine, its maximum over the convex
        # intersection occurs at an enumerated vertex. No sampling required.
        if max(farther) <= _EPS:
            continue
        if (all(_contains(footprint, p) for p in projected)
                and min(other.ray_depth(p) - carrier.ray_depth(p) for p in projected) > _EPS):
            return "opaque_cover"
        partial = True
    return "partial" if partial else "clear"


def _pose(spec: dict, *, ignore_b: bool = False) -> tuple[tuple[Point, Point, Point], float, float, Bounds]:
    if spec["task"] != "pf05" or {r["state"] for r in spec["requirements"]} != set(_STATES):
        raise ValueError("expected the fixed PF05 chart and three views")
    a, b, reveal = ({r["state"]: r for r in spec["requirements"]}[state] for state in _STATES)
    left, _, width, _ = spec["answer"]["viewBox"]
    length = width / 4
    if left != -2 * length or length <= 0:
        raise ValueError("unexpected PF05 sheet dimensions")
    x0, y0, x1, y1 = reveal["anchor_window"]
    # Center of the common reveal window inverse-transforms to the mean
    # of the two possible material anchors, including their shared shift.
    ux = 2 * ((y0 + y1) / 2) - length
    uy = 2 * length - (x0 + x1) / 2
    arm = 1 if not ignore_b and b["visible"] else -1
    origin = (ux + arm * .085 * length, uy + arm * .01 * length)

    def endpoint(direction: list[float]) -> Point:
        dx, dy = direction
        return origin[0] + 2 * dy, origin[1] - dx

    centers = (origin, endpoint(reveal["x_axis"]), endpoint(reveal["y_axis"]))
    camera, _ = _triangles("aperture-a", length)
    pos = camera.project(_u_to_q(origin, length))
    if not _in_bounds(tuple(a["anchor_window"]), pos):
        raise ValueError("construction does not reach the public aperture-A window")
    view_bounds = tuple(spec["view_bounds_V"])
    if len(view_bounds) != 4:
        raise ValueError("unexpected PF05 view bounds")
    return centers, length, spec["answer"]["tile_size_mm"] / 2, view_bounds


def solve(task_json: bytes, *, ignore_b: bool = False) -> bytes:
    """Choose a placement using public targets and the independently derived chart."""
    spec = json.loads(task_json)
    centers, _, half, _ = _pose(spec, ignore_b=ignore_b)
    answer = spec["answer"]
    viewport = " ".join(map(str, answer["viewBox"]))
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{answer["width"]}" height="{answer["height"]}" '
             f'viewBox="{viewport}"><g id="mark-a">']
    for (x, y), color in zip(centers, _COLORS, strict=True):
        lines.append(f'<rect x="{x-half:.9f}" y="{y-half:.9f}" width="{2*half:g}" height="{2*half:g}" fill="{color}"/>')
    return ("\n".join([*lines, "</g></svg>"]) + "\n").encode()


def _exposures(spec: dict) -> dict[str, tuple[str, ...]]:
    centers, length, half, bounds = _pose(spec)
    return {state: tuple(_tile_exposure(center, half, state, length, bounds) for center in centers) for state in _STATES}


def _matched_except_visibility(hidden: dict, visible: dict) -> bool:
    def mask(spec: dict) -> dict:
        return spec | {"requirements": [
            {k: v for k, v in req.items() if k != "visible"} if req["state"] == "aperture-b" else req
            for req in spec["requirements"]
        ]}

    b = [next(req for req in spec["requirements"] if req["state"] == "aperture-b") for spec in (hidden, visible)]
    return b[0]["visible"] is False and b[1]["visible"] is True and mask(hidden) == mask(visible)


def audit_pair(first: int) -> dict:
    from .task import make_instance, public_files
    from .verifier import verify

    if type(first) is not int or first % 2 or not 0 <= first < 2**63 - 1:
        raise ValueError("pair start must be a nonnegative even signed-64-bit seed")
    cases = tuple(make_instance("pf05", first + n) for n in (0, 1))
    bundles = tuple(map(public_files, cases))
    tasks = tuple(bundle["task.json"] for bundle in bundles)
    specs = tuple(map(json.loads, tasks))
    matched = _matched_except_visibility(*specs) and bundles[0]["template.svg"] == bundles[1]["template.svg"]
    answers = tuple(map(solve, tasks))
    positive = tuple(verify(case, answer) for case, answer in zip(cases, answers, strict=True))
    cross = tuple(verify(case, answer) for case, answer in zip(cases, answers[::-1], strict=True))
    cross_only_b = tuple(
        not v.passed and {k for k, value in v.checks.items() if value is False} == {_FAILURE_CHECK} and v.codes == (code,)
        for v, code in zip(cross, ("visible_when_hidden", "occluded"), strict=True)
    )
    b_blind = tuple(solve(task, ignore_b=True) for task in tasks)
    b_blind_passes = tuple(verify(case, candidate).passed for case, candidate in zip(cases, b_blind, strict=True))
    ray = tuple(map(_exposures, specs))
    ray_agrees = all(
        by_state == {"aperture-a": ("clear",) * 3, "aperture-b": (b_expected,) * 3, "reveal": ("clear",) * 3}
        and all(
            all(abs(f - (1 if by_state[observation.state][0] == "clear" else 0)) <= _EPS
                for f in observation.visible_fractions.values())
            for observation in verdict.observations
        )
        for by_state, b_expected, verdict in zip(ray, ("opaque_cover", "clear"), positive, strict=True)
    )
    return {
        "first_seed": first,
        "passed": matched and all(v.passed for v in positive) and all(cross_only_b) and ray_agrees
                  and b_blind[0] == b_blind[1] and b_blind_passes == (True, False),
        "matched_except_aperture_b_visibility": matched,
        "reference_passed": [v.passed for v in positive],
        "swapped_failed_only_aperture_b": cross_only_b,
        "blind_placement_passed": b_blind_passes,
        "analytic_full_tile_exposures": ray,
        "analytic_visibility_agrees": ray_agrees,
        "witness_sha256": [sha256(answer).hexdigest() for answer in answers],
    }


def _series(starts: Iterable[int]) -> dict:
    rows = [audit_pair(first) for first in starts]
    return {
        "pairs": len(rows),
        "cases": 2 * len(rows),
        "proven_pairs": sum(row["passed"] for row in rows),
        "reference_passed": sum(sum(row["reference_passed"]) for row in rows),
        "ray_certified_cases": 2 * sum(row["analytic_visibility_agrees"] for row in rows),
        "swapped_failed_only_aperture_b": sum(sum(row["swapped_failed_only_aperture_b"]) for row in rows),
        "blind_placement_passed": sum(sum(row["blind_placement_passed"]) for row in rows),
        "items": rows,
    }


def audit_report() -> dict:
    public, offline = _series(PUBLIC_PAIRS), _series(OFFLINE_PAIRS)
    return {"public": public, "offline": offline,
            "passed": all(series["proven_pairs"] == series["pairs"] for series in (public, offline))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new file to hold the audit instead of stdout")
    args = parser.parse_args(argv)
    report = audit_report()
    data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(data)
    else:
        print(data, end="")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
