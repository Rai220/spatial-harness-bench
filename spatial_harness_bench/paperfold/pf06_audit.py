"""Public-only fixed-material inverse and independent visibility audit for PF06."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import pairwise
import json
from math import cos, fsum, radians, sin
from pathlib import Path
import re

PUBLIC_PAIRS = tuple(range(0, 10, 2))
OFFLINE_PAIRS = range(1000, 1200, 2)
_ROLE_MAP = {
    "wing-a": ("final-front", "m120"),
    "wing-c": ("final-rear", "m007"),
    "head": ("final-front", "m051"),
    "tail": ("final-rear", "m071"),
    "petal-mark": ("petal-back", "m053"),
}
_VIEWS = ("petal-back", "final-front", "final-rear")
_INTERMEDIATE_CHECK = "color_petal-back_correct"
_EPS = 1e-8
_AREA_EPS = 1e-10

type Point = tuple[float, float]
type Vec3 = tuple[float, float, float]
type Polygon = tuple[Point, ...]


def _sub(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1]


def _cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _dot3(a: Vec3, b: Vec3) -> float:
    return fsum(x * y for x, y in zip(a, b, strict=True))


def _edges(polygon: Polygon) -> Iterable[tuple[Point, Point]]:
    return pairwise((*polygon, polygon[0]))


def _area(polygon: Polygon) -> float:
    return abs(fsum(_cross(_sub(a, polygon[0]), _sub(b, polygon[0])) for a, b in _edges(polygon))) / 2 if polygon else 0


def _contains(polygon: Polygon, point: Point) -> bool:
    sides = tuple(_cross(_sub(b, a), _sub(point, a)) for a, b in _edges(polygon))
    return min(sides) >= -_EPS or max(sides) <= _EPS


def _intersection_area_and_points(a: Polygon, b: Polygon) -> tuple[float, tuple[Point, ...]]:
    """Enumerate candidate extrema and shoelace their convex hull, without clipping."""
    if any(max(p[i] for p in a) <= min(p[i] for p in b) or max(p[i] for p in b) <= min(p[i] for p in a)
           for i in (0, 1)):
        return 0, ()
    points = [p for p in a if _contains(b, p)] + [p for p in b if _contains(a, p)]
    for p, q in _edges(a):
        u = _sub(q, p)
        for r, s in _edges(b):
            v, w = _sub(s, r), _sub(r, p)
            den = _cross(u, v)
            if abs(den) <= _EPS:
                continue
            t, k = _cross(w, v) / den, _cross(w, u) / den
            if -_EPS <= t <= 1 + _EPS and -_EPS <= k <= 1 + _EPS:
                points.append((p[0] + t * u[0], p[1] + t * u[1]))

    def chain(points: Iterable[Point]) -> list[Point]:
        result: list[Point] = []
        for p in points:
            while len(result) >= 2 and _cross(_sub(result[-1], result[-2]), _sub(p, result[-1])) <= _AREA_EPS:
                result.pop()
            result.append(p)
        return result

    sorted_points = sorted(set(points))
    if len(sorted_points) < 3:
        return 0, ()
    outline = tuple(chain(sorted_points)[:-1] + chain(reversed(sorted_points))[:-1])
    return _area(outline), outline


@dataclass(frozen=True)
class _CameraChart:
    """Public material U to camera (x, y, depth), each as three affine coefficients."""

    rows: tuple[Vec3, Vec3, Vec3]
    expects_front: bool
    stack_rank: int

    @staticmethod
    def _at(row: Vec3, p: Point) -> float:
        a, b, c = row
        return a * p[0] + b * p[1] + c

    def project(self, point: Point) -> Point:
        return self._at(self.rows[0], point), self._at(self.rows[1], point)

    def inverse(self, point: Point) -> Point:
        (a, b, dx), (c, d, dy), _ = self.rows
        x, y = point[0] - dx, point[1] - dy
        det = a * d - b * c
        if abs(det) <= _EPS:
            raise ValueError("edge-on material has no area inverse")
        return (d * x - b * y) / det, (a * y - c * x) / det

    @property
    def depth_over_v(self) -> Vec3:
        (a, b, dx), (c, d, dy), (u, v, dz) = self.rows
        det = a * d - b * c
        if abs(det) <= _EPS:
            raise ValueError("edge-on material has no area depth field")
        x, y = (u * d - v * c) / det, (v * a - u * b) / det
        return x, y, dz - x * dx - y * dy

    def depth_at_v(self, point: Point) -> float:
        return self._at(self.depth_over_v, point)


def _chart(fold: dict, atom_index: int, view: str) -> _CameraChart:
    side = fold["sheet_side_mm"]
    atom = fold["atoms"][atom_index]
    frame = fold["views"][view]
    step = frame["step"]
    stage = next(s for s in fold["stages"] if s["step"] == min(11, step))
    entry = stage["material"][atom_index]
    a, b, c, d, tx, ty = entry["affine"]
    wing = atom["wing"]
    lift = fold["wing_lift"]
    hinge = lift["hinge_y_folded"] * side
    angle = radians(lift["angles_degrees"][wing]) if step == lift["step"] and wing is not None else 0
    cs, sn = cos(angle), sin(angle)
    # Rotating a horizontal chart about the x-parallel hinge leaves its x
    # coordinate intact. Apply each basis coefficient before the camera dot.
    wx: Vec3 = (a, c * cs, c * sn)
    wy: Vec3 = (b, d * cs, d * sn)
    origin: Vec3 = (tx * side, hinge + (ty * side - hinge) * cs, (ty * side - hinge) * sn)
    basis = frame["camera"]
    def camera_row(key: str) -> Vec3:
        axis = tuple(basis[key])
        return _dot3(axis, wx), _dot3(axis, wy), _dot3(axis, origin)

    u, v, depth = map(camera_row, ("x_axis", "y_axis", "toward_camera"))
    # Physical normal of the *folded stack*, not camera chart handedness,
    # controls rank. The original print-face additionally uses U parity.
    stack_sign = 1 if _dot3((0, -sn, cs), tuple(basis["toward_camera"])) > 0 else -1
    return _CameraChart((u, v, depth), (a * d - b * c) * stack_sign > 0, stack_sign * entry["layer"])


@dataclass(frozen=True)
class _Material:
    chart: _CameraChart
    polygon_u: Polygon
    footprint: Polygon


@lru_cache(maxsize=4)
def _scene(serialized: str, view: str) -> dict[str, _Material]:
    fold = json.loads(serialized)
    side = fold["sheet_side_mm"]
    result = {}
    for i, atom in enumerate(fold["atoms"]):
        chart = _chart(fold, i, view)
        polygon = tuple((a * side, b * side) for a, b in atom["polygon_U"])
        result[atom["id"]] = _Material(chart, polygon, tuple(map(chart.project, polygon)))
    return result


def _fold_key(spec: dict) -> str:
    if spec["task"] != "pf06":
        raise ValueError("expected the fixed crane task")
    return json.dumps(spec["fold_program"], separators=(",", ":"), allow_nan=False)


def _witnesses(spec: dict, *, omit_intermediate: bool = False) -> tuple[tuple[str, str, Polygon], ...]:
    key = _fold_key(spec)
    by_part = {target["part"]: target for target in spec["targets"]}
    if set(by_part) != set(_ROLE_MAP) or len(by_part) != len(spec["targets"]):
        raise ValueError("expected exactly one target for each published crane part")
    rows = []
    for part, (view, atom) in _ROLE_MAP.items():
        if omit_intermediate and part == "petal-mark":
            continue
        target = by_part[part]
        color = target["color"]
        if target["state"] != view or re.fullmatch(r"#[0-9a-fA-F]{6}", color) is None:
            raise ValueError("invalid crane target state or color")
        chart = _scene(key, view)[atom].chart
        polygon = tuple(chart.inverse(tuple(p)) for p in target["polygon_V"])
        rows.append((part, color, polygon))
    return tuple(rows)


def solve(task_json: bytes, *, omit_intermediate: bool = False) -> bytes:
    """Invert target polygons with the fixed role mapping and public fold charts."""
    spec = json.loads(task_json)
    side = spec["fold_program"]["sheet_side_mm"]
    if type(side) is not int or side != 200:
        raise ValueError("unexpected PF06 sheet dimensions")
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{side}mm" height="{side}mm" viewBox="0 0 {side} {side}">']
    for _, color, polygon in _witnesses(spec, omit_intermediate=omit_intermediate):
        points = " ".join(f"{x:.12f},{y:.12f}" for x, y in polygon)
        lines.append(f'<polygon fill="{color}" points="{points}"/>')
    return ("\n".join((*lines, "</svg>")) + "\n").encode()


@dataclass(frozen=True)
class _Exposure:
    classification: str
    min_visible_fraction: float


def _exposure(scene: dict[str, _Material], carrier_id: str, polygon_u: Polygon) -> _Exposure:
    carrier = scene[carrier_id]
    if not all(_contains(carrier.polygon_u, p) for p in polygon_u):
        return _Exposure("outside_material", 0)
    if not carrier.chart.expects_front:
        return _Exposure("backside", 0)
    projected = tuple(map(carrier.chart.project, polygon_u))
    possibly_masked = []
    for atom, other in scene.items():
        if atom == carrier_id:
            continue
        amount, points = _intersection_area_and_points(projected, other.footprint)
        if amount <= _AREA_EPS:
            continue
        # Determine coplanarity from full affine fields, not from tiny overlap
        # samples along the potentially intersecting depth planes.
        a, b, c = (u - v for u, v in zip(other.chart.depth_over_v, carrier.chart.depth_over_v, strict=True))
        if max(abs(a), abs(b)) <= _EPS / 200 and abs(c) <= _EPS:
            if other.chart.stack_rank == carrier.chart.stack_rank:
                return _Exposure("ambiguous_material_order", 0)
            ahead = other.chart.stack_rank > carrier.chart.stack_rank
            wholly_ahead = ahead
        else:
            depth = tuple(a * x + b * y + c for x, y in points)
            ahead = max(depth) > _EPS
            wholly_ahead = min(depth) >= -_EPS
        if ahead:
            if wholly_ahead and all(_contains(other.footprint, p) for p in projected):
                return _Exposure("full_cover", 0)
            possibly_masked.append(amount)
    if not possibly_masked:
        return _Exposure("clear", 1)
    # The union of occluders cannot exceed the sum of their overlaps. Also
    # count the whole overlap if only part could be in front: this deliberately
    # underestimates visible area, and does not replicate the grader's clipping.
    return _Exposure("partial", max(0, 1 - fsum(possibly_masked) / _area(projected)))


def _audit_exposures(spec: dict) -> dict[str, dict[str, _Exposure]]:
    key = _fold_key(spec)
    scenes = {view: _scene(key, view) for view in _VIEWS}
    return {part: {view: _exposure(scene, _ROLE_MAP[part][1], polygon) for view, scene in scenes.items()}
            for part, _, polygon in _witnesses(spec)}


def audit_exposures(task_json: bytes) -> dict[str, dict[str, str]]:
    """Independently classify whole reference patches against all visible material."""
    return {part: {view: ray.classification for view, ray in views.items()}
            for part, views in _audit_exposures(json.loads(task_json)).items()}


def _match_except_petal(a: dict, b: dict) -> bool:
    def remove_color(spec: dict) -> dict:
        return spec | {"targets": [{k: v for k, v in target.items() if k != "color"}
                                    if target["part"] == "petal-mark" else target for target in spec["targets"]]}
    petal = [next(target["color"] for target in spec["targets"] if target["part"] == "petal-mark") for spec in (a, b)]
    return petal[0] != petal[1] and remove_color(a) == remove_color(b)


def audit_pair(first: int) -> dict:
    from .task import make_instance, public_files
    from .verifier import verify

    if type(first) is not int or first % 2 or not 0 <= first < 2**63 - 1:
        raise ValueError("pair start must be a nonnegative even signed-64-bit seed")
    cases = tuple(make_instance("pf06", first+n) for n in (0, 1))
    bundles = tuple(map(public_files, cases))
    tasks = tuple(b["task.json"] for b in bundles)
    paired = _match_except_petal(*map(json.loads, tasks)) and bundles[0]["template.svg"] == bundles[1]["template.svg"]
    answers = tuple(map(solve, tasks))
    positive = tuple(verify(case, svg) for case, svg in zip(cases, answers, strict=True))
    crossed = tuple(verify(case, svg) for case, svg in zip(cases, answers[::-1], strict=True))
    blind = tuple(solve(task, omit_intermediate=True) for task in tasks)
    omitted = tuple(verify(case, svg) for case, svg in zip(cases, blind, strict=True))

    def only_intermediate(verdict) -> bool:
        return (not verdict.passed and {k for k, v in verdict.checks.items() if v is False} == {_INTERMEDIATE_CHECK}
                and "wrong_color_coverage" in verdict.codes
                and set(verdict.codes) <= {"wrong_color_coverage", "color_leakage"})

    spec = json.loads(tasks[0])
    exposure = _audit_exposures(spec)  # same geometry after the paired color switch
    lower_bounds = {part: views[_ROLE_MAP[part][0]].min_visible_fraction for part, views in exposure.items()}
    rays = (min(lower_bounds.values()) >= spec["paint"]["minimum_coverage"]
            and all(ray.classification in {"backside", "full_cover"}
                    for part, views in exposure.items() for view, ray in views.items() if view != _ROLE_MAP[part][0]))
    return {
        "first_seed": first,
        "passed": paired and all(v.passed for v in positive) and all(map(only_intermediate, (*crossed, *omitted)))
                  and blind[0] == blind[1] and rays,
        "matched_except_intermediate_color": paired,
        "reference_passed": [v.passed for v in positive],
        "swapped_failed_only_intermediate": [only_intermediate(v) for v in crossed],
        "omitted_failed_only_intermediate": [only_intermediate(v) for v in omitted],
        "analytic_whole_patch_visibility": {part: {view: ray.classification for view, ray in views.items()}
                                            for part, views in exposure.items()},
        "analytic_target_coverage_lower_bound": lower_bounds,
        "analytic_visibility_agrees": rays,
        "witness_sha256": [sha256(svg).hexdigest() for svg in answers],
    }


def _series(starts: Iterable[int]) -> dict:
    rows = [audit_pair(start) for start in starts]
    return {
        "pairs": len(rows), "cases": 2 * len(rows), "proven_pairs": sum(r["passed"] for r in rows),
        "reference_passed": sum(sum(r["reference_passed"]) for r in rows),
        "swapped_failed_only_intermediate": sum(sum(r["swapped_failed_only_intermediate"]) for r in rows),
        "omitted_failed_only_intermediate": sum(sum(r["omitted_failed_only_intermediate"]) for r in rows),
        "analytic_certified_cases": 2 * sum(r["analytic_visibility_agrees"] for r in rows),
        "items": rows,
    }


def audit_report() -> dict:
    public, offline = _series(PUBLIC_PAIRS), _series(OFFLINE_PAIRS)
    return {
        "public": public, "offline": offline,
        "passed": all(series["pairs"] == series["proven_pairs"] for series in (public, offline)),
        "limitation": "Uses a known fixed mapping from each named part to one material atom; not a general origami solver.",
    }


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
