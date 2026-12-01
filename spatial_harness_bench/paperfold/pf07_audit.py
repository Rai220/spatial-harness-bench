"""PF07 constructive geometry witnesses independent of the runtime fold grader."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from itertools import combinations, pairwise
import json
from pathlib import Path
from xml.etree import ElementTree as ET

PUBLIC_SEEDS = tuple(range(5))
OFFLINE_SEEDS = range(1000, 1100)
PALETTE = {"origin": "#e53935", "x-tip": "#43a047", "y-tip": "#1e88e5"}
_ROLES = ("top", "bottom", "north", "south", "east", "west")
_OPPOSING = {frozenset(pair) for pair in (("top", "bottom"), ("north", "south"), ("east", "west"))}
_CUBOID_EDGES = tuple(pair for pair in combinations(_ROLES, 2) if frozenset(pair) not in _OPPOSING)

type Bounds = tuple[int, int, int, int]
type Point = tuple[int, int]
type Segment = tuple[Point, Point]
type Fold = tuple[str, str, int, Segment]
type Tab = tuple[str, str, int, Bounds]


@dataclass(frozen=True)
class _Layout:
    faces: dict[str, Bounds]
    folds: tuple[Fold, ...]
    tabs: tuple[Tab, ...]
    top_y_offset: int


def _cross(length: int, width: int, height: int) -> _Layout:
    bottom_y = 2 * width + height
    left, middle, right = height // 2, width + height // 2, height + 3
    return _Layout(
        {
            "top": (0, 0, length, width), "bottom": (0, width + height, length, bottom_y),
            "north": (0, -height, length, 0), "south": (0, width, length, width + height),
            "east": (length, 0, length + height, width), "west": (-height, 0, 0, width),
        },
        (
            ("top", "north", 90, ((0, 0), (length, 0))),
            ("top", "south", -90, ((0, width), (length, width))),
            ("top", "west", -90, ((0, 0), (0, width))),
            ("top", "east", 90, ((length, 0), (length, width))),
            ("south", "bottom", -90, ((0, width + height), (length, width + height))),
        ),
        (
            ("north", "west", -90, (-2, -left - 3, 0, -left + 3)),
            ("north", "east", 90, (length, -left - 3, length + 2, -left + 3)),
            ("south", "west", -90, (-2, middle - 3, 0, middle + 3)),
            ("south", "east", 90, (length, middle - 3, length + 2, middle + 3)),
            ("bottom", "west", -90, (-2, width + right - 3, 0, width + right + 3)),
            ("bottom", "east", 90, (length, width + right - 3, length + 2, width + right + 3)),
            ("bottom", "north", -90, (length // 2 - 3, bottom_y, length // 2 + 3, bottom_y + 2)),
        ),
        0,
    )


def _belt(length: int, width: int, height: int) -> _Layout:
    a, b, c, d = length, length + width, 2 * length + width, 2 * (length + width)
    return _Layout(
        {
            "top": (0, height, a, height + width), "bottom": (b, -width, c, 0),
            "north": (0, 0, a, height), "east": (a, 0, b, height),
            "south": (b, 0, c, height), "west": (c, 0, d, height),
        },
        (
            ("north", "east", 90, ((a, 0), (a, height))),
            ("east", "south", 90, ((b, 0), (b, height))),
            ("south", "west", 90, ((c, 0), (c, height))),
            ("north", "top", -90, ((0, height), (a, height))),
            ("south", "bottom", 90, ((b, 0), (c, 0))),
        ),
        (
            *((face, "top", -90, (center - 3, height, center + 3, height + 2))
              for face, center in (("east", (a + b) // 2), ("south", (b + c) // 2), ("west", (c + d) // 2))),
            *((face, "bottom", 90, (center - 3, -2, center + 3, 0))
              for face, center in (("north", a // 2), ("east", (a + b) // 2), ("west", (c + d) // 2))),
            ("west", "north", 90, (d, height // 2 - 3, d + 2, height // 2 + 3)),
        ),
        height,
    )


def _integer_cut_outline(boxes: Iterable[Bounds]) -> tuple[Segment, ...]:
    """Union the unit cells of these integer witnesses, then join exposed edges."""
    cells = set()
    for left, low, right, high in boxes:
        for x in range(left, right):
            for y in range(low, high):
                if (x, y) in cells:
                    raise ValueError("independent net has overlapping material")
                cells.add((x, y))
    runs: dict[tuple[str, int], set[int]] = defaultdict(set)
    for x, y in cells:
        if (x, y - 1) not in cells:
            runs["h", y].add(x)
        if (x, y + 1) not in cells:
            runs["h", y + 1].add(x)
        if (x - 1, y) not in cells:
            runs["v", x].add(y)
        if (x + 1, y) not in cells:
            runs["v", x + 1].add(y)

    outline = []
    for (axis, constant), units in sorted(runs.items()):
        ordered = sorted(units)
        start = ordered[0]
        for unit, next_unit in pairwise([*ordered, ordered[-1] + 2]):
            if next_unit != unit + 1:
                end = unit + 1
                outline.append(((start, constant), (end, constant)) if axis == "h"
                               else ((constant, start), (constant, end)))
                start = next_unit
    return tuple(outline)


def enumerate_trees() -> tuple[tuple[tuple[str, str], ...], ...]:
    """Enumerate spanning trees from the cuboid's literal face incidence."""
    spanning = []
    for candidate in combinations(_CUBOID_EDGES, 5):
        reached = {"top"}
        while True:
            new = reached | {b for a, b in candidate if a in reached} | {a for a, b in candidate if b in reached}
            if new == reached:
                break
            reached = new
        if len(reached) == 6:
            spanning.append(candidate)
    return tuple(spanning)


def _degrees(folds: Iterable[tuple[str, str]]) -> tuple[int, ...]:
    degrees: dict[str, int] = {label: 0 for label in _ROLES}
    for a, b in folds:
        degrees[a] += 1
        degrees[b] += 1
    return tuple(sorted(degrees.values(), reverse=True))


def solve(task_json: bytes, topology: str = "belt") -> bytes:
    """Construct a belt or cross net directly from the published task, with no fold/grade calls."""
    spec = json.loads(task_json, parse_float=Decimal)
    if spec["task"] != "pf07":
        raise ValueError("expected a PF07 box task")
    if topology not in ("belt", "cross"):
        raise ValueError(f"unknown PF07 witness topology {topology!r}")
    length, width, height = spec["box"]["outside_mm"]
    layout = (_belt if topology == "belt" else _cross)(length, width, height)
    pieces = (*layout.faces.values(), *(item[3] for item in layout.tabs))
    dx, dy = 1 - min(box[0] for box in pieces), 1 - min(box[1] for box in pieces)
    stock_width, stock_height = spec["stock"]["width_mm"], spec["stock"]["height_mm"]
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                      width=f"{stock_width}mm", height=f"{stock_height}mm",
                      viewBox=f"0 0 {stock_width} {stock_height}")

    def rect(bounds: Bounds) -> dict[str, str]:
        x, y, right, high = bounds
        return {"x": str(x + dx), "y": str(y + dy), "width": str(right - x), "height": str(high - y)}

    def line(segment: Segment) -> dict[str, str]:
        (x1, y1), (x2, y2) = segment
        return {"x1": str(x1 + dx), "y1": str(y1 + dy), "x2": str(x2 + dx), "y2": str(y2 + dy)}

    face_ids = {label: f"face-{label}" for label in _ROLES}
    faces = ET.SubElement(root, "g", id="faces")
    for label in _ROLES:
        ET.SubElement(faces, "rect", {"id": face_ids[label], "data-face": label, **rect(layout.faces[label])})
    hinges = ET.SubElement(root, "g", id="hinges")
    for step, (parent, child, angle, segment) in enumerate(layout.folds, 1):
        ET.SubElement(hinges, "line",
                      {"data-parent": face_ids[parent], "data-child": face_ids[child],
                       "data-angle": str(angle), "data-step": str(step), **line(segment)})
    tabs = ET.SubElement(root, "g", id="tabs")
    for step, (owner, recipient, angle, bounds) in enumerate(layout.tabs, 6):
        ET.SubElement(tabs, "rect",
                      {"id": f"tab-{step}", "data-owner": face_ids[owner], "data-recipient": face_ids[recipient],
                       "data-angle": str(angle), "data-step": str(step), **rect(bounds)})
    cuts = ET.SubElement(root, "g", id="cuts")
    for cut in _integer_cut_outline(pieces):
        ET.SubElement(cuts, "line", line(cut))
    ink = ET.SubElement(root, "g", id="ink")
    half = Decimal("0.5")
    for role, color in PALETTE.items():
        x, y = spec["print"]["tile_centers"][role]
        ET.SubElement(ink, "rect", {"data-role": role, "fill": color, "width": "1", "height": "1",
                                    "x": str(x + dx - half), "y": str(y + dy + layout.top_y_offset - half)})
    return ET.tostring(root, encoding="utf-8") + b"\n"


def audit_case(seed: int) -> dict:
    from .task import make_instance, public_files
    from .verifier import verify

    case = make_instance("pf07", seed)
    task_json = public_files(case)["task.json"]
    spec = json.loads(task_json)
    length, width, height = spec["box"]["outside_mm"]
    stock_height = spec["stock"]["height_mm"]
    # The central four cross faces form an uninterrupted L×(2W+2H)
    # rectangle. Its minimum possible projection width under any in-plane
    # rigid placement is the shorter side, so no orientation helps here.
    minimum_cross_width = min(length, 2 * (width + height))
    tight = stock_height < minimum_cross_width
    belt, cross = (solve(task_json, name) for name in ("belt", "cross"))
    belt_grade, cross_grade = verify(case, belt), verify(case, cross)
    cross_as_expected = cross_grade.codes == ("outside_stock",) if tight else cross_grade.passed
    return {
        "seed": seed,
        "passed": belt_grade.passed and cross_as_expected,
        "belt_passed": belt_grade.passed,
        "belt_codes": belt_grade.codes,
        "cross_passed": cross_grade.passed,
        "cross_codes": cross_grade.codes,
        "cross_as_expected": cross_as_expected,
        "cross_minimum_width_mm": minimum_cross_width,
        "cross_cannot_fit_any_rotation": tight,
        "box_dimensions": (length, width, height),
        "stock_height_mm": stock_height,
        "task_sha256": sha256(task_json).hexdigest(),
        "belt_answer_sha256": sha256(belt).hexdigest(),
        "cross_answer_sha256": sha256(cross).hexdigest(),
    }


def _series(seeds: Iterable[int]) -> dict:
    rows = [audit_case(seed) for seed in seeds]
    return {
        "cases": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "belt_passed": sum(r["belt_passed"] for r in rows),
        "cross_passed": sum(r["cross_passed"] for r in rows),
        "cross_rejected_as_expected": sum(r["cross_cannot_fit_any_rotation"] and r["cross_as_expected"] for r in rows),
        "tight_stock": sum(r["cross_cannot_fit_any_rotation"] for r in rows),
        "distinct_box_dimensions": len({r["box_dimensions"] for r in rows}),
        "items": rows,
    }


def audit_report() -> dict:
    trees = enumerate_trees()
    belt = _degrees((p, c) for p, c, _, _ in _belt(80, 12, 28).folds)
    cross = _degrees((p, c) for p, c, _, _ in _cross(80, 12, 28).folds)
    degree_sets = {_degrees(tree) for tree in trees}
    public, offline = _series(PUBLIC_SEEDS), _series(OFFLINE_SEEDS)
    return {
        "literal_cuboid_spanning_trees": len(trees),
        "belt_degree_signature": belt,
        "cross_degree_signature": cross,
        "public": public,
        "offline": offline,
        "passed": (len(trees) == 384 and belt != cross and {belt, cross} <= degree_sets
                   and all(s["passed"] == s["cases"] for s in (public, offline))
                   and all(0 < s["tight_stock"] < s["cases"] for s in (public, offline))),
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
