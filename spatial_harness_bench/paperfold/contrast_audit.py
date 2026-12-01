"""Public-input witnesses and continuous offset bounds for PF02-contrast."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from hashlib import sha256
from math import hypot, sqrt
from pathlib import Path

from .area_audit import _band, _origin_fraction, _survey
from .band_audit import FOLD_ANGLES, ROUNDING_BUDGET, _without_top_svg, _without_variable_tip
from .edge_audit import B_WINDOW, _answer, _case_target, _only_closed_visibility
from .model import CONTRAST_TASK
from .task import make_instance, public_files
from .verifier import Verdict, verify

PUBLIC_PAIRS = (0, 2, 4, 12, 22)
OFFLINE_PAIRS = range(1024, 1224, 2)
TARGET_BANDS = ((0.195, 0.205), (0.795, 0.805))
SHALLOW = (1 / 14, 5 / 28)
STEEP = (1.0, 29 / 28)
SIZE_RANGE = (0.98, 1.02)

type Interval = tuple[float, float]
METRICS = ("vertical_over_height", "vertical_mm", "perpendicular_over_height", "perpendicular_mm")
SHORTCUTS = {"fixed_030": (0.30, 0.30), "fixed_035": (0.35, 0.35), "two_bin": (0.30, 0.371)}


def _triangle_magnitude(k: float, q: float) -> float:
    return (1 + k) / 2 - sqrt(2 * k * q)


def _solution_magnitude(abs_slope: float, fraction: float) -> float:
    q = min(fraction, 1 - fraction)
    if abs_slope <= SHALLOW[1]:
        return 0.5 - q
    return _triangle_magnitude(abs_slope, q)


def _placement(spec: dict) -> tuple[float, float, float, float]:
    slope, midpoint = map(float, _survey(spec))
    low, high = map(float, _band(spec))
    # With a positive steep slope, V_x=36 reduces the surveyed edge depth;
    # V_x=64 does the same for the opposite slope. Both are in the open window.
    x = 50 if abs(slope) <= SHALLOW[1] else (36 if slope > 0 else 64)
    return x, midpoint + (x - 50) * slope, slope, (low + high) / 2


def solve(task_json: bytes) -> bytes:
    """Place nominal tiles at the required fraction without production clipping."""
    spec = json.loads(task_json)
    if spec["task"] != CONTRAST_TASK:
        raise ValueError(f"expected {CONTRAST_TASK} targets")
    x, y_edge, slope, target = _placement(spec)
    direction = 1 if target > 0.5 else -1
    d = direction * _solution_magnitude(abs(slope), target) * spec["answer"]["tile_size_mm"]
    return _answer(spec, x, y_edge + d)


def _metric_scale(metric: str, slope: float, height: float) -> float:
    """Convert vertical mm to the specified signed offset metric."""
    if metric not in METRICS:
        raise ValueError(f"unknown offset metric: {metric!r}")
    norm = height if metric.endswith("_over_height") else 1.0
    return 1 / (norm * (hypot(1, slope) if metric.startswith("perpendicular") else 1.0))


def transport(task_json: bytes, donor_task_json: bytes, *, metric: str = "vertical_over_height") -> bytes:
    """Reuse a nominal solution's signed offset, not its absolute SVG position."""
    spec, donor = map(json.loads, (task_json, donor_task_json))
    if spec["task"] != CONTRAST_TASK or donor["task"] != CONTRAST_TASK or _band(spec) != _band(donor):
        raise ValueError("offset transfer requires matching PF02-contrast target bands")
    x, y_edge, slope, target = _placement(spec)
    _, _, donor_slope, _ = _placement(donor)
    height, donor_height = (s["answer"]["tile_size_mm"] for s in (spec, donor))
    direction = 1 if target > 0.5 else -1
    d = direction * _solution_magnitude(abs(donor_slope), target) * donor_height
    return _answer(spec, x, y_edge + d * _metric_scale(metric, donor_slope, donor_height) / _metric_scale(metric, slope, height))


def _fixed(spec: dict, shallow: float, steep: float) -> bytes:
    x, y_edge, slope, target = _placement(spec)
    d = (shallow if abs(slope) <= SHALLOW[1] else steep) * spec["answer"]["tile_size_mm"]
    return _answer(spec, x, y_edge + (d if target > 0.5 else -d))


def _check_chart(spec: dict) -> None:
    """Check that the open origin identifies the same bottom chart in closed."""
    poses = {state: entry["poses_far_to_near"] for state, entry in spec["states"].items()}
    angles = {state: {p["panel"]: p["angle"] for p in entries} for state, entries in poses.items()}
    camera = spec["camera"]
    if (angles != FOLD_ANGLES or [p["panel"] for p in poses["closed"]][-2:] != ["bottom", "top"]
        or tuple(_case_target(spec, "mark-b")["anchor_window"]) != B_WINDOW
        or camera["view_bounds_V"] != [0, 0, 100, 70]
        or camera["unfolded_U_to_V"] != {"a": -1, "b": 0, "c": 0, "d": 1, "tx": 100, "ty": 0}
        or spec["fold_rule"]["printed_side_facing_camera_angle"] != 180
        or not spec["visibility"]["paper_opaque_on_both_sides"]):
        raise ValueError("unexpected PF02-contrast fold, window, or frame")
    panel = {p["id"]: p for p in spec["panels"]}
    radius = SIZE_RANGE[1] / 2 + float(ROUNDING_BUDGET)
    if ({x for x, _ in panel["left"]["hinge_U"]} != {0}
        or {x for x, _ in panel["right"]["hinge_U"]} != {100}
        or {y for _, y in panel["bottom"]["hinge_U"]} != {70}
        or max(x - 100 for x, _ in panel["right"]["polygon_U"]) >= B_WINDOW[0] - radius
        or min(x + 100 for x, _ in panel["left"]["polygon_U"]) <= B_WINDOW[2] + radius):
        raise ValueError("B's open window does not isolate the bottom carrier")
    if not (22 < B_WINDOW[0] - radius and B_WINDOW[2] + radius < 78
            and 0 < B_WINDOW[1] - radius and B_WINDOW[3] + radius < 70):
        raise ValueError("B's origin may cross the viewport or the top tip's end")
    # To justify the half-plane formula, the survey's quadrilateral must
    # really have the surveyed edge as its only lower boundary in the strip.
    points = panel["top"]["polygon_U"]
    vectors = [(u - x, v - y) for (x, y), (u, v) in zip(points, points[1:] + points[:1], strict=True)]
    turns = [a * d - b * c for (a, b), (c, d) in zip(vectors, vectors[1:] + vectors[:1], strict=True)]
    if not (min(turns) > 0 or max(turns) < 0):
        raise ValueError("expected a convex top flap")
    nominal, tol = (spec["answer"][name] for name in ("tile_size_mm", "tile_size_tolerance_mm"))
    if (nominal - tol, nominal + tol) != SIZE_RANGE:
        raise ValueError("unexpected PF02-contrast tile dimensions")


def offset_bounds(slopes: Interval, *, shallow: bool) -> dict[str, Interval]:
    """Conservative bounds over both bands and all independent legal width/height pairs.

    Write d = y - edge(x), t = d/h, and k = |slope|*w/h. Across the
    rectangle the edge is monotone. In the central strip the fraction
    is 0.5+t; in the low-exposure triangular branch it is
    ((1+k)/2+t)^2/(2k). Central symmetry gives the high-exposure branch.
    """
    m_min, m_max = slopes
    lo, hi = SIZE_RANGE
    k_min, k_max = m_min * lo / hi, m_max * hi / lo
    q_min = TARGET_BANDS[0][0] - float(ROUNDING_BUDGET)
    q_max = TARGET_BANDS[0][1] + float(ROUNDING_BUDGET)
    if shallow:
        t_min, t_max = 0.5 - q_max, 0.5 - q_min
        if t_max >= (1 - k_max) / 2:
            raise ValueError("shallow band escapes the central strip")
    else:
        # sqrt(2*k*q) < min(1,k) for every k,q in range. The magnitude
        # increases with k (derivative 1/2 - sqrt(q/(2*k))>0)
        # and decreases with q, so the two corners bound every legal t.
        if not (2 * q_max < k_min and 2 * k_max * q_max < 1):
            raise ValueError("steep band escapes the strict triangular branch")
        t_min = _triangle_magnitude(k_min, q_max)
        t_max = _triangle_magnitude(k_max, q_min)
    perp_min, perp_max = t_min / hypot(1, m_max), t_max / hypot(1, m_min)
    return {
        "vertical_over_height": (t_min, t_max),
        "vertical_mm": (lo * t_min, hi * t_max),
        "perpendicular_over_height": (perp_min, perp_max),
        "perpendicular_mm": (lo * perp_min, hi * perp_max),
    }


def _gaps(shallow: dict[str, Interval], steep: dict[str, Interval]) -> dict[str, float]:
    return {metric: steep[metric][0] - shallow[metric][1] if metric.startswith("vertical")
            else shallow[metric][0] - steep[metric][1] for metric in METRICS}


def _rejected(verdict: Verdict) -> bool:
    return _only_closed_visibility(verdict, "wrong_visibility_fraction")


def audit_pair(first: int) -> dict:
    """Certify a pair and four direct offset-preservation ablations."""
    if type(first) is not int or not 0 <= first < 2**63 - 1 or first % 2:
        raise ValueError("pair start must be a nonnegative even signed-64-bit seed")
    instances = [make_instance(CONTRAST_TASK, first + offset) for offset in range(2)]
    bundles = list(map(public_files, instances))
    tasks = [bundle["task.json"] for bundle in bundles]
    specs = list(map(json.loads, tasks))
    for spec in specs:
        _check_chart(spec)
    surveys = [_survey(spec) for spec in specs]
    slopes, midpoints = (list(map(float, coordinate)) for coordinate in zip(*surveys, strict=True))
    bands = [tuple(map(float, _band(spec))) for spec in specs]
    matched = (tasks[0] != tasks[1]
               and _without_variable_tip(specs[0]) == _without_variable_tip(specs[1])
               and bundles[0]["template.svg"] != bundles[1]["template.svg"]
               and _without_top_svg(bundles[0]["template.svg"]) == _without_top_svg(bundles[1]["template.svg"])
               and bundles[0]["prompt.txt"] == bundles[1]["prompt.txt"])
    layout_ok = (SHALLOW[0] <= abs(slopes[0]) <= SHALLOW[1] and STEEP[0] <= abs(slopes[1]) <= STEEP[1]
                 and slopes[0] * slopes[1] > 0
                 and midpoints[0] in (41, 43, 45) and midpoints[1] in (58, 59, 60))
    witness = list(map(solve, tasks))
    positive = [verify(case, svg) for case, svg in zip(instances, witness, strict=True)]
    fractions = list(map(_origin_fraction, positive))
    crossed = {
        metric: [_rejected(verify(case, transport(dst, src, metric=metric)))
                 for case, dst, src in zip(instances, tasks, reversed(tasks), strict=True)]
        for metric in METRICS
    }
    shortcuts = {
        name: [verify(case, _fixed(spec, *offsets)) for case, spec in zip(instances, specs, strict=True)]
        for name, offsets in SHORTCUTS.items()
    }
    expected = sum(bands[0]) / 2
    passed = (matched and layout_ok and bands[0] == bands[1] and bands[0] in TARGET_BANDS
              and all(v.passed for v in positive)
              and all(abs(f - expected) < float(ROUNDING_BUDGET) for f in fractions)
              and all(all(results) for results in crossed.values())
              and shortcuts["fixed_030"][0].passed and _rejected(shortcuts["fixed_030"][1])
              and all(_rejected(v) for v in shortcuts["fixed_035"])
              and all(v.passed for v in shortcuts["two_bin"]))
    return {
        "first_seed": first,
        "passed": passed,
        "matched_except_surveyed_top_tip": matched,
        "layout_ok": layout_ok,
        "slopes": slopes,
        "edge_midpoint_y": midpoints,
        "a_axis": _case_target(specs[0], "mark-a")["x_axis"],
        "b_axis": _case_target(specs[0], "mark-b")["x_axis"],
        "target_band": bands[0],
        "reference_passed": [v.passed for v in positive],
        "reference_visible_fractions": fractions,
        "transferred_offsets_rejected_only_closed_visibility": crossed,
        "shortcut_passed": {name: [v.passed for v in verdicts] for name, verdicts in shortcuts.items()},
        "witness_sha256": [sha256(svg).hexdigest() for svg in witness],
    }


def _series(starts: Iterable[int]) -> dict:
    rows = [audit_pair(first) for first in starts]
    return {
        "pairs": len(rows),
        "cases": 2 * len(rows),
        "proven_pairs": sum(row["passed"] for row in rows),
        "reference_passed": sum(sum(row["reference_passed"]) for row in rows),
        "transferred_offsets_rejected_only_closed_visibility": {
            metric: sum(sum(row["transferred_offsets_rejected_only_closed_visibility"][metric]) for row in rows)
            for metric in METRICS
        },
        "shortcut_passed": {
            key: sum(sum(row["shortcut_passed"][key]) for row in rows)
            for key in SHORTCUTS
        },
        "shortcut_complete_pairs": {key: sum(all(row["shortcut_passed"][key]) for row in rows) for key in SHORTCUTS},
        "absolute_slope_counts": [dict(Counter(format(abs(row["slopes"][i]), ".6f") for row in rows)) for i in range(2)],
        "edge_midpoint_counts": [dict(Counter(str(row["edge_midpoint_y"][i]) for row in rows)) for i in range(2)],
        "target_band_counts": dict(Counter(str(row["target_band"]) for row in rows)),
        "directions": dict(Counter("ascending" if row["slopes"][0] > 0 else "descending" for row in rows)),
        "a_axis_rotation_counts": dict(Counter(str(row["a_axis"]) for row in rows)),
        "b_axis_rotation_counts": dict(Counter(str(row["b_axis"]) for row in rows)),
        "items": rows,
    }


def audit_report() -> dict:
    public, offline = _series(PUBLIC_PAIRS), _series(OFFLINE_PAIRS)
    shallow, steep = offset_bounds(SHALLOW, shallow=True), offset_bounds(STEEP, shallow=False)
    gaps = _gaps(shallow, steep)
    return {
        "schema_version": 1, "task": CONTRAST_TASK,
        "passed": min(gaps.values()) > 0 and all(s["pairs"] == s["proven_pairs"] for s in (public, offline)),
        "protocol": {
            "pairing": "Only the surveyed top tip changes. Edge direction, goals, fraction band and window are fixed.",
            "scope": "A constant signed offset relative to the measured edge cannot solve both designs, even with "
                     "independent legal tile dimensions; the four metrics below are tested separately. The test does "
                     "not assert that transferring an absolute placement always fails, or that exact area is necessary.",
            "shortcuts": "Fixed 0.30 and 0.35 tile heights, and a slope-class heuristic using 0.30/0.371; "
                         "the sign is chosen from the shared target band.",
        },
        "all_dimensions_absolute_offset_bounds": {"shallow": shallow, "steep": steep},
        "all_dimensions_separation_gaps": gaps,
        "public": public, "offline": offline,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write to a new JSON file rather than stdout")
    args = parser.parse_args(argv)
    report = audit_report()
    data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        print(data, end="")
    else:
        try:
            with args.output.open("x", encoding="utf-8") as f:
                f.write(data)
        except FileExistsError:
            parser.error(f"output already exists: {args.output}")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
