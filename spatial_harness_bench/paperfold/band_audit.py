"""Evaluator-only witnesses and a geometric depth-transfer audit for PF02-band."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

# These audit-only helpers survey and serialize the public chart without
# calling production template construction, projection, or clipping.
from .edge_audit import B_WINDOW, _answer, _case_target, _edge
from .model import BAND_TASK
from .task import make_instance, public_files
from .verifier import Verdict, verify

PUBLIC_PAIRS = (0, 6, 8, 12, 16)
OFFLINE_PAIRS = range(1024, 1224, 2)
TARGET_FRACTION = (Fraction(45, 100), Fraction(55, 100))
# A conservative allowance for the verifier's floating-point boundary slack.
ROUNDING_BUDGET = Fraction(1, 10**8)
FOLD_ANGLES = {
    "open": {"base": 0, "left": 180, "right": 180, "bottom": 180, "top": 0},
    "closed": {"base": 0, "left": 180, "right": 180, "bottom": 180, "top": 180},
}


def _band(spec: dict) -> tuple[Fraction, ...]:
    clause = next(rule for rule in spec["requirements"] if (rule["marker"], rule["state"]) == ("mark-b", "closed"))
    return tuple(Fraction(str(number)) for number in clause["origin_visible_fraction_range"])


def _slope_and_midpoint(spec: dict) -> tuple[Fraction, Fraction]:
    left, right = _edge(spec)
    return Fraction(right - left, 70), Fraction(left + right, 2)


def solve(task_json: bytes, *, coarse_depth_only: bool = False) -> bytes:
    """Place B's origin at the measured boundary, without clipping any polygon.

    A line through the center bisects a rectangle, giving exactly 50% area.
    The baseline sees the correct slope and coarse depth class but assumes the
    shallower midpoint within that class; its public input never includes seed.
    """
    spec = json.loads(task_json)
    if spec["task"] != BAND_TASK:
        raise ValueError(f"expected {BAND_TASK} targets")
    slope, midpoint = _slope_and_midpoint(spec)
    shallow = midpoint < 42
    x = 66 if (slope > 0) == shallow else 34
    if coarse_depth_only:
        midpoint = Fraction(33 if shallow else 51)
    y = midpoint + (x - 50) * slope
    return _answer(spec, x, float(y))


def _without_variable_tip(spec: dict) -> dict:
    # Only the top polygon can change. Its fixed points and the top hinge
    # are checked separately by _edge(); the complete remaining data must match.
    return spec | {"panels": [({**panel, "polygon_U": []} if panel["id"] == "top" else panel)
                              for panel in spec["panels"]]}


def _without_top_svg(svg: bytes) -> bytes:
    root = ET.fromstring(svg)
    top = next(node for node in root if node.get("id") == "top")
    top.attrib.pop("points")
    return ET.tostring(root)


def _strip_width(spec: dict) -> Fraction:
    """Prove each origin-acceptance strip width, from public survey alone."""
    slope, _ = _slope_and_midpoint(spec)
    min_fraction, max_fraction = _band(spec)
    if (min_fraction, max_fraction) != TARGET_FRACTION:
        raise ValueError("unexpected band")
    panel = {p["id"]: p for p in spec["panels"]}
    poses = {state: entry["poses_far_to_near"] for state, entry in spec["states"].items()}
    angles = {state: {pose["panel"]: pose["angle"] for pose in entry} for state, entry in poses.items()}
    window = tuple(_case_target(spec, "mark-b")["anchor_window"])
    viewport = spec["camera"]["view_bounds_V"]
    matrix = spec["camera"]["unfolded_U_to_V"]
    if (angles != FOLD_ANGLES or [p["panel"] for p in poses["closed"]][-2:] != ["bottom", "top"]
        or window != B_WINDOW or viewport != [0, 0, 100, 70]
        or matrix != {"a": -1, "b": 0, "c": 0, "d": 1, "tx": 100, "ty": 0}):
        raise ValueError("unexpected fold frames or anchor window")
    # Only the bottom carrier can contain the open origin on its printed
    # side. Its fold and position are unchanged between the two observations.
    if ({x for x, _ in panel["left"]["hinge_U"]} != {0}
        or {x for x, _ in panel["right"]["hinge_U"]} != {100}
        or {y for _, y in panel["bottom"]["hinge_U"]} != {70}
        or max(x - 100 for x, _ in panel["right"]["polygon_U"]) >= window[0]
        or min(x + 100 for x, _ in panel["left"]["polygon_U"]) <= window[2]):
        raise ValueError("anchor window has an unexpected carrier")
    size = Fraction(str(spec["answer"]["tile_size_mm"]))
    delta = Fraction(str(spec["answer"]["tile_size_tolerance_mm"]))
    min_side, max_side = size - delta, size + delta
    radius = max_side / 2
    # For this window every point of any origin tile is within the view
    # and between the free-tip x coordinates. The opaque top is y <= edge(x).
    if not (15 < window[0] - radius and window[2] + radius < 85
            and 0 < window[1] - radius and window[3] + radius < 70):
        raise ValueError("anchor window crosses the central top-edge strip")
    # In the interval |d| <= (height - |slope|*width)/2 every vertical
    # section of the rectangle meets the edge, and its visible fraction is
    # 1/2 + d/height. F is monotone; if both band extrema lie strictly
    # inside this linear interval, no further offsets can satisfy the band.
    largest_offset = max_side * (max(max_fraction - Fraction(1, 2), Fraction(1, 2) - min_fraction)
                                 + ROUNDING_BUDGET)
    if largest_offset >= (min_side - abs(slope) * max_side) / 2:
        raise ValueError("band extends beyond the analytic central strip")
    return (max_fraction - min_fraction + 2 * ROUNDING_BUDGET) * max_side


def _closed_b(verdict: Verdict):
    return next(ob for ob in verdict.observations if (ob.marker, ob.state) == ("mark-b", "closed"))


def _closed_only_failure(verdict: Verdict) -> bool:
    return (not verdict.passed and verdict.codes == ("wrong_visibility_fraction",)
            and {key for key, val in verdict.checks.items() if val is False} == {"visibility_closed_correct"})


def audit_pair(first: int) -> dict:
    """Certify a matched pair with independent witnesses and a continuous bound."""
    if type(first) is not int or not 0 <= first < 2**63 - 1 or first % 2:
        raise ValueError("pair start must be a nonnegative even signed-64-bit seed")
    instances = [make_instance(BAND_TASK, first + offset) for offset in range(2)]
    left, right = map(public_files, instances)
    specs = [json.loads(bundle["task.json"]) for bundle in (left, right)]
    common = (_without_variable_tip(specs[0]) == _without_variable_tip(specs[1])
              and _without_top_svg(left["template.svg"]) == _without_top_svg(right["template.svg"])
              and left["prompt.txt"] == right["prompt.txt"])
    lower_tips, upper_tips = map(_edge, specs)
    slope, lower_midpoint = _slope_and_midpoint(specs[0])
    upper_slope, upper_midpoint = _slope_and_midpoint(specs[1])
    depth_delta = upper_midpoint - lower_midpoint
    strip_width = max(map(_strip_width, specs))
    shifted_parallel = (slope == upper_slope and depth_delta == 1
                        and upper_tips == tuple(tip + 1 for tip in lower_tips))
    disjoint = shifted_parallel and strip_width < depth_delta

    witnesses = [solve(bundle["task.json"]) for bundle in (left, right)]
    accepted = [verify(case, svg) for case, svg in zip(instances, witnesses, strict=True)]
    crossed = [verify(case, svg) for case, svg in zip(instances, reversed(witnesses), strict=True)]
    cross_rejected = [_closed_only_failure(result) for result in crossed]
    fractions = [_closed_b(result).visible_fractions["origin"] for result in accepted]
    coarse = [solve(bundle["task.json"], coarse_depth_only=True) for bundle in (left, right)]
    coarse_same = coarse[0] == coarse[1] == witnesses[0]
    coarse_passes = [verify(case, svg).passed for case, svg in zip(instances, coarse, strict=True)]
    proved = (common and disjoint and all(result.passed for result in accepted) and all(cross_rejected)
              and all(abs(fraction - 0.5) < 1e-8 for fraction in fractions)
              and coarse_same and coarse_passes == [True, False])
    return {
        "starts_at_seed": first, "passed": proved, "identical_nonlayout_inputs": common,
        "tip_depths_v": [lower_tips, upper_tips], "slope": float(slope),
        "depth_class": "shallow" if lower_midpoint < 42 else "deep",
        "depth_shift_mm": float(depth_delta), "maximum_band_width_mm_with_rounding": float(strip_width),
        "disjoint_acceptance_strips": disjoint,
        "a_x_axis": _case_target(specs[0], "mark-a")["x_axis"],
        "b_x_axis": _case_target(specs[0], "mark-b")["x_axis"],
        "reference_passed": [result.passed for result in accepted],
        "reference_closed_b_origin_visible_fractions": fractions,
        "cross_rejected_only_closed_visibility": cross_rejected,
        "cross_codes": [result.codes for result in crossed],
        "coarse_depth_baseline_identical_svg": coarse_same,
        "coarse_depth_baseline_passed": coarse_passes,
        "witness_sha256": [sha256(answer).hexdigest() for answer in witnesses],
    }


def _series(starts: Iterable[int]) -> dict:
    rows = [audit_pair(first) for first in starts]
    n = len(rows)
    proved = sum(row["passed"] for row in rows)
    return {
        "pairs": n, "proven_pairs": proved, "cases": 2 * n,
        "reference_passed": sum(sum(row["reference_passed"]) for row in rows),
        "cross_rejected_only_closed_visibility": sum(sum(row["cross_rejected_only_closed_visibility"]) for row in rows),
        "coarse_depth_baseline_passed": sum(sum(row["coarse_depth_baseline_passed"]) for row in rows),
        "coarse_depth_baseline_full_pairs": sum(all(row["coarse_depth_baseline_passed"]) for row in rows),
        "deterministic_depth_blind_pass_upper_bound": n if proved == n else None,
        "depth_class_counts": dict(Counter(row["depth_class"] for row in rows)),
        "signed_slope_counts": dict(sorted(Counter(format(row["slope"], ".6f") for row in rows).items())),
        "depth_class_by_sign_counts": dict(sorted(Counter(
            f"{row['depth_class']}_{'positive' if row['slope'] > 0 else 'negative'}" for row in rows
        ).items())),
        "a_x_axis_orientation_counts": dict(Counter(str(row["a_x_axis"]) for row in rows)),
        "b_x_axis_orientation_counts": dict(Counter(str(row["b_x_axis"]) for row in rows)),
        "items": rows,
    }


def audit_report() -> dict:
    public, offline = _series(PUBLIC_PAIRS), _series(OFFLINE_PAIRS)
    return {
        "schema_version": 1, "task": BAND_TASK,
        "passed": all(series["proven_pairs"] == series["pairs"] for series in (public, offline)),
        "protocol": {
            "bound": "At fixed x and origin tile dimensions, the closed origin fraction in the central strip is "
                     "0.5 + (origin_y - edge_y(x))/tile_height. Monotonicity bounds the full accepted strip "
                     "by 0.102 mm plus roundoff. The paired strips are shifted by 1 mm and cannot intersect. "
                     "A deterministic strategy seeing the shared poses, slope and coarse depth class, but not "
                     "the exact survey, therefore cannot pass both members.",
            "baseline": "Uses the signed slope and coarse depth class, but always chooses the lower midpoint "
                        "of that class. This attains the 1/2 deterministic depth-blind ceiling.",
            "scope": "A center-line construction suffices for these symmetric rectangular tiles. This is not "
                     "evidence that clipping arbitrary polygons is required.",
        },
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
