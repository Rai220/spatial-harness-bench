"""Independent triangle-area witnesses and shortcut audits for PF02-area."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from fractions import Fraction
from hashlib import sha256
from math import sqrt
from pathlib import Path

from .band_audit import FOLD_ANGLES, ROUNDING_BUDGET
from .edge_audit import B_WINDOW, _answer, _case_target, _only_closed_visibility, _without_b_closed_prompt
from .model import AREA_TASK
from .task import make_instance, public_files
from .verifier import Verdict, verify

PUBLIC_PAIRS = (0, 2, 4, 8, 14)
OFFLINE_PAIRS = range(1024, 1224, 2)
TARGET_BANDS = ((Fraction(9, 50), Fraction(11, 50)), (Fraction(39, 50), Fraction(41, 50)))
MIDPOINT_X = 50
TIP_X = (22, 78)


def _band(spec: dict) -> tuple[Fraction, ...]:
    rule = next(r for r in spec["requirements"] if (r["marker"], r["state"]) == ("mark-b", "closed"))
    return tuple(Fraction(str(number)) for number in rule["origin_visible_fraction_range"])


def _survey(spec: dict) -> tuple[Fraction, Fraction]:
    """Read the top's free-edge slope and midpoint in V without production geometry."""
    top = next(panel for panel in spec["panels"] if panel["id"] == "top")
    tips = sorted((100 - x, -y) for x, y in top["polygon_U"] if y < 0)
    hinge = {(5, 0), (95, 0)}
    if (len(top["polygon_U"]) != 4 or tuple(x for x, _ in tips) != TIP_X
        or {tuple(p) for p in top["polygon_U"] if p[1] == 0} != hinge
        or {tuple(p) for p in top["hinge_U"]} != hinge):
        raise ValueError("unexpected PF02-area top polygon")
    left, right = tips[0][1], tips[1][1]
    return Fraction(right - left, TIP_X[1] - TIP_X[0]), Fraction(left + right, 2)


def _triangle_offset(target: Fraction, aspect_slope: Fraction) -> float:
    """Invert the corner area: q = ((1+k)/2 + t)^2/(2k), with t=d/h."""
    q = min(target, 1 - target)
    k = float(aspect_slope)
    corner = sqrt(2 * k * float(q))
    if not 0 < corner < min(1, k):
        raise ValueError("fraction does not lie in the strict triangular clipping branch")
    lower = corner - (1 + k) / 2
    return lower if target < Fraction(1, 2) else -lower


def solve(task_json: bytes) -> bytes:
    """Solve a public case analytically, without production clipping or geometry helpers."""
    spec = json.loads(task_json)
    if spec["task"] != AREA_TASK:
        raise ValueError(f"expected {AREA_TASK} targets")
    slope, midpoint = _survey(spec)
    low, high = _band(spec)
    side = spec["answer"]["tile_size_mm"]
    offset = _triangle_offset((low + high) / 2, abs(slope))
    return _answer(spec, MIDPOINT_X, float(midpoint) + side * offset)


def _without_band(spec: dict) -> dict:
    return spec | {"requirements": [
        ({k: v for k, v in r.items() if k != "origin_visible_fraction_range"}
         if (r["marker"], r["state"]) == ("mark-b", "closed") else r)
        for r in spec["requirements"]
    ]}


def _linear_bound(spec: dict) -> Fraction:
    """Lower bound the 20% linear-displacement shortcut for all allowed rectangles."""
    slope, _ = _survey(spec)
    panel = {p["id"]: p for p in spec["panels"]}
    poses = {state: entry["poses_far_to_near"] for state, entry in spec["states"].items()}
    angles = {state: {p["panel"]: p["angle"] for p in entries} for state, entries in poses.items()}
    window = tuple(_case_target(spec, "mark-b")["anchor_window"])
    matrix = spec["camera"]["unfolded_U_to_V"]
    if (angles != FOLD_ANGLES or [p["panel"] for p in poses["closed"]][-2:] != ["bottom", "top"]
        or window != B_WINDOW or spec["camera"]["view_bounds_V"] != [0, 0, 100, 70]
        or matrix != {"a": -1, "b": 0, "c": 0, "d": 1, "tx": 100, "ty": 0}):
        raise ValueError("unexpected PF02-area fold or frame")
    if ({x for x, _ in panel["left"]["hinge_U"]} != {0}
        or {x for x, _ in panel["right"]["hinge_U"]} != {100}
        or {y for _, y in panel["bottom"]["hinge_U"]} != {70}
        or max(x - 100 for x, _ in panel["right"]["polygon_U"]) >= window[0]
        or min(x + 100 for x, _ in panel["left"]["polygon_U"]) <= window[2]):
        raise ValueError("B's open window does not isolate the unchanged bottom carrier")
    nominal, tol = (Fraction(str(spec["answer"][k])) for k in ("tile_size_mm", "tile_size_tolerance_mm"))
    lo, hi = nominal - tol, nominal + tol
    radius = hi / 2
    if not (TIP_X[0] < window[0] - radius and window[2] + radius < TIP_X[1]
            and 0 < window[1] - radius and window[3] + radius < 70):
        raise ValueError("origin tile may cross the frame or the tip's end")
    k_lo, k_hi = abs(slope) * lo / hi, abs(slope) * hi / lo

    # At t=-0.3 the exposed corner has normalized horizontal and vertical
    # legs (0.2+k/2)/k and 0.2+k/2. Both remain within the rectangle for all k.
    if not Fraction(2, 5) < k_lo <= k_hi < Fraction(8, 5):
        raise ValueError("linear shortcut is not in the required corner-area branch")
    # ((1+k)/2-0.3)^2/(2k) = k/8+1/10+1/(50k), increasing for k>0.4.
    lower = k_lo / 8 + Fraction(1, 10) + 1 / (50 * k_lo)
    if lower <= TARGET_BANDS[0][1] + ROUNDING_BUDGET or 1 - lower >= TARGET_BANDS[1][0] - ROUNDING_BUDGET:
        raise ValueError("the linear shortcut can meet the requested band")
    return lower


def _origin_fraction(verdict: Verdict) -> float:
    observation = next(o for o in verdict.observations if (o.marker, o.state) == ("mark-b", "closed"))
    return observation.visible_fractions["origin"]


def audit_pair(first: int) -> dict:
    """Check live-ready matched inputs, geometric witnesses, and both ablations."""
    if type(first) is not int or not 0 <= first < 2**63 - 1 or first % 2:
        raise ValueError("pair start must be a nonnegative even signed-64-bit seed")
    instances = [make_instance(AREA_TASK, first + offset) for offset in range(2)]
    bundles = list(map(public_files, instances))
    specs = [json.loads(bundle["task.json"]) for bundle in bundles]
    target_bands = tuple(map(_band, specs))
    matched = (_without_band(specs[0]) == _without_band(specs[1])
               and bundles[0]["template.svg"] == bundles[1]["template.svg"]
               and _without_b_closed_prompt(bundles[0]["prompt.txt"]) == _without_b_closed_prompt(bundles[1]["prompt.txt"]))
    bound = min(map(_linear_bound, specs))
    witnesses = [solve(bundle["task.json"]) for bundle in bundles]
    positives = [verify(case, witness) for case, witness in zip(instances, witnesses, strict=True)]
    fractions = list(map(_origin_fraction, positives))
    crossed = [verify(case, witness) for case, witness in zip(instances, reversed(witnesses), strict=True)]
    centers, linear, tuned = [], [], []
    for case, spec, band in zip(instances, specs, target_bands, strict=True):
        _, midpoint = _survey(spec)
        expect = sum(band) / 2
        side = spec["answer"]["tile_size_mm"]
        centers.append(verify(case, _answer(spec, MIDPOINT_X, float(midpoint))))
        linear_y = float(midpoint) + side * float(expect - Fraction(1, 2))
        linear.append(verify(case, _answer(spec, MIDPOINT_X, linear_y)))
        tuned_offset = 0.35 if expect > Fraction(1, 2) else -0.35
        tuned.append(verify(case, _answer(spec, MIDPOINT_X, float(midpoint) + side * tuned_offset)))

    def rejected(v: Verdict) -> bool:
        return _only_closed_visibility(v, "wrong_visibility_fraction")

    passed = (matched and target_bands == TARGET_BANDS
              and all(v.passed for v in positives)
              and all(abs(q - p) < 1e-8 for q, p in zip(fractions, (0.2, 0.8), strict=True))
              and all(rejected(v) for cases in (crossed, centers, linear) for v in cases))
    slope, midpoint = _survey(specs[0])
    return {
        "first_seed": first,
        "passed": passed,
        "matched_except_target_fraction": matched,
        "slope": float(slope),
        "edge_midpoint_y": float(midpoint),
        "a_axis": _case_target(specs[0], "mark-a")["x_axis"],
        "b_axis": _case_target(specs[0], "mark-b")["x_axis"],
        "target_bands": [[float(f) for f in band] for band in target_bands],
        "reference_passed": [v.passed for v in positives],
        "reference_visible_fractions": fractions,
        "cross_rejected_only_closed_visibility": list(map(rejected, crossed)),
        "center_shortcut_passed": [v.passed for v in centers],
        "linear_shortcut_passed": [v.passed for v in linear],
        "linear_nominal_visible_fractions": list(map(_origin_fraction, linear)),
        "tuned_fixed_offset_passed": [v.passed for v in tuned],
        "tuned_fixed_offset_visible_fractions": list(map(_origin_fraction, tuned)),
        "all_dimensions_linear_low_fraction_lower_bound": float(bound),
        "witness_sha256": [sha256(w).hexdigest() for w in witnesses],
    }


def _series(starts: Iterable[int]) -> dict:
    rows = [audit_pair(first) for first in starts]
    sums = {key: sum(sum(row[key]) for row in rows) for key in
            ("reference_passed", "cross_rejected_only_closed_visibility", "center_shortcut_passed",
             "linear_shortcut_passed", "tuned_fixed_offset_passed")}
    return {
        "pairs": len(rows), "cases": 2 * len(rows), "proven_pairs": sum(row["passed"] for row in rows),
        **sums,
        "directions": dict(Counter("ascending" if row["slope"] > 0 else "descending" for row in rows)),
        "absolute_slope_counts": dict(Counter(format(abs(row["slope"]), ".6f") for row in rows)),
        "edge_midpoint_counts": dict(Counter(str(row["edge_midpoint_y"]) for row in rows)),
        "a_axis_rotation_counts": dict(Counter(str(row["a_axis"]) for row in rows)),
        "b_axis_rotation_counts": dict(Counter(str(row["b_axis"]) for row in rows)),
        "minimum_linear_low_fraction_over_all_dimensions": min(row["all_dimensions_linear_low_fraction_lower_bound"] for row in rows),
        "items": rows,
    }


def audit_report() -> dict:
    public, offline = _series(PUBLIC_PAIRS), _series(OFFLINE_PAIRS)
    return {
        "schema_version": 1, "task": AREA_TASK,
        "passed": all(series["pairs"] == series["proven_pairs"] for series in (public, offline)),
        "protocol": {
            "pairing": "Identical template, camera, and pose targets; only closed B origin fraction changes.",
            "baseline": "Centering gives 50%; using the linear displacement d/h = q-0.5 at q=0.20 or 0.80 gives too much "
                        "for the low band and too little for the high band, even with independent allowed "
                        "tile width/height. The 20% lower bound is increasing for k=|slope|*w/h>0.4.",
            "tuned_comparator": "Choose a fixed signed offset of 0.35 tile heights from the surveyed midpoint. "
                                "Outcome is reported but not a gate.",
            "scope": "An analytic triangular corner intersection suffices. These narrow slope and target "
                     "ranges also admit a tuned constant-offset heuristic, so exact clipping is not necessary.",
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
