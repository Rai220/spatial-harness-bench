"""Exact public-input witnesses and single-failure ablations for PF04."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

PUBLIC_SEEDS = tuple(range(5))
OFFLINE_SEEDS = range(1000, 1100)
_BASELINE_FAILURES = {
    "independent_window_centers": ("seam_position_correct", "wrong_seam_position"),
    "flip_bottom_drift": ("seam_tangent_correct", "wrong_seam_tangent"),
}
_CHECKS = {"format_valid", "geometry_valid", "position_correct", "seam_position_correct", "seam_tangent_correct"}
_HALF = Decimal("0.5")


def _window(value: Iterable[object]) -> tuple[Decimal, Decimal]:
    low, high = (Decimal(str(endpoint)) for endpoint in value)
    if not low.is_finite() or not high.is_finite() or low > high:
        raise ValueError("expected a finite inclusive endpoint window")
    return low, high


def _polygon(face: str, edge_x: int, edge_y: Decimal, inner_drift: int) -> str:
    inner_x, inner_y = edge_x - 4, edge_y + inner_drift
    vertices = ((inner_x, inner_y - _HALF), (edge_x, edge_y - _HALF),
                (edge_x, edge_y + _HALF), (inner_x, inner_y + _HALF))
    points = " ".join(f"{x},{y:f}" for x, y in vertices)
    return f'<polygon id="{face}-ink" fill="#2166ac" points="{points}"/>'


def _answer(spec: dict, baseline: str | None = None) -> bytes:
    if spec["task"] != "pf04":
        raise ValueError("expected a PF04 box task")
    length, width, height = spec["box_dimensions"]
    east = _window(spec["seam"]["east"]["t_window"])
    bottom = _window(spec["seam"]["bottom"]["t_window"])
    low, high = max(east[0], bottom[0]), min(east[1], bottom[1])
    if low > high:
        raise ValueError("expected overlapping PF04 endpoint windows")
    east_t = bottom_t = (low + high) / 2
    if baseline == "independent_window_centers":
        east_t, bottom_t = (east[0] + east[1]) / 2, (bottom[0] + bottom[1]) / 2
    elif baseline not in (None, "flip_bottom_drift"):
        raise ValueError(f"unknown PF04 ablation: {baseline}")

    # The east edge's U-y is t, and the bottom's reversed U-y is 2W+H-t.
    # The east incoming tangent is (0,+1,-4) in W. The bottom outgoing
    # tangent (-4,+1,0) becomes (0,+1,-4) when unfolded around the seam.
    end_y = 2 * width + height
    width_u, height_u = length + 2 * height, end_y + height
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_u}mm" height="{height_u}mm" '
             f'viewBox="{-height} {-height} {width_u} {height_u}">',
             _polygon("east", length + height, east_t, -1),
             _polygon("bottom", length, end_y - bottom_t, 1 if baseline == "flip_bottom_drift" else -1),
             "</svg>"]
    return ("\n".join(lines) + "\n").encode("utf-8")


def solve(task_json: bytes) -> bytes:
    """Find the common endpoint and align both strips from public JSON alone."""
    return _answer(json.loads(task_json))


def audit_case(seed: int) -> dict:
    from .task import make_instance, public_files
    from .verifier import verify

    case = make_instance("pf04", seed)
    task_json = public_files(case)["task.json"]
    spec = json.loads(task_json)
    witness = solve(task_json)
    reference = verify(case, witness)
    ablations = {name: verify(case, _answer(spec, name)) for name in _BASELINE_FAILURES}
    diagnostic = {
        name: (not result.passed and result.codes == (code,)
               and result.checks == {check: check != failed_check for check in _CHECKS})
        for name, (failed_check, code) in _BASELINE_FAILURES.items()
        for result in (ablations[name],)
    }
    return {
        "seed": seed,
        "box_dimensions": spec["box_dimensions"],
        "passed": reference.passed and reference.checks == dict.fromkeys(_CHECKS, True) and all(diagnostic.values()),
        "reference_passed": reference.passed,
        "reference_checks": reference.checks,
        "ablation_codes": {name: result.codes for name, result in ablations.items()},
        "ablations_diagnostic": diagnostic,
        "task_sha256": sha256(task_json).hexdigest(),
        "answer_sha256": sha256(witness).hexdigest(),
    }


def _series(seeds: Iterable[int]) -> dict:
    rows = [audit_case(seed) for seed in seeds]
    return {
        "cases": len(rows),
        "passed": sum(row["passed"] for row in rows),
        "reference_passed": sum(row["reference_passed"] for row in rows),
        "ablations_rejected": {name: sum(row["ablations_diagnostic"][name] for row in rows)
                               for name in _BASELINE_FAILURES},
        "distinct_dimension_triples": len({tuple(row["box_dimensions"]) for row in rows}),
        "items": rows,
    }


def audit_report() -> dict:
    public, offline = _series(PUBLIC_SEEDS), _series(OFFLINE_SEEDS)
    return {
        "public": public,
        "offline": offline,
        "passed": all(series["passed"] == series["cases"] for series in (public, offline)),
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
