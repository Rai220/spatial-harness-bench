"""Independent fixed-dart inverse witnesses and fold ablations for PF03."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

PUBLIC_SEEDS = tuple(range(5))
OFFLINE_SEEDS = range(1000, 1100)
_PALETTES = {
    "mark-a": ("#e53935", "#43a047", "#1e88e5"),
    "mark-b": ("#8e24aa", "#00acc1", "#fb8c00"),
}
_BASELINES = ("omit_nose_reflection", "swap_wing")

type ExactPoint = tuple[Fraction, Fraction]


def unfolded_point(point: ExactPoint, view: str, span_sign: int, *, omit_nose_reflection: bool = False) -> ExactPoint:
    """Inverse of the independently derived fixed-dart camera map.

    For folded wing radius r and U-length y the unsigned span is
    (60r-11y)/61 and fore-aft is (11r+60y)/61. The two rows are perpendicular
    unit vectors, so their transpose recovers (r,y). The nose flap is a
    planar reflection in the line r=2y before the wings move; its
    inverse is itself. Looking from the underside flips the span.
    """
    if span_sign not in (-1, 1):
        raise ValueError("span sign must be -1 or 1")
    span, down = point
    span *= span_sign
    r = (60 * span + 11 * down) / 61
    y = (-11 * span + 60 * down) / 61
    if view == "top":
        return span_sign * r, y
    if view != "bottom":
        raise ValueError("not a PF03 view")
    if not omit_nose_reflection:
        r, y = (3 * r + 4 * y) / 5, (4 * r - 3 * y) / 5
    return -span_sign * r, y


def _point(value: list) -> ExactPoint:
    a, b = value
    return Fraction(str(a)), Fraction(str(b))


def _targets(spec: dict) -> dict:
    if spec["task"] != "pf03":
        raise ValueError("expected PF03 targets")
    targets = {rule["marker"]: rule for rule in spec["requirements"] if rule["visible"]}
    if set(targets) != set(_PALETTES) or (targets["mark-a"]["state"], targets["mark-b"]["state"]) != ("top", "bottom"):
        raise ValueError("expected one visible target per marker in the fixed PF03 view")
    return targets


def _answer(spec: dict, baseline: str | None = None) -> bytes:
    targets = _targets(spec)
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="96mm" height="120mm" viewBox="-48 0 96 120">']
    for marker, palette in _PALETTES.items():
        target = targets[marker]
        x, y = _point(target["anchor"])
        if not x:
            raise ValueError("the PF03 marker must have a nonzero span")
        sign = -1 if x < 0 else 1
        xa, ya = _point(target["x_axis"])
        xb, yb = _point(target["y_axis"])
        lines.append(f'<g id="{marker}">')
        for point, color in zip(((x, y), (x + xa, y + ya), (x + xb, y + yb)), palette, strict=True):
            u, v = unfolded_point(point, target["state"], sign, omit_nose_reflection=baseline == "omit_nose_reflection")
            if marker == "mark-a" and baseline == "swap_wing":
                u = -u
            lines.append(f'<rect x="{float(u - Fraction(1, 2)):.12f}" y="{float(v - Fraction(1, 2)):.12f}" '
                         f'width="1" height="1" fill="{color}"/>')
        lines.append("</g>")
    return ("\n".join([*lines, "</svg>"]) + "\n").encode()


def solve(task_json: bytes) -> bytes:
    """Build a valid SVG using only the public targets and fixed-dart algebra."""
    return _answer(json.loads(task_json))


def audit_case(seed: int) -> dict:
    from .task import make_instance, public_files
    from .verifier import verify

    case = make_instance("pf03", seed)
    task_json = public_files(case)["task.json"]
    spec = json.loads(task_json)
    target = _targets(spec)
    reference = solve(task_json)
    verdict = verify(case, reference)
    by_view = {(o.marker, o.state): o for o in verdict.observations}
    expected = {"mark-a": "top", "mark-b": "bottom"}
    checks = {
        "visible": all(
            (obs := by_view.get((marker, view))) is not None and obs.print_visible
            and min(obs.visible_fractions.values()) >= 0.99
            for marker, view in expected.items()
        ),
        "hidden_in_other_view": all(
            (obs := by_view.get((marker, "bottom" if view == "top" else "top"))) is not None
            and max(obs.visible_fractions.values()) <= 0.01
            for marker, view in expected.items()
        ),
    }
    ablations = {baseline: verify(case, _answer(spec, baseline)) for baseline in _BASELINES}
    omit, swap = (ablations[name] for name in _BASELINES)
    ablations_diagnostic = {
        # Omitting the reflection places B at the *correct projected pose*
        # on the wing's wrong face, rather than on the actual nose material.
        "omit_nose_reflection": (
            "wrong_side" in omit.codes and omit.checks["print_side_correct"] is False
            and all(omit.checks[name] is True for name in (
                "geometry_valid", "position_correct", "orientation_correct", "chirality_correct"))
        ),
        "swap_wing": (
            "wrong_position" in swap.codes and swap.checks["position_correct"] is False
            and all(swap.checks[name] is True for name in (
                "geometry_valid", "print_side_correct", "visibility_top_correct", "visibility_bottom_correct"))
        ),
    }
    return {
        "seed": seed,
        "passed": verdict.passed and all(checks.values()) and all(ablations_diagnostic.values()),
        "reference_passed": verdict.passed,
        "reference_codes": verdict.codes,
        "diagnostic_checks": checks,
        "ablation_codes": {name: value.codes for name, value in ablations.items()},
        "ablations_diagnostic": ablations_diagnostic,
        "span": {marker: "negative" if rule["anchor"][0] < 0 else "positive" for marker, rule in target.items()},
        "task_sha256": sha256(task_json).hexdigest(),
        "answer_sha256": sha256(reference).hexdigest(),
    }


def _series(seeds: Iterable[int]) -> dict:
    rows = [audit_case(seed) for seed in seeds]
    return {
        "cases": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "reference_passed": sum(r["reference_passed"] for r in rows),
        "ablations_rejected": {baseline: sum(bool(r["ablation_codes"][baseline]) for r in rows) for baseline in _BASELINES},
        "span_profile": {marker: dict(Counter(r["span"][marker] for r in rows)) for marker in _PALETTES},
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
