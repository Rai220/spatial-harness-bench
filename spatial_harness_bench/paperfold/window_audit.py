"""Evaluator-only counterfactual audit for the opt-in PF02 visibility windows."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from .model import WINDOW_TASK, Instance
from .task import make_instance, public_files
from .verifier import Verdict, verify

PUBLIC_PAIRS = (0, 2, 8, 12, 20)
OFFLINE_PAIRS = range(1000, 1200, 2)

# The central region above y=42 is covered by the closed top flap. The
# witnesses stay far enough apart that all three tiles are covered or clear.
HIDDEN_Y = 37
VISIBLE_Y = 47


def _b_closed(rule: dict) -> bool:
    return rule["marker"] == "mark-b" and rule["state"] == "closed"


def pose_targets_only(task_json: bytes) -> bytes:
    """Drop only the tested clause; leave every other public field intact."""
    spec = json.loads(task_json)
    return json.dumps(spec | {"requirements": [r for r in spec["requirements"] if not _b_closed(r)]},
                      sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _without_b_closed_prompt(prompt: bytes) -> bytes:
    lines = prompt.splitlines(keepends=True)
    others = [line for line in lines if not line.startswith(b"- mark-b in closed:")]
    if len(lines) != len(others) + 1:
        raise ValueError("expected exactly one closed-B clause in prompt.txt")
    return b"".join(others)


def candidate_at_height(targets_json: bytes, b_y: float) -> bytes:
    """Construct an SVG at a fixed B height, without template geometry or the checker.

    Use the explicit inverse charts of the two chosen flaps. This is an
    independent analytical witness, not the production verifier or a general
    region solver.
    """
    spec = json.loads(targets_json)
    if spec["task"] != WINDOW_TASK:
        raise ValueError(f"expected {WINDOW_TASK} targets")
    answer = spec["answer"]
    size = answer["tile_size_mm"]
    target = {r["marker"]: r for r in spec["requirements"] if "anchor" in r or "anchor_window" in r}
    left, _, right, _ = target["mark-b"]["anchor_window"]
    centers = {"mark-a": target["mark-a"]["anchor"], "mark-b": ((left + right) / 2, b_y)}

    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=answer["width"], height=answer["height"],
                     viewBox=" ".join(map(str, answer["viewBox"])))
    for marker, y_intercept in (("mark-a", 0), ("mark-b", 140)):
        x, y = centers[marker]
        group = ET.SubElement(svg, "g", id=marker)
        for role, (dx, dy) in (("origin", (0, 0)), ("x-tip", target[marker]["x_axis"]),
                               ("y-tip", target[marker]["y_axis"])):
            ET.SubElement(group, "rect", x=str(100 - x - dx - size / 2), y=str(y_intercept - y - dy - size / 2),
                          width=str(size), height=str(size), fill=answer["palettes"][marker][role])
    return ET.tostring(svg, encoding="utf-8") + b"\n"


def solve(task_json: bytes) -> bytes:
    """Read the public closed-B clause and pick the matching witness."""
    spec = json.loads(task_json)
    visible = next(r["visible"] for r in spec["requirements"] if _b_closed(r))
    return candidate_at_height(pose_targets_only(task_json), VISIBLE_Y if visible else HIDDEN_Y)


def _unconstrained(instance: Instance) -> Instance:
    return replace(instance, requirements=tuple(
        r for r in instance.requirements if (r.marker, r.state) != ("mark-b", "closed")
    ))


def _failed_checks(verdict: Verdict) -> list[str]:
    return sorted(key for key, value in verdict.checks.items() if value is False)


def _pair(first: int) -> dict:
    hidden, visible = (make_instance(WINDOW_TASK, seed) for seed in (first, first + 1))
    hidden_files, visible_files = public_files(hidden), public_files(visible)
    hidden_json, visible_json = (files["task.json"] for files in (hidden_files, visible_files))
    targets = pose_targets_only(hidden_json)
    same_targets = (targets == pose_targets_only(visible_json)
                    and hidden_files["template.svg"] == visible_files["template.svg"]
                    and _without_b_closed_prompt(hidden_files["prompt.txt"]) ==
                    _without_b_closed_prompt(visible_files["prompt.txt"]))
    low, high = (candidate_at_height(targets, y) for y in (HIDDEN_Y, VISIBLE_Y))
    low_on_hidden, low_on_visible = verify(hidden, low), verify(visible, low)
    high_on_hidden, high_on_visible = verify(hidden, high), verify(visible, high)
    crossed = (
        not low_on_visible.passed and low_on_visible.codes == ("occluded",)
        and _failed_checks(low_on_visible) == ["visibility_closed_correct"]
        and not high_on_hidden.passed and high_on_hidden.codes == ("visible_when_hidden",)
        and _failed_checks(high_on_hidden) == ["visibility_closed_correct"]
    )

    relaxed = all(verify(_unconstrained(case), candidate).passed
                  for case in (hidden, visible) for candidate in (low, high))
    reference = [verify(hidden, solve(hidden_json)).passed, verify(visible, solve(visible_json)).passed]
    target = json.loads(targets)
    thresholds = target["visibility"]
    disjoint = thresholds["minimum_visible"] > thresholds["maximum_hidden"]
    window = next(r for r in target["requirements"] if "anchor_window" in r)
    a_target = next(r for r in target["requirements"] if "anchor" in r)
    return {
        "seeds": [first, first + 1],
        "same_public_inputs_after_removing_b_closed_clause": same_targets,
        "public_pose_only_sha256": sha256(targets).hexdigest(),
        "thresholds_disjoint": disjoint,
        "anchor_window": window["anchor_window"],
        "a_x_axis": a_target["x_axis"],
        "b_x_axis": window["x_axis"],
        "reference_passed": reference,
        "witnesses_pass_without_b_closed_clause": relaxed,
        "cross_rejections_only_closed_visibility": crossed,
        "fixed_height_y37": {"hidden_case": low_on_hidden.passed, "visible_case": low_on_visible.passed},
        "fixed_height_y47": {"hidden_case": high_on_hidden.passed, "visible_case": high_on_visible.passed},
        "cross_codes": {"y37_on_visible": low_on_visible.codes, "y47_on_hidden": high_on_hidden.codes},
        "witness_sha256": {"y37": sha256(low).hexdigest(), "y47": sha256(high).hexdigest()},
        "passed": (same_targets and disjoint and relaxed and crossed and all(reference)
                   and low_on_hidden.passed and high_on_visible.passed),
    }


def _series(pair_starts: Iterable[int]) -> dict:
    items = [_pair(first) for first in pair_starts]
    proven = sum(item["passed"] for item in items)
    return {
        "pairs": len(items),
        "cases": 2 * len(items),
        "proven_pairs": proven,
        "reference_passed": sum(sum(item["reference_passed"]) for item in items),
        "fixed_height_y37_passed": sum(sum(item["fixed_height_y37"].values()) for item in items),
        "fixed_height_y47_passed": sum(sum(item["fixed_height_y47"].values()) for item in items),
        "deterministic_pose_only_pass_upper_bound": len(items) if proven == len(items) else None,
        "unique_pose_only_inputs": len({item["public_pose_only_sha256"] for item in items}),
        "a_x_axis_orientation_counts": dict(Counter(str(item["a_x_axis"]) for item in items)),
        "b_x_axis_orientation_counts": dict(Counter(str(item["b_x_axis"]) for item in items)),
        "items": items,
    }


def audit_report() -> dict:
    """Check both directions on every pair, with no agent or model calls."""
    public, offline = _series(PUBLIC_PAIRS), _series(OFFLINE_PAIRS)
    return {
        "schema_version": 1,
        "task": WINDOW_TASK,
        "passed": all(series["proven_pairs"] == series["pairs"] for series in (public, offline)),
        "protocol": {
            "single_svg_for_both_states": True,
            "public_pair_seeds": "consecutive even/odd seeds",
            "bound": "At most one pass per pair for a deterministic strategy given the identical public files "
                     "after both copies of the closed-B clause are removed. The same rendered layer cannot meet "
                     "the disjoint hidden and visible thresholds for B in the same closed view.",
            "scope": "This demonstrates that the closed-state clause matters, not that solvers need general "
                     "polygon clipping or that independent random guesses have a deterministic 50% ceiling.",
        },
        "public": public,
        "offline": offline,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the JSON report to this path rather than stdout")
    args = parser.parse_args(argv)
    report = audit_report()
    data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is None:
        print(data, end="")
    else:
        try:
            with args.output.open("x", encoding="utf-8") as out:
                out.write(data)
        except OSError as exc:
            parser.error(str(exc))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
