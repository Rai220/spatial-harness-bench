"""Evaluator-only witnesses for the opt-in PF02 slanted-edge transfer task."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from .model import EDGE_TASK
from .task import make_instance, public_files
from .verifier import Verdict, verify

PUBLIC_BLOCKS = (0, 8, 32, 48, 72)
OFFLINE_BLOCKS = range(1024, 1824, 8)

LAYOUTS = ("shallow_ascends", "shallow_descends", "deep_ascends", "deep_descends")
B_WINDOW = (33, 38, 67, 47)


def _b_closed(rule: dict) -> bool:
    return (rule["marker"], rule["state"]) == ("mark-b", "closed")


def _case_target(spec: dict, marker: str) -> dict:
    return next(r for r in spec["requirements"] if r["marker"] == marker and ("anchor" in r or "anchor_window" in r))


def _edge(spec: dict) -> tuple[int, int]:
    # Project the two free corners using the closed top flap's explicit
    # analytic chart. No import of its production template or geometry helper.
    top = next(panel for panel in spec["panels"] if panel["id"] == "top")
    tips = sorted((100 - x, -y) for x, y in top["polygon_U"] if y < 0)
    if (len(top["polygon_U"]) != 4 or [x for x, _ in tips] != [15, 85]
        or {tuple(p) for p in top["polygon_U"] if p[1] == 0} != {(5, 0), (95, 0)}
        or {tuple(p) for p in top["hinge_U"]} != {(5, 0), (95, 0)}):
        raise ValueError("unexpected slanted top edge or hinge")
    return tips[0][1], tips[1][1]


def _answer(spec: dict, bx: float, by: float) -> bytes:
    frame = spec["answer"]
    size = frame["tile_size_mm"]
    a = _case_target(spec, "mark-a")
    b = _case_target(spec, "mark-b")
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=frame["width"], height=frame["height"],
                     viewBox=" ".join(map(str, frame["viewBox"])))
    for goal, center, y_intercept in ((a, a["anchor"], 0), (b, (bx, by), 140)):
        marker = goal["marker"]
        x, y = center
        group = ET.SubElement(svg, "g", id=marker)
        for role, (dx, dy) in (("origin", (0, 0)), ("x-tip", goal["x_axis"]), ("y-tip", goal["y_axis"])):
            ET.SubElement(group, "rect", x=str(100 - x - dx - size / 2), y=str(y_intercept - y - dy - size / 2),
                          width=str(size), height=str(size), fill=frame["palettes"][marker][role])
    return ET.tostring(svg, encoding="utf-8") + b"\n"


def solve(task_json: bytes) -> bytes:
    """Place B safely on the required side of the edge surveyed in public JSON."""
    spec = json.loads(task_json)
    if spec["task"] != EDGE_TASK:
        raise ValueError(f"expected {EDGE_TASK} targets")
    left, right = _edge(spec)
    visible = next(rule["visible"] for rule in spec["requirements"] if _b_closed(rule))
    # At y=38 or y=47, choosing the appropriate x gives all three tiles
    # clearance for every edge slope and marker orientation in this design.
    x = 66 if (right > left) != visible else 34
    return _answer(spec, x, 47 if visible else 38)


def _without_b_closed(spec: dict) -> dict:
    return spec | {"requirements": [rule for rule in spec["requirements"] if not _b_closed(rule)]}


def _without_b_closed_prompt(prompt: bytes) -> bytes:
    lines = prompt.splitlines(keepends=True)
    others = [line for line in lines if not line.startswith(b"- mark-b in closed:")]
    if len(lines) != len(others) + 1:
        raise ValueError("expected exactly one closed-B clause in prompt.txt")
    return b"".join(others)


def _only_closed_visibility(verdict: Verdict, code: str) -> bool:
    return (not verdict.passed and verdict.codes == (code,)
            and {key for key, value in verdict.checks.items() if value is False} == {"visibility_closed_correct"})


def _depth_conflicts(specs: list[dict]) -> bool:
    """Check the premise for the geometric 6/8 bound at each surveyed edge."""
    edges = list(map(_edge, specs))
    if not (edges[0] == edges[1][::-1] and edges[2] == edges[3][::-1]
            and edges[0][0] < edges[0][1] and edges[2][0] < edges[2][1]):
        return False
    for spec, (left, right) in zip(specs, edges, strict=True):
        # The B window lies strictly between the open projection of each
        # side flap. Top and base have no printed face there, and bottom
        # retains its chart in both states: the B anchor uses the same V
        # chart for the following conflict argument in either state.
        bounds = spec["camera"]["view_bounds_V"]
        matrix = spec["camera"]["unfolded_U_to_V"]
        if bounds != [0, 0, 100, 70] or matrix != {"a": -1, "b": 0, "c": 0, "d": 1, "tx": 100, "ty": 0}:
            return False
        panels = {panel["id"]: panel for panel in spec["panels"]}
        states = {state: {p["panel"]: p["angle"] for p in entry["poses_far_to_near"]}
                  for state, entry in spec["states"].items()}
        if states != {"open": {"base": 0, "top": 0, "bottom": 180, "left": 180, "right": 180},
                      "closed": {"base": 0, "top": 180, "bottom": 180, "left": 180, "right": 180}}:
            return False
        if (tuple(_case_target(spec, "mark-b")["anchor_window"]) != B_WINDOW
            or {x for x, _ in panels["left"]["hinge_U"]} != {0}
            or {x for x, _ in panels["right"]["hinge_U"]} != {100}):
            return False
        leftmost_v = min(x + 100 for x, _ in panels["left"]["polygon_U"])
        rightmost_v = max(x - 100 for x, _ in panels["right"]["polygon_U"])
        if not (rightmost_v < B_WINDOW[0] and leftmost_v > B_WINDOW[2]):
            return False
        if spec["states"]["closed"]["poses_far_to_near"][-1]["panel"] != "top":
            return False
        depth = (left + right) / 2
        slope = abs(right - left) / 70
        radius = (spec["answer"]["tile_size_mm"] + spec["answer"]["tile_size_tolerance_mm"]) / 2
        # The free corners are at V_x=15 and 85; the attached corners
        # extend beyond them. All possible origin tiles are strictly in
        # the central strip where the slanted segment bounds the mask.
        if not (15 < B_WINDOW[0] - radius and B_WINDOW[2] + radius < 85 and B_WINDOW[1] > radius):
            return False
        # On the unfavorable half, a shallow mask's edge is too high to
        # cover even the origin, or a deep mask's edge is too low to reveal
        # it. Include the worst-case horizontal and vertical tile extents.
        clearance = (B_WINDOW[1] - depth if depth < 40 else depth - B_WINDOW[3])
        if clearance <= radius * (1 + slope):
            return False
    # These are the same two requirements as used by the ceiling proof.
    return (sum(edges[0]) / 2 < B_WINDOW[1] and sum(edges[2]) / 2 > B_WINDOW[3]
            and all(spec["visibility"]["minimum_visible"] > spec["visibility"]["maximum_hidden"]
                    for spec in specs))


def audit_block(first: int) -> dict:
    """Check one eight-seed block without invoking a harness or model."""
    if type(first) is not int or not 0 <= first < 2**63 - 7 or first % 8:
        raise ValueError("block start must be a nonnegative signed-64-bit multiple of eight")
    instances = [make_instance(EDGE_TASK, first + offset) for offset in range(8)]
    bundles = list(map(public_files, instances))
    specs = [json.loads(b["task.json"]) for b in bundles]
    witnesses = [solve(b["task.json"]) for b in bundles]
    cases = [verify(inst, answer) for inst, answer in zip(instances, witnesses, strict=True)]

    targets = [_without_b_closed(spec) for spec in specs]
    same_non_geometry = all({k: v for k, v in target.items() if k != "panels"}
                            == {k: v for k, v in targets[0].items() if k != "panels"} for target in targets)
    same_fixed_panels = all([p for p in spec["panels"] if p["id"] != "top"]
                            == [p for p in specs[0]["panels"] if p["id"] != "top"] for spec in specs)
    same_other_prompt = len({_without_b_closed_prompt(b["prompt.txt"]) for b in bundles}) == 1
    rows = []
    for layout, name in enumerate(LAYOUTS):
        ix = 2 * layout
        h, v = instances[ix:ix + 2]
        sh, sv = bundles[ix:ix + 2]
        lower, upper = witnesses[ix:ix + 2]
        cross = (verify(h, upper), verify(v, lower))
        relaxed = [replace(case, requirements=tuple(r for r in case.requirements
                           if (r.marker, r.state) != ("mark-b", "closed"))) for case in (h, v)]
        rows.append({
            "layout": name,
            "seeds": [h.seed, v.seed],
            "tip_depths_v": _edge(specs[ix]),
            "only_closed_clause_differs": (targets[ix] == targets[ix + 1] and same_other_prompt
                                           and sh["template.svg"] == sv["template.svg"]
                                           and sh["task.json"] != sv["task.json"]
                                           and sh["prompt.txt"] != sv["prompt.txt"]),
            "reference_passed": [cases[ix].passed, cases[ix + 1].passed],
            "cross_codes": [cross[0].codes, cross[1].codes],
            "both_cross_rejected_only_closed_visibility": (
                _only_closed_visibility(cross[0], "visible_when_hidden")
                and _only_closed_visibility(cross[1], "occluded")),
            "both_witnesses_pass_without_closed_clause": all(verify(case, answer).passed
                                                            for case in relaxed for answer in (lower, upper)),
            "witness_sha256": [sha256(lower).hexdigest(), sha256(upper).hexdigest()],
        })

    # Cross the slopes while keeping the same visibility clause, first for
    # the two shallow/hidden cases and then for the two deep/visible cases.
    transfers = {}
    for name, left, right, code in (("shallow_hidden", 0, 2, "visible_when_hidden"),
                                    ("deep_visible", 5, 7, "occluded")):
        probes = (verify(instances[right], witnesses[left]), verify(instances[left], witnesses[right]))
        transfers[name] = {"seeds": [first + left, first + right], "codes": [p.codes for p in probes],
                           "rejected_only_closed_visibility": all(_only_closed_visibility(p, code) for p in probes)}

    blind = {x: [verify(inst, _answer(spec, x, 47 if offset % 2 else 38)).passed
                 for offset, (inst, spec) in enumerate(zip(instances, specs, strict=True))] for x in (50, 66)}
    premise = _depth_conflicts(specs[::2])
    valid = (same_non_geometry and same_fixed_panels and same_other_prompt and premise
             and len({row["tip_depths_v"] for row in rows}) == 4
             and all(all(row["reference_passed"]) and row["only_closed_clause_differs"]
                     and row["both_cross_rejected_only_closed_visibility"]
                     and row["both_witnesses_pass_without_closed_clause"] for row in rows)
             and all(row["rejected_only_closed_visibility"] for row in transfers.values())
             and sum(blind[50]) == 4 and sum(blind[66]) == 6)
    return {
        "seed_start": first, "passed": valid, "same_non_geometry_inputs": same_non_geometry and same_other_prompt,
        "same_fixed_panels": same_fixed_panels, "depth_conflict_premise": premise,
        "a_x_axis": _case_target(specs[0], "mark-a")["x_axis"], "b_x_axis": _case_target(specs[0], "mark-b")["x_axis"],
        "layouts": rows, "slope_transfer_witnesses": transfers, "fixed_x_50": blind[50], "fixed_x_66": blind[66],
    }


def _series(starts: Iterable[int]) -> dict:
    rows = [audit_block(first) for first in starts]
    n = len(rows)
    proven = sum(row["passed"] for row in rows)
    pairs = [pair for row in rows for pair in row["layouts"]]
    survey = {name: dict(sorted(Counter(
        "/".join(map(str, pair["tip_depths_v"])) for pair in pairs if pair["layout"] == name
    ).items())) for name in LAYOUTS}
    return {
        "blocks": n, "proven_blocks": proven, "pairs": 4 * n, "cases": 8 * n,
        "reference_passed": sum(sum(pair["reference_passed"]) for pair in pairs),
        "cross_rejected_only_closed_visibility": 2 * sum(pair["both_cross_rejected_only_closed_visibility"] for pair in pairs),
        "slope_transfers_rejected_only_closed_visibility": 2 * sum(
            item["rejected_only_closed_visibility"] for row in rows for item in row["slope_transfer_witnesses"].values()),
        "fixed_x_50_passed": sum(sum(row["fixed_x_50"]) for row in rows),
        "fixed_x_66_passed": sum(sum(row["fixed_x_66"]) for row in rows),
        "deterministic_layout_blind_pass_upper_bound": 6 * n if proven == n else None,
        "a_x_axis_orientation_counts": dict(Counter(str(row["a_x_axis"]) for row in rows)),
        "b_x_axis_orientation_counts": dict(Counter(str(row["b_x_axis"]) for row in rows)),
        "tip_depth_counts_by_layout": survey,
        "items": rows,
    }


def audit_report() -> dict:
    public, offline = _series(PUBLIC_BLOCKS), _series(OFFLINE_BLOCKS)
    return {
        "schema_version": 1, "task": EDGE_TASK,
        "passed": all(series["proven_blocks"] == series["blocks"] for series in (public, offline)),
        "protocol": {
            "block_order": "shallow ascending, shallow descending, deep ascending, deep descending; each hidden then visible",
            "bound": "An open-valid B must use the unchanged bottom carrier. For hidden B, one of the two opposite "
                     "shallow edges leaves the origin visible at every allowed anchor; for visible B, one of the "
                     "opposite deep edges hides it. A deterministic answer using only shared inputs and the "
                     "visibility clause must give the same layer across layouts, so it loses at least one of "
                     "four cases for each clause (at most 6/8 per block).",
            "scope": "The task distinguishes transfer using the surveyed slanted edge from blindness to its "
                     "layout. The witness uses the slope sign, without its magnitude or absolute depth; this "
                     "does not demonstrate a need for exact depth estimation or general polygon clipping.",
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
            with args.output.open("x", encoding="utf-8") as out:
                out.write(data)
        except OSError as exc:
            parser.error(str(exc))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
