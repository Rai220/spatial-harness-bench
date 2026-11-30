"""Offline baseline strategies and constructed counterexamples."""

from __future__ import annotations

import json
from dataclasses import replace
from xml.etree import ElementTree as ET

from .model import Instance
from .reference import base_overlay, placement, solve, target_overlay
from .svg import encode_answer
from .task import public_files

FIXED_ROLES = "fixed_roles_visible_targets_only"
STRATEGIES = ("copy_view_coordinates", "ignore_print_side", FIXED_ROLES, "analytical")
COUNTEREXAMPLES = ("anchor_without_correct_axes", "occlusion_blind_lower_first", "open_position_counterexample")


def fixed_roles_visible_targets_only(task_json: bytes) -> bytes:
    """Use only public visible targets and output formatting, with A/B fixed to top/bottom.

    This implementation intentionally does not call the reference, SVG writer,
    or geometry engine. Its applicability is the generated PF02 V0 family,
    not arbitrary fold templates or arbitrary visibility requirements.
    """
    spec = json.loads(task_json)
    if spec["task"] != "pf02":
        raise ValueError("fixed-role baseline applies only to PF02")
    targets = {req["marker"]: req for req in spec["requirements"] if req["visible"] is True}
    output = spec["answer"]
    tile = output["tile_size_mm"]
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                      viewBox=" ".join(map(str, output["viewBox"])), width=output["width"], height=output["height"])
    for marker, y_offset in (("mark-a", 0), ("mark-b", 140)):
        rule = targets[marker]
        x, y = rule["anchor"]
        group = ET.SubElement(root, "g", id=marker)
        for role, (dx, dy) in (("origin", (0, 0)), ("x-tip", rule["x_axis"]), ("y-tip", rule["y_axis"])):
            ET.SubElement(group, "rect", x=str(100 - (x + dx) - tile / 2),
                          y=str(y_offset - (y + dy) - tile / 2), width=str(tile), height=str(tile),
                          fill=output["palettes"][marker][role])
    return ET.tostring(root, encoding="utf-8") + b"\n"


def closed_requirements(instance: Instance) -> Instance:
    """Evaluator-only counterfactual: remove every open observation, not its SVG groups."""
    return replace(instance, requirements=tuple(rule for rule in instance.requirements if rule.state == "closed"))


def open_position_counterexample(instance: Instance) -> bytes:
    """Spoil the reference's open B position, preserving both visibility transitions."""
    if instance.task != "pf02":
        raise ValueError("open-state witness applies only to PF02")
    markers = placement(instance)
    markers["mark-b"] = {r: replace(t, x=t.x - 4) for r, t in markers["mark-b"].items()}
    return encode_answer(instance.template, markers)


def answer(instance: Instance, strategy: str) -> bytes:
    """Run a baseline; the fixed-role one gets only the public JSON."""
    if strategy == FIXED_ROLES:
        return fixed_roles_visible_targets_only(public_files(instance)["task.json"])
    if strategy == "analytical":
        return solve(instance)
    if strategy == "copy_view_coordinates":
        markers = target_overlay(instance)
    elif strategy == "ignore_print_side":
        markers = base_overlay(instance)
    else:
        raise ValueError(f"unknown PaperFold baseline: {strategy!r}")
    return encode_answer(instance.template, markers)


def counterexample(instance: Instance, name: str) -> bytes:
    """Construct a diagnostic candidate; this is not an independent solver."""
    if name == "open_position_counterexample":
        return open_position_counterexample(instance)
    if name == "occlusion_blind_lower_first":
        # The reference's deliberately lower-first search yields a masked
        # candidate in the overlap fixture, not a general no-occlusion result.
        markers = placement(instance, account_for_occlusion=False)
    elif name == "anchor_without_correct_axes":
        markers = placement(instance)
        for group in markers.values():
            origin = group["origin"]
            group["x-tip"] = replace(origin, x=origin.x + 2)
            group["y-tip"] = replace(origin, y=origin.y + 2)
    else:
        raise ValueError(f"unknown PaperFold counterexample: {name!r}")
    return encode_answer(instance.template, markers)
