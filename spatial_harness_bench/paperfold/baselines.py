"""Offline diagnostic strategies, not available in an agent's input directory."""

from __future__ import annotations

from dataclasses import replace

from .model import Instance
from .reference import base_overlay, placement, solve, target_overlay
from .svg import encode_answer

STRATEGIES = ("copy_view_coordinates", "anchor_only", "ignore_print_side", "ignore_occlusion",
              "pf02_closed_only", "analytical")


def closed_requirements(instance: Instance) -> Instance:
    """Evaluator-only counterfactual: remove every open observation, not its SVG groups."""
    return replace(instance, requirements=tuple(rule for rule in instance.requirements if rule.state == "closed"))


def open_witness(instance: Instance) -> bytes:
    """Move B four mm left in U, so it remains hidden in closed V0 instances."""
    if instance.task != "pf02":
        raise ValueError("open-state witness applies only to PF02")
    markers = placement(instance)
    markers["mark-b"] = {r: replace(t, x=t.x - 4) for r, t in markers["mark-b"].items()}
    return encode_answer(instance.template, markers)


def answer(instance: Instance, strategy: str) -> bytes:
    """Construct one strategy's candidate; inapplicable cases may raise ValueError."""
    if strategy == "analytical":
        return solve(instance)
    if strategy == "pf02_closed_only":
        return open_witness(instance)
    if strategy == "copy_view_coordinates":
        markers = target_overlay(instance)
    elif strategy == "ignore_print_side":
        markers = base_overlay(instance)
    elif strategy == "ignore_occlusion":
        markers = placement(instance, account_for_occlusion=False)
    elif strategy == "anchor_only":
        markers = placement(instance)
        for group in markers.values():
            origin = group["origin"]
            group["x-tip"] = replace(origin, x=origin.x + 2)
            group["y-tip"] = replace(origin, y=origin.y + 2)
    else:
        raise ValueError(f"unknown PaperFold diagnostic strategy: {strategy!r}")
    return encode_answer(instance.template, markers)
