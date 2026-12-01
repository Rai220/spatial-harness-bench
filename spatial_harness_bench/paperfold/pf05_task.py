"""PF05’s matched aperture pairs on one double-blintz material chart."""

from __future__ import annotations

from hashlib import sha256

from .model import PF05_SCHEMA_VERSION, PF05_TASK, Instance, Requirement
from .pf05_layout import GADGET
from .template import Affine, Bounds, Point

_CARRIER = "ne-north-corner-over"
_AXES: tuple[tuple[Point, Point], ...] = (
    ((2, 0), (0, 2)), ((0, 2), (-2, 0)), ((-2, 0), (0, -2)), ((0, -2), (2, 0)),
)
_STATES = ("aperture-a", "aperture-b", "reveal")
# Independent Q witnesses in the two regions proved by the audit:
# both visible in A/reveal, only the second visible in B.
_Q: tuple[Point, Point] = ((20, 156), (16, 190))
_PAD = 0.25


def _projector(state: str) -> Affine:
    return next(s.projection for s in GADGET.surfaces(state) if s.panel == _CARRIER)


def _vectors(chart: Affine, rotation: int) -> tuple[Point, Point]:
    def apply(vec: Point) -> Point:
        x, y = vec
        return round(chart.a * x + chart.b * y, 12), round(chart.c * x + chart.d * y, 12)

    u, v = _AXES[rotation]
    return apply(u), apply(v)


def _visible_in_window(state: str, arms: tuple[Point, Point], rotation: int) -> Requirement:
    chart = _projector(state)
    a, b = map(chart.point, arms)
    bounds: Bounds = (round(min(a[0], b[0]) - _PAD, 12), round(min(a[1], b[1]) - _PAD, 12),
                      round(max(a[0], b[0]) + _PAD, 12), round(max(a[1], b[1]) + _PAD, 12))
    u, v = _vectors(chart, rotation)
    return Requirement("mark-a", state, True, x_axis=u, y_axis=v, anchor_window=bounds)


def make_gadget_instance(seed: int) -> Instance:
    data = sha256(f"paperfold-v9:pf05:{seed // 2}".encode("ascii")).digest()
    shift_x, shift_y = ((value % 13 - 6) / 10 for value in data[:2])
    (x1, y1), (x2, y2) = _Q
    # This material facet is a composition of the first corner fold and
    # north-tip fold. The task itself supplies those raw chart vertices.
    arms = ((y1 + shift_y, 400 - x1 - shift_x), (y2 + shift_y, 400 - x2 - shift_x))
    rotation = data[2] % 4
    rules = (_visible_in_window("aperture-a", arms, rotation),
             Requirement("mark-a", "aperture-b", bool(seed % 2)),
             _visible_in_window("reveal", arms, rotation))
    return Instance(PF05_TASK, seed, rules, template=GADGET)


def gadget_spec(instance: Instance, requirements: list[dict], answer: dict) -> dict:
    return {
        "task": PF05_TASK, "schema_version": PF05_SCHEMA_VERSION, "template_version": GADGET.id,
        "chart": {"units": "mm", "unfolded": "U on original square, printed material normal +z",
                  "packet": "Q after the two preparatory corner-fold stages", "observation": "V per camera"},
        "panels": [{"id": p.id, "polygon_U": p.polygon, "hinge_U": p.hinge} for p in GADGET.panels],
        "fold_program": GADGET.public_fold_spec(),
        "view_bounds_V": GADGET.view_bounds,
        "requirements": requirements,
        "visibility": {"minimum_visible": instance.tolerances.minimum_visible,
                       "maximum_hidden": instance.tolerances.maximum_hidden, "paper_opaque_on_both_sides": True},
        "answer": answer,
    }


def gadget_prompt(spec: dict) -> list[str]:
    lines = [
        "PaperFold PF05 — place a marker through three views of a fortune-teller",
        "Use template.svg and task.json. Submit one transparent answer.svg on the original uncut square.",
        "",
        "In the preparatory folds the four corners first fold down across the diamond, "
        "then its four tips fold up to form the square packet Q. "
        "Only the original +z side in U is printed. All material, including the unprinted side, is opaque.",
        "The fold_program describes corresponding U and Q vertices for each material triangle. "
        "In each aperture, the corresponding posed vertices of its sector determine the 3D pose of that triangle. "
        "In reveal only the named north-tip layers move along with the lifted flap. "
        "Do not treat the three views as independent print layers.",
        "For each camera project a world point by dot products with its x_axis and y_axis. Depth toward_camera "
        "increases toward the viewer and is compared at each projected point, not at the facet centroid. "
        "For equal depth, take the declared packet stack order, reversing it when viewed from its reverse side. "
        "A printed surface is visible only when it faces the camera, is in the frame and has no nearer material.",
        f"View bounds (xmin, ymin, xmax, ymax): {tuple(spec['view_bounds_V'])}.",
        "",
        "Targets in V; axis vectors are displacements from the origin tile center:",
    ]
    for rule in spec["requirements"]:
        label = f"- {rule['marker']} in {rule['state']}:"
        if "anchor_window" not in rule:
            lines.append(f"{label} {'visible' if rule['visible'] else 'hidden'}; no pose target.")
        else:
            lines.append(f"{label} visible; inclusive origin window {tuple(rule['anchor_window'])}; "
                         f"x-tip {tuple(rule['x_axis'])}; y-tip {tuple(rule['y_axis'])}.")
    lines.append("Only the origin center is constrained by each inclusive window; no outside tolerance for the window.")
    return lines
