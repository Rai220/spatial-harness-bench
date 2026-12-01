"""PF03 procedural goals on one fixed dart, with no answer map in public data."""

from __future__ import annotations

from hashlib import sha256

from .model import PF03_TASK, Instance, Requirement
from .pf03_layout import DART
from .template import Point

_AXES: tuple[tuple[Point, Point], ...] = (
    ((2, 0), (0, 2)), ((0, 2), (-2, 0)), ((-2, 0), (0, -2)), ((0, -2), (2, 0)),
)


def make_dart_instance(seed: int) -> Instance:
    sample = sha256(f"paperfold-v7:pf03:{seed}".encode("ascii")).digest()

    def target(marker: str, state: str, suffix: str, lo_x: int, hi_x: int, lo_y: int, hi_y: int,
               data: bytes) -> Requirement:
        # Witness regions leave more than 2.5 mm for all tile rotations.
        side = "left" if data[0] % 2 == 0 else "right"
        x = lo_x + data[1] % (10 * (hi_x - lo_x) + 1) / 10
        y = lo_y + data[2] % (10 * (hi_y - lo_y) + 1) / 10
        x = -x if side == "left" else x
        transform = DART.affine(f"{side}-{suffix}", state)
        origin = transform.point((x, y))
        vectors = []
        for dx, dy in _AXES[data[3] % 4]:
            tip = transform.point((x + dx, y + dy))
            vectors.append(tuple(round(t - a, 12) for t, a in zip(tip, origin, strict=True)))
        (dx, dy), (ex, ey) = vectors
        return Requirement(marker, state, True, (round(origin[0], 12), round(origin[1], 12)), (dx, dy), (ex, ey))

    return Instance(PF03_TASK, seed, (
        target("mark-a", "top", "wing", 29, 33, 61, 67, sample[:4]),
        Requirement("mark-a", "bottom", False),
        Requirement("mark-b", "top", False),
        target("mark-b", "bottom", "nose", 35, 39, 5, 8, sample[4:8]),
    ), template=DART)


def dart_spec(instance: Instance, requirements: list[dict], answer: dict, schema_version: int) -> dict:
    return {
        "task": PF03_TASK, "schema_version": schema_version, "template_version": DART.id,
        "chart": {"units": "mm", "unfolded": "U=(x,y,0) on the printed side",
                  "spatial": "right-handed W; root fixed in U", "observation": "V in each orthographic camera"},
        "panels": [{"id": panel.id, "polygon_U": panel.polygon, "hinge_U": panel.hinge} for panel in DART.panels],
        "fold_program": DART.public_fold_spec(),
        "view_bounds_V": DART.view_bounds,
        "requirements": requirements,
        "visibility": {"minimum_visible": instance.tolerances.minimum_visible,
                       "maximum_hidden": instance.tolerances.maximum_hidden, "paper_opaque_on_both_sides": True},
        "answer": answer,
    }


def dart_prompt(spec: dict) -> list[str]:
    lines = [
        "PaperFold PF03 — mark a folded paper dart",
        "Use template.svg and task.json. Submit one transparent answer.svg, not the sheet itself or a rendered view.",
        "",
        "The unfolded sheet is U=(x,y,0) in mm; the printed normal is +z. "
        "The nose is at (0,0) and the tail points along +y. The root stays fixed in right-handed W.",
        "Follow fold_program.sequence in order: each degree value sets an absolute local angle from flat. "
        "Positive angles follow the right-hand rule about the directed hinge from start to end. "
        "Hinge endpoints are in the common flat chart and move with their parent. "
        "A child's final W transform is the parent's transform composed with its own local hinge rotation "
        "(apply the local rotation first).",
        "For each camera, obtain V=(dot(x_axis,W),dot(y_axis,W)). "
        "The printed face can be seen only when its folded normal has positive dot with toward_camera. "
        "Paper is opaque from either side; coplanar panels nearer the camera cover farther panels in the supplied order. "
        "Both views use the same final fold and the same print layer, not two separately drawn images.",
        f"View bounds in both cameras (xmin, ymin, xmax, ymax): {tuple(spec['view_bounds_V'])}.",
        "",
        "Targets in V; axis vectors are displacements from the origin tile center:",
    ]
    for rule in spec["requirements"]:
        label = f"- {rule['marker']} in {rule['state']}:"
        if rule["visible"]:
            lines.append(f"{label} visible at {tuple(rule['anchor'])}; x-tip {tuple(rule['x_axis'])}; y-tip {tuple(rule['y_axis'])}.")
        else:
            lines.append(f"{label} hidden; no pose target.")
    return lines
