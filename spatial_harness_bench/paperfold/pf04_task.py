"""PF04: local endpoint windows with a separate assembled-seam constraint."""

from __future__ import annotations

from hashlib import sha256

from .model import PF04_SCHEMA_VERSION, PF04_TASK, Instance, SeamRequirement
from .pf04_layout import BoxLayout
from .svg import MAX_SVG_BYTES


def make_box_instance(seed: int) -> Instance:
    data = sha256(f"paperfold-v8:pf04:{seed}".encode("ascii")).digest()
    layout = BoxLayout((36, 40, 44)[data[0] % 3], (26, 30, 34)[data[1] % 3], (10, 12, 14)[data[2] % 3])
    east = 4 + (int.from_bytes(data[3:5], "big") % (10 * (layout.width - 10) + 1)) / 10
    bottom = east + (1 if data[5] & 1 else -1)
    seam = SeamRequirement((round(east - 1, 1), round(east + 1, 1)), (round(bottom - 1, 1), round(bottom + 1, 1)))
    return Instance(PF04_TASK, seed, (), template=layout, seam=seam)


def _box(instance: Instance) -> tuple[BoxLayout, SeamRequirement]:
    if not isinstance(instance.template, BoxLayout) or instance.seam is None or instance.requirements:
        raise ValueError("PF04 requires a box layout and one seam constraint")
    return instance.template, instance.seam


def box_private_spec(instance: Instance) -> dict:
    layout, seam = _box(instance)
    return {
        "task": PF04_TASK, "schema_version": PF04_SCHEMA_VERSION, "template_version": layout.id,
        "seed": instance.seed, "box_dimensions": (layout.length, layout.width, layout.height),
        "seam": {"east_window": seam.east_window, "bottom_window": seam.bottom_window},
    }


def box_public_spec(instance: Instance) -> dict:
    layout, seam = _box(instance)
    length, width, height = layout.length, layout.width, layout.height
    xmin, ymin, xmax, ymax = layout.print_bounds
    return {
        "task": PF04_TASK, "schema_version": PF04_SCHEMA_VERSION, "template_version": layout.id,
        "box_dimensions": (length, width, height),
        "chart": {"units": "mm", "unfolded": "U=(x,y,0) on the printed side",
                  "spatial": "right-handed W; world root translation applied after composing hinges"},
        "panels": [{"id": p.id, "polygon_U": p.polygon, "hinge_U": p.hinge} for p in layout.panels],
        "fold_program": layout.public_fold_spec(),
        "seam": {
            "coordinate": "t is W_y, measured from the seam end with W_y=0",
            "east": {"panel": "east", "edge_U": ((length + height, 0), (length + height, width)),
                     "t_window": seam.east_window, "polygon_id": "east-ink"},
            "bottom": {"panel": "bottom", "edge_U": ((length, 2 * width + height), (length, width + height)),
                       "t_window": seam.bottom_window, "polygon_id": "bottom-ink"},
            "position_tolerance_mm": 0.10, "direction_tolerance_degrees": 3,
            "develop_bottom_in_W": {"axis": (0, 1, 0), "degrees": -90},
        },
        "answer": {
            "file": "answer.svg", "units": "mm", "viewBox": (xmin, ymin, xmax - xmin, ymax - ymin),
            "width": f"{xmax - xmin:g}mm", "height": f"{ymax - ymin:g}mm", "max_bytes": MAX_SVG_BYTES,
            "ink": "#2166ac", "cap_length_mm": 1, "inner_cap_inset_mm": 4, "abs_longitudinal_drift_mm": 1,
            "dimensions_tolerance_mm": 0.02, "cut_edge_tolerance_mm": 0.000001,
        },
    }


def box_prompt(spec: dict) -> bytes:
    seam, answer = spec["seam"], spec["answer"]
    viewport = " ".join(map(str, answer["viewBox"]))
    return ("PaperFold PF04 — join a printed stripe across a folded box seam\n"
            "Use template.svg and task.json. Keep the given net fixed. Submit answer.svg with just two printed stripes. "
            "The east wall and the bottom have separate right cut edges in U; they meet at one edge in the assembled box.\n"
            "Draw one convex quadrilateral on each named face. Its two vertical caps each span 1 mm in U-y. "
            "The outer cap sits on the designated right cut edge; the inner cap is 4 mm to its left. "
            "The cap midpoints differ by 1 mm in absolute U-y (either sign). Each size has ±0.02 mm tolerance; "
            "both caps must be vertical and the outer one on its edge within 0.000001 mm. "
            "The stripe must stay inside its face; contact with the designated cut edge is required.\n"
            "Fold using the given directed hinge sequence and parent frames (right-hand rule, angle from flat). "
            "Apply the root translation to all world positions. The outer cap center is each stripe's seam endpoint. "
            "Measure t along +W-y from the seam end with W-y=0.\n"
            f"East endpoint t window: {seam['east']['t_window']} mm. "
            f"Bottom endpoint t window: {seam['bottom']['t_window']} mm. Windows are inclusive.\n"
            "Both stripes must pass their local windows AND meet within 0.10 mm in 3D. "
            "Their directions may turn around the assembled edge: compare the east direction from inner to outer "
            "with the bottom direction from outer to inner after a −90° rotation about the common +W-y axis. "
            "They must agree within 3°; an opposite direction does not agree.\n"
            f'Use UTF-8 SVG, at most {answer["max_bytes"]} bytes. Root svg in http://www.w3.org/2000/svg with '
            f'width="{answer["width"]}" height="{answer["height"]}" viewBox="{viewport}". '
            'Exactly two direct polygon elements with id="east-ink" or "bottom-ink", fill="#2166ac", '
            "and points (four vertices in cyclic perimeter order, either winding and any first vertex). "
            "Use finite decimal SVG numbers, with optional scientific exponent ±308 and at most 64 characters per number. "
            "No units on coordinates, transforms, styles, extra attributes, DTD, entities or external resources.\n").encode()
