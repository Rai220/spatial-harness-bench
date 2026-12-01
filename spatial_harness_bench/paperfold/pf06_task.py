"""Versioned paired color targets on the verified PF06 material atlas."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256

from .geometry import rectangle
from .model import PF06_SCHEMA_VERSION, PF06_TASK, ColorTarget, Instance
from .pf06_ink import PALETTE
from .pf06_layout import CRANE
from .svg import MAX_SVG_BYTES

COVERAGE_MIN = 0.98
LEAKAGE_MAX = 0.02
FORBIDDEN_VISIBLE_MAX = 1e-8  # square mm of roundoff for colors with no legal zone
SCORED_VIEWS = ("petal-back", "final-front", "final-rear")
_PATCHES = (
    ("wing-a", "final-front", "m120", (0.331106, 0.058459)),
    ("wing-c", "final-rear", "m007", (0.941541, 0.668894)),
    ("head", "final-front", "m051", (0.009104, 0.917562)),
    ("tail", "final-rear", "m071", (0.704517, 0.081381)),
    ("petal-mark", "petal-back", "m053", (0.262524, 0.854815)),
)


def make_crane_instance(seed: int) -> Instance:
    data = sha256(f"paperfold-v10:pf06:{seed // 2}".encode("ascii")).digest()
    palette = [color for _, color in sorted(zip(data[:len(PALETTE)], PALETTE, strict=True))]
    colors = (*palette[:4], palette[4 + seed % 2])
    targets = []
    for i, ((part, state, panel, center), color) in enumerate(zip(_PATCHES, colors, strict=True)):
        x = 200 * center[0] + (data[6 + 2 * i] % 9 - 4) / 200
        y = 200 * center[1] + (data[7 + 2 * i] % 9 - 4) / 200
        source = rectangle((x - 0.2, y - 0.2, x + 0.2, y + 0.2))
        chart = next(s.projection for s in CRANE.surfaces(state) if s.panel == panel)
        zone = tuple((round(x, 10), round(y, 10)) for x, y in chart.polygon(source))
        targets.append(ColorTarget(state, part, color, zone))
    return Instance(PF06_TASK, seed, (), template=CRANE, color_targets=tuple(targets))


def crane_private_spec(instance: Instance) -> dict:
    return {
        "task": PF06_TASK, "schema_version": PF06_SCHEMA_VERSION, "template_version": CRANE.id,
        "seed": instance.seed, "targets": [asdict(t) for t in instance.color_targets],
    }


def crane_public_spec(instance: Instance) -> dict:
    private = crane_private_spec(instance)
    return {
        **{k: v for k, v in private.items() if k != "seed"},
        "fold_program": CRANE.public_fold_spec(),
        "view_bounds_V": CRANE.view_bounds, "scored_views": SCORED_VIEWS,
        "paint": {
            "palette": PALETTE, "minimum_coverage": COVERAGE_MIN, "maximum_leakage": LEAKAGE_MAX,
            "forbidden_visible_area_mm2": FORBIDDEN_VISIBLE_MAX,
        },
        "answer": {"file": "answer.svg", "width": "200mm", "height": "200mm", "viewBox": (0, 0, 200, 200),
                   "max_bytes": MAX_SVG_BYTES},
    }


def crane_template_svg() -> bytes:
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="200mm" height="200mm" viewBox="0 0 200 200">']
    for part in CRANE.panels:
        points = " ".join(f"{x:.10g},{y:.10g}" for x, y in part.polygon)
        lines.append(f'<polygon id="{part.id}" points="{points}" fill="none" stroke="#767f87" stroke-width=".1"/>')
    return ("\n".join([*lines, "</svg>"]) + "\n").encode()


def crane_prompt(spec: dict) -> bytes:
    lines = [
        "PaperFold PF06 — color one sheet for the crane's final and intermediate views.",
        "Use template.svg and task.json. Submit just an answer.svg paint layer on the front of the original sheet.",
        "",
        "The fold program lists completed atomic groups and immutable original material atoms. "
        "For each observed flat group, apply that atom's affine and layer rank. Atom vertices and translations "
        "are normalized to a unit sheet, so multiply them by sheet_side_mm for physical coordinates. "
        "The 2×2 affine coefficients are dimensionless. Material entries align with the atoms array; "
        "the order of coefficients is a,b,c,d,tx,ty: (a*x+b*y+tx,c*x+d*y+ty).",
        "The final group rotates the declared A/C wing components from the stage 11 plane about +W-x through "
        "y=wing_lift.hinge_y_folded*sheet_side_mm and z=0. Other material stays in its stage 11 pose. "
        "All material is opaque. Front-only ink follows the original material normal; depth nearer the camera occludes "
        "farther material. For coplanar atoms the declared rank is reversed when looking at the reverse of their folded plane.",
        "View coordinates are dot products with the listed camera axes. The same artwork is used for every view. "
        "closed-base is an additional geometry checkpoint, not a scored view.",
        "",
        "The polygons for the requested colors are in task.json, coordinates in millimeters:",
    ]
    for target in spec["targets"]:
        lines.append(f"- {target['state']}: {target['part']} in color {target['color']}.")
    lines.extend((
        "",
        "Each requested color must cover at least 98% of its target polygon; at most 2% of the visible area "
        "of that color may be outside its target polygon. A color without a target in a scored view must be "
        "hidden in that view (maximum numerical noise 1e-8 square mm). "
        "Coverage divides by target area, leakage by visible area of that color.",
        "UTF-8 SVG ≤16 KiB; root svg in http://www.w3.org/2000/svg with "
        'width="200mm" height="200mm" viewBox="0 0 200 200". '
        "Use 1–16 direct polygon elements with points and fill only; each uses 3–16 strictly convex vertices "
        "in either cyclic winding. At every corner the absolute cross product of successive edge vectors must be greater than 1e-12 mm². Numbers are finite unitless decimals with optional exponents. "
        "Only the published palette is allowed. Polygons may cross material subdivision edges or touch one "
        "another but must be inside the sheet without interior overlap. "
        "No transforms, styles, groups, DTD, entities, external resources or other elements.",
    ))
    return ("\n".join(lines) + "\n").encode()
