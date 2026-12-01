"""Deterministic generation and versioned public/private PaperFold wire formats.

Only the three files returned by public_files go to the agent. instance_json is
the private evaluator input; it includes the seed and validated requirements,
never an answer. The generators use fixed SHA-256 byte assignments and safe
regions (no interpreter-dependent PRNG or rejection search).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256

from .model import (
    AREA_SCHEMA_VERSION,
    AREA_TASK,
    BAND_SCHEMA_VERSION,
    BAND_TASK,
    CONTRAST_SCHEMA_VERSION,
    CONTRAST_TASK,
    EDGE_SCHEMA_VERSION,
    EDGE_TASK,
    PF03_SCHEMA_VERSION,
    PF03_TASK,
    PF04_SCHEMA_VERSION,
    PF04_TASK,
    PF05_SCHEMA_VERSION,
    PF05_TASK,
    PF06_TASK,
    PF07_TASK,
    SCHEMA_VERSION,
    SUPPORTED_TASKS,
    WINDOW_SCHEMA_VERSION,
    WINDOW_TASK,
    Instance,
    Requirement,
    Tolerances,
)
from .pf03_layout import DART
from .pf03_task import dart_prompt, dart_spec, make_dart_instance
from .pf04_task import box_private_spec, box_prompt, box_public_spec, make_box_instance
from .pf05_layout import GADGET
from .pf05_task import gadget_prompt, gadget_spec, make_gadget_instance
from .pf06_task import crane_private_spec, crane_prompt, crane_public_spec, crane_template_svg, make_crane_instance
from .pf07_task import construction_private_spec, construction_prompt, construction_public_spec, make_construction_instance, stock_svg
from .svg import MAX_SVG_BYTES, PALETTES
from .template import (
    AREA_TEMPLATE_ID,
    CONTRAST_TEMPLATE_ID,
    EDGE_TEMPLATE_ID,
    ENVELOPE_V1,
    Bounds,
    Point,
    Template,
    area_depths,
    area_template,
    contrast_depths,
    contrast_template,
    edge_depths,
    edge_template,
)

PUBLIC_SEEDS = {"pf01": (0, 1, 10, 11, 13), "pf02": (0, 2, 5, 6, 7)}
OFFLINE_SEEDS = range(1000, 1100)
ORIENTATIONS = (((2, 0), (0, 2)), ((0, 2), (-2, 0)), ((-2, 0), (0, -2)), ((0, -2), (2, 0)))
_FRACTION_TASKS = (BAND_TASK, AREA_TASK, CONTRAST_TASK)
_SLANTED_TASKS = (EDGE_TASK, *_FRACTION_TASKS)
_WINDOW_TASKS = (WINDOW_TASK, *_SLANTED_TASKS)
_EDGE_WINDOW: Bounds = (33, 38, 67, 47)
_BAND_FRACTION = (0.45, 0.55)
_AREA_FRACTIONS = ((0.18, 0.22), (0.78, 0.82))
_CONTRAST_FRACTIONS = ((0.195, 0.205), (0.795, 0.805))
_CONTRAST_LAYOUTS = (((41, 43, 45), (2, 3, 4, 5)), ((58, 59, 60), (28, 29)))
_WINDOW_PROFILE = (("mark-a", "closed", True), ("mark-a", "open", False),
                   ("mark-b", "closed", None), ("mark-b", "open", True))
_FRACTION_PROFILE = (("mark-a", "closed", True), ("mark-a", "open", False),
                     ("mark-b", "closed", True), ("mark-b", "open", True))
_PROFILES = {
    "pf01": (("mark-a", "closed", True),),
    "pf02": (("mark-a", "closed", True), ("mark-a", "open", False),
             ("mark-b", "closed", False), ("mark-b", "open", True)),
    # None means either visibility outcome is permitted and carries no pose.
    WINDOW_TASK: _WINDOW_PROFILE,
    EDGE_TASK: _WINDOW_PROFILE,
    BAND_TASK: _FRACTION_PROFILE,
    AREA_TASK: _FRACTION_PROFILE,
    CONTRAST_TASK: _FRACTION_PROFILE,
}


def _word(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset:offset + 2], "big")


def _sample(data: bytes, offset: int, lo: int, hi: int) -> float:
    return (10 * lo + _word(data, offset) % (10 * (hi - lo) + 1)) / 10


def _visible(marker: str, state: str, anchor: Point, rotation: int) -> Requirement:
    return Requirement(marker, state, True, anchor, *ORIENTATIONS[rotation])


def _seed_ok(seed: object) -> bool:
    return type(seed) is int and 0 <= seed < 2**63


def _window_instance(seed: int) -> Instance:
    # Neighbouring even/odd seeds share all numeric targets. Only the required
    # closed visibility of B differs. The window straddles the top's folded edge,
    # while every candidate stays central enough to avoid the side flaps.
    sample = sha256(f"paperfold-v2:{WINDOW_TASK}:{seed // 2}".encode("ascii")).digest()
    ax = _sample(sample, 3, 30, 45)
    ay = _sample(sample, 5, 34, 38)
    bounds = (_sample(sample, 7, 54, 61), _sample(sample, 9, 32, 36),
              _sample(sample, 11, 64, 67), _sample(sample, 13, 48, 52))
    x_axis, y_axis = ORIENTATIONS[sample[2] % 4]
    return Instance(WINDOW_TASK, seed, (
        _visible("mark-a", "closed", (ax, ay), sample[1] % 4),
        Requirement("mark-a", "open", False),
        Requirement("mark-b", "closed", bool(seed % 2)),
        Requirement("mark-b", "open", True, x_axis=x_axis, y_axis=y_axis, anchor_window=bounds),
    ))


def _edge_instance(seed: int) -> Instance:
    # An aligned block holds the two poses fixed while crossing two depths,
    # two slope directions, and the two closed-state requirements for B.
    sample = sha256(f"paperfold-v3:{EDGE_TASK}:{seed // 8}".encode("ascii")).digest()
    layout = (seed // 2) % 4
    mid = (33 + sample[7] % 2) if layout < 2 else (51 + sample[8] % 2)
    half = 18 + sample[9] % 4
    depths = (mid - half, mid + half) if layout % 2 == 0 else (mid + half, mid - half)
    anchor = (_sample(sample, 3, 38, 46), _sample(sample, 5, 10, 16))
    x_axis, y_axis = ORIENTATIONS[sample[2] % 4]
    return Instance(EDGE_TASK, seed, (
        _visible("mark-a", "closed", anchor, sample[1] % 4),
        Requirement("mark-a", "open", False),
        Requirement("mark-b", "closed", bool(seed % 2)),
        Requirement("mark-b", "open", True, x_axis=x_axis, y_axis=y_axis, anchor_window=_EDGE_WINDOW),
    ), template=edge_template(*depths))


def _band_instance(seed: int) -> Instance:
    # A pair has the same poses, slope, and fractional target. The odd case
    # extends the closing edge by one millimetre at both tip endpoints.
    sample = sha256(f"paperfold-v4:{BAND_TASK}:{seed // 2}".encode("ascii")).digest()
    mid = (33, 51)[sample[7] % 2] + seed % 2
    signed_half = (18 + sample[8] % 4) * (1 if sample[9] % 2 == 0 else -1)
    anchor = (_sample(sample, 3, 38, 46), _sample(sample, 5, 10, 16))
    x_axis, y_axis = ORIENTATIONS[sample[2] % 4]
    return Instance(BAND_TASK, seed, (
        _visible("mark-a", "closed", anchor, sample[1] % 4),
        Requirement("mark-a", "open", False),
        Requirement("mark-b", "closed", True, origin_visible_fraction_range=_BAND_FRACTION),
        Requirement("mark-b", "open", True, x_axis=x_axis, y_axis=y_axis, anchor_window=_EDGE_WINDOW),
    ), template=edge_template(mid - signed_half, mid + signed_half))


def _area_instance(seed: int) -> Instance:
    # A pair shares its surveyed geometry and poses; only its required
    # closed visibility fraction changes between even and odd seeds.
    sample = sha256(f"paperfold-v5:{AREA_TASK}:{seed // 2}".encode("ascii")).digest()
    mid = (44, 45, 46)[sample[7] % 3]
    signed_half = (24 + sample[8] % 4) * (1 if sample[9] % 2 == 0 else -1)
    anchor = (_sample(sample, 3, 38, 46), _sample(sample, 5, 10, 16))
    x_axis, y_axis = ORIENTATIONS[sample[2] % 4]
    return Instance(AREA_TASK, seed, (
        _visible("mark-a", "closed", anchor, sample[1] % 4),
        Requirement("mark-a", "open", False),
        Requirement("mark-b", "closed", True, origin_visible_fraction_range=_AREA_FRACTIONS[seed % 2]),
        Requirement("mark-b", "open", True, x_axis=x_axis, y_axis=y_axis, anchor_window=_EDGE_WINDOW),
    ), template=area_template(mid - signed_half, mid + signed_half))


def _contrast_instance(seed: int) -> Instance:
    # Keep target band, orientations and slope sign fixed within each pair.
    # The shallow and steep surveys require different area inversions.
    sample = sha256(f"paperfold-v6:{CONTRAST_TASK}:{seed // 2}".encode("ascii")).digest()
    midpoints, halfspans = _CONTRAST_LAYOUTS[seed % 2]
    mid = midpoints[sample[9] % len(midpoints)]
    signed_half = halfspans[sample[10] % len(halfspans)] * (1 if sample[8] % 2 == 0 else -1)
    anchor = (_sample(sample, 3, 38, 46), _sample(sample, 5, 10, 16))
    x_axis, y_axis = ORIENTATIONS[sample[2] % 4]
    return Instance(CONTRAST_TASK, seed, (
        _visible("mark-a", "closed", anchor, sample[1] % 4),
        Requirement("mark-a", "open", False),
        Requirement("mark-b", "closed", True, origin_visible_fraction_range=_CONTRAST_FRACTIONS[sample[7] % 2]),
        Requirement("mark-b", "open", True, x_axis=x_axis, y_axis=y_axis, anchor_window=_EDGE_WINDOW),
    ), template=contrast_template(mid - signed_half, mid + signed_half))


def _schema_version(task: str) -> int:
    if task == PF05_TASK:
        return PF05_SCHEMA_VERSION
    if task == PF04_TASK:
        return PF04_SCHEMA_VERSION
    if task == PF03_TASK:
        return PF03_SCHEMA_VERSION
    if task == CONTRAST_TASK:
        return CONTRAST_SCHEMA_VERSION
    if task == AREA_TASK:
        return AREA_SCHEMA_VERSION
    if task == BAND_TASK:
        return BAND_SCHEMA_VERSION
    if task == EDGE_TASK:
        return EDGE_SCHEMA_VERSION
    return WINDOW_SCHEMA_VERSION if task == WINDOW_TASK else SCHEMA_VERSION


def make_instance(task: str, seed: int) -> Instance:
    """Build a benchmark case for a lowercase task ID and nonnegative signed 64-bit seed."""
    if task not in SUPPORTED_TASKS:
        raise ValueError(f"unknown PaperFold task: {task!r}")
    if not _seed_ok(seed):
        raise ValueError("seed must be a nonnegative signed 64-bit integer")
    if task == PF06_TASK:
        return make_crane_instance(seed)
    if task == PF07_TASK:
        return make_construction_instance(seed)
    if task == PF05_TASK:
        return make_gadget_instance(seed)
    if task == PF04_TASK:
        return make_box_instance(seed)
    if task == PF03_TASK:
        return make_dart_instance(seed)
    if task == WINDOW_TASK:
        return _window_instance(seed)
    if task == EDGE_TASK:
        return _edge_instance(seed)
    if task == BAND_TASK:
        return _band_instance(seed)
    if task == AREA_TASK:
        return _area_instance(seed)
    if task == CONTRAST_TASK:
        return _contrast_instance(seed)
    sample = sha256(f"paperfold-v1:{task}:{seed}".encode("ascii")).digest()
    if task == "pf01":
        # Every 1-mm tile lies within 2.5 mm of the anchor in each axis.
        # Top and bottom stay central; the side flaps use the exposed strips
        # outside both projected trapezoids, away from the side hinges.
        window = sample[0] % 4
        xlo, xhi, ylo, yhi = (
            (34, 66, -23, -8), (34, 66, 77, 91), (-9, -4, 30, 40), (104, 109, 30, 40)
        )[window]
        x = _sample(sample, 3, xlo, xhi)
        y = _sample(sample, 5, ylo, yhi)
        anchor = ((100 - x, -y), (100 - x, 140 - y), (100 + x, y), (x - 100, y))[window]
        requirements = (_visible("mark-a", "closed", anchor, sample[1] % 4),)
    else:
        # All of A and B are in the top/bottom overlap in V, including
        # every orientation of B shifted +4 mm in V for the open-state probe.
        ax, ay = _sample(sample, 3, 55, 70), _sample(sample, 5, -38, -34)
        bx, by = _sample(sample, 7, 30, 45), _sample(sample, 9, 102, 106)
        requirements = (
            _visible("mark-a", "closed", (100 - ax, -ay), sample[1] % 4),
            Requirement("mark-a", "open", False),
            Requirement("mark-b", "closed", False),
            _visible("mark-b", "open", (100 - bx, 140 - by), sample[2] % 4),
        )
    return Instance(task, seed, requirements)


def _json(data: object) -> bytes:
    return (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _requirements(instance: Instance) -> list[dict]:
    return [
        {"marker": rule.marker, "state": rule.state, "visible": rule.visible}
        | {key: value for key, value in (("anchor", rule.anchor), ("anchor_window", rule.anchor_window),
                                        ("x_axis", rule.x_axis), ("y_axis", rule.y_axis),
                                        ("origin_visible_fraction_range", rule.origin_visible_fraction_range))
           if value is not None}
        for rule in instance.requirements
    ]


def _public_spec(instance: Instance) -> dict:
    if instance.task == PF04_TASK:
        return box_public_spec(instance)
    template = instance.template
    xmin, ymin, xmax, ymax = template.print_bounds
    answer = {"file": "answer.svg", "units": "mm", "viewBox": (xmin, ymin, xmax - xmin, ymax - ymin),
                   "width": f"{xmax - xmin:g}mm", "height": f"{ymax - ymin:g}mm",
                   "tile_size_mm": instance.tolerances.tile_size,
                   "tile_size_tolerance_mm": instance.tolerances.tile_tolerance,
                   "position_tolerance_mm": instance.tolerances.position,
                   "axis_tolerance_mm": instance.tolerances.axis,
                   "max_bytes": MAX_SVG_BYTES, "palettes": {m: PALETTES[m] for m in instance.markers}}
    if instance.task == PF05_TASK:
        return gadget_spec(instance, _requirements(instance), answer)
    if instance.task == PF03_TASK:
        return dart_spec(instance, _requirements(instance), answer, PF03_SCHEMA_VERSION)
    if not isinstance(template, Template):
        raise ValueError("envelope task requires an envelope template")
    return {
        "task": instance.task,
        "schema_version": _schema_version(instance.task),
        "template_version": template.id,
        "chart": {"units": "mm", "x_positive": "right", "y_positive": "down",
                  "print": "U", "observation": "V"},
        "panels": [{"id": panel.id, "polygon_U": panel.polygon, "hinge_U": panel.hinge}
                   for panel in template.panels],
        "camera": {"unfolded_U_to_V": asdict(template.camera), "view_bounds_V": template.view_bounds,
                   "looks_at": "nonprinted side of the unfolded sheet"},
        "fold_rule": {"projection": "For a folded panel, first reflect in its hinge line in U, then apply "
                                     "that same camera map.",
                      "printed_side_facing_camera_angle": 180},
        "states": {state.id: {"poses_far_to_near": [asdict(pose) for pose in state.poses]}
                   for state in template.states},
        "requirements": _requirements(instance),
        "visibility": {"minimum_visible": instance.tolerances.minimum_visible,
                       "maximum_hidden": instance.tolerances.maximum_hidden,
                       "paper_opaque_on_both_sides": True},
        "answer": answer,
    }


def _points(values: tuple[float, ...]) -> str:
    return "(" + ", ".join(f"{x:g}" for x in values) + ")"


def _prompt(spec: dict) -> str:
    if spec["task"] == PF05_TASK:
        return _finish_prompt(gadget_prompt(spec), spec, None, "")
    if spec["task"] == PF03_TASK:
        return _finish_prompt(dart_prompt(spec), spec, "Anchor", "")
    answer = spec["answer"]
    camera = spec["camera"]
    a, b, c, d, tx, ty = (camera["unfolded_U_to_V"][key] for key in ("a", "b", "c", "d", "tx", "ty"))
    lines = [
        f"PaperFold {spec['task'].upper()} — Inverse Decoration Benchmark",
        f"Use template.svg ({spec['template_version']}) and task.json as the fixed foldable sheet. "
        f"Submit only {answer['file']}, the transparent print layer; do not copy or change the template.",
        "",
        "U is the unfolded print chart (SVG coordinates); V is the assembled observation chart. "
        "Both are in millimetres, x right and y down. Negative U coordinates are allowed. "
        f"V frame bounds (xmin, ymin, xmax, ymax): {_points(camera['view_bounds_V'])}.",
        f"For an unfolded panel, project (x,y) in U to "
        f"({a:g}·x {b:+g}·y {tx:+g}, {c:g}·x {d:+g}·y {ty:+g}) in V. "
        f"{spec['fold_rule']['projection']} Only panels folded "
        f"{spec['fold_rule']['printed_side_facing_camera_angle']} degrees face the camera with their printed side. "
        "All paper is opaque from either side, whether it carries a marker or not. "
        "Nothing outside the V frame is visible.",
        "States (far to near, angle from the unfolded pose):",
    ]
    for name, state in spec["states"].items():
        lines.append(f"- {name}: " + ", ".join(f"{pose['panel']} {pose['angle']}°" for pose in state["poses_far_to_near"]))
    lines.extend(("", "Targets in V (axis vectors are displacements from the origin tile center):"))
    for rule in spec["requirements"]:
        label = f"- {rule['marker']} in {rule['state']}:"
        if "origin_visible_fraction_range" in rule:
            low, high = rule["origin_visible_fraction_range"]
            precision = ".1%" if spec["task"] == CONTRAST_TASK else ".0%"
            lines.append(f"{label} the origin tile must have {low:{precision}}–{high:{precision}} of its total area visible "
                         "(inclusive). This replaces the default visibility rule for this marker in this "
                         "state: there is no visibility target for the x-tip and y-tip tiles, and no pose target.")
        elif not rule["visible"]:
            lines.append(f"{label} hidden; no pose target in this state.")
        elif "anchor_window" in rule:
            lines.append(f"{label} visible; anchor window (xmin, ymin, xmax, ymax) {_points(rule['anchor_window'])}; "
                         f"x-tip offset {_points(rule['x_axis'])}; y-tip offset {_points(rule['y_axis'])}.")
        elif "anchor" in rule:
            lines.append(f"{label} visible; anchor {_points(rule['anchor'])}; "
                         f"x-tip offset {_points(rule['x_axis'])}; y-tip offset {_points(rule['y_axis'])}.")
        else:
            lines.append(f"{label} visible; no pose target in this state.")
    has_window = spec["task"] in _WINDOW_TASKS
    if has_window:
        lines.append("For an anchor window, choose any origin tile center inside the rectangle, including its "
                     "boundary. Only the origin center is constrained by the window. The other tile centers and all "
                     "tile edges may lie outside it. There is no outside tolerance for the window.")
    position_target = "An exact anchor" if has_window else "Anchor"
    visibility_prefix = "Default visibility rule: " if spec["task"] in _FRACTION_TASKS else ""
    return _finish_prompt(lines, spec, position_target, visibility_prefix)


def _finish_prompt(lines: list[str], spec: dict, position_target: str | None, visibility_prefix: str) -> str:
    answer = spec["answer"]
    if position_target is None:
        pose = (f"Both offsets must match each component within ±{answer['axis_tolerance_mm']:.2f} mm; "
                "no mirroring or degenerate basis.")
    else:
        pose = (f"{position_target} and both offsets must match each component within ±{answer['position_tolerance_mm']:.2f} mm "
                f"and ±{answer['axis_tolerance_mm']:.2f} mm respectively; no mirroring or degenerate basis.")
    lines.extend((
        pose,
        f"{visibility_prefix}Each visible tile must have at least {spec['visibility']['minimum_visible']:.0%} "
        "of its area visible; "
        f"each hidden tile may show at most {spec['visibility']['maximum_hidden']:.0%}. "
        "One print layer must satisfy all stated conditions.",
        "",
        "Answer SVG V0:",
        f'- UTF-8, at most {answer["max_bytes"]} bytes; root svg in http://www.w3.org/2000/svg; '
        f'width="{answer["width"]}" height="{answer["height"]}" '
        f'viewBox="{" ".join(f"{v:g}" for v in answer["viewBox"])}".',
        '- Inside the root, exactly one g with the matching id for each requested marker; '
        'inside each g, exactly three rect elements with x/y/width/height/fill only. '
        'No other elements or attributes.',
        f"- Each rect is {answer['tile_size_mm']:g} mm square "
        f"(±{answer['tile_size_tolerance_mm']:g} mm per dimension). "
        "Use finite decimal numbers (optional sign, fraction and e/E exponent) without inline units "
        "for rectangle coordinates and dimensions (at most 64 characters per token, absolute exponent at most 308). "
        "No tile overlap. "
        "All three tiles of each marker must lie on one panel, within the sheet, without touching or crossing a hinge.",
        "- No transform attributes, including a single composed matrix or nested transforms. "
        "Expand all transforms into explicit U coordinates. No styles, text, scripts, filters, "
        "transparency, use, DTD, entities or external resources.",
    ))
    for marker, palette in answer["palettes"].items():
        lines.append(f"- {marker} fill colors: " + ", ".join(f"{role}={fill}" for role, fill in palette.items()) + ".")
    return "\n".join(lines) + "\n"


def _template_svg(spec: dict) -> bytes:
    answer = spec["answer"]
    view_box = " ".join(f"{value:g}" for value in answer["viewBox"])
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{answer["width"]}" height="{answer["height"]}" '
             f'viewBox="{view_box}">']
    for panel in spec["panels"]:
        points = " ".join(f"{x:g},{y:g}" for x, y in panel["polygon_U"])
        lines.append(f'  <polygon id="{panel["id"]}" points="{points}" fill="none" stroke="#555" stroke-width=".25"/>')
    for panel in spec["panels"]:
        if panel["hinge_U"] is not None:
            (x, y), (u, v) = panel["hinge_U"]
            lines.append(f'  <line id="hinge-{panel["id"]}" x1="{x:g}" y1="{y:g}" x2="{u:g}" y2="{v:g}" '
                         'stroke="#5e81ac" stroke-width=".25" stroke-dasharray="1 1"/>')
    return ("\n".join([*lines, "</svg>"]) + "\n").encode()


def public_files(instance: Instance) -> dict[str, bytes]:
    """Return exactly the three agent inputs, with UTF-8 deterministic bytes."""
    if instance.task == PF06_TASK:
        spec = crane_public_spec(instance)
        task_json = (json.dumps(spec, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n").encode()
        return {"template.svg": crane_template_svg(), "task.json": task_json, "prompt.txt": crane_prompt(spec)}
    if instance.task == PF07_TASK:
        spec = construction_public_spec(instance)
        return {"template.svg": stock_svg(spec), "task.json": _json(spec), "prompt.txt": construction_prompt(spec)}
    spec = _public_spec(instance)
    prompt = box_prompt(spec) if instance.task == PF04_TASK else _prompt(spec).encode()
    return {"template.svg": _template_svg(spec), "task.json": _json(spec), "prompt.txt": prompt}


def _template_id(task: str) -> str:
    if task == PF05_TASK:
        return GADGET.id
    if task == PF03_TASK:
        return DART.id
    if task == CONTRAST_TASK:
        return CONTRAST_TEMPLATE_ID
    if task == AREA_TASK:
        return AREA_TEMPLATE_ID
    return EDGE_TEMPLATE_ID if task in _SLANTED_TASKS else ENVELOPE_V1.id


def instance_json(instance: Instance) -> bytes:
    """Serialize the private instance with the task-specific requirement schema."""
    if instance.task == PF07_TASK:
        if not _seed_ok(instance.seed) or instance != make_construction_instance(instance.seed):
            raise ValueError("PF07 private instance does not match the seeded specification")
        return _json(construction_private_spec(instance))
    if instance.task == PF06_TASK:
        if not _seed_ok(instance.seed) or instance != make_crane_instance(instance.seed):
            raise ValueError("PF06 private instance does not match the seeded specification")
        return _json(crane_private_spec(instance))
    if instance.color_targets:
        raise ValueError("unexpected folded color requirement")
    if instance.construction is not None:
        raise ValueError("unexpected box construction requirement")
    if instance.task == PF04_TASK:
        if not _seed_ok(instance.seed) or instance != make_box_instance(instance.seed):
            raise ValueError("PF04 private instance does not match the seeded specification")
        return _json(box_private_spec(instance))
    if instance.seam is not None:
        raise ValueError("unexpected assembled seam requirement")
    slanted = instance.task in _SLANTED_TASKS
    expected_template = {PF03_TASK: DART, PF05_TASK: GADGET}.get(instance.task, ENVELOPE_V1)
    if instance.tolerances != Tolerances() or (not slanted and instance.template != expected_template):
        raise ValueError(f"private wire format supports {_template_id(instance.task)} with fixed tolerances")
    spec = {"schema_version": _schema_version(instance.task), "template_version": instance.template.id,
            "task": instance.task, "seed": instance.seed, "requirements": _requirements(instance)}
    if slanted:
        if not isinstance(instance.template, Template):
            raise ValueError("slanted envelope task requires an envelope template")
        depths = {AREA_TASK: area_depths, CONTRAST_TASK: contrast_depths}.get(instance.task, edge_depths)
        spec["top_tip_depths"] = depths(instance.template)
    payload = _json(spec)
    load_instance(payload)  # Refuse to emit unrepresentable evaluator-only counterfactuals.
    return payload


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    value = {}
    for key, member in pairs:
        if key in value:
            raise ValueError("duplicate instance JSON key")
        value[key] = member
    return value


def _point(value: object, low: float, high: float) -> Point:
    if not isinstance(value, list) or len(value) != 2 or not all(
        type(coord) in (int, float) and low <= coord <= high for coord in value
    ):
        raise ValueError("invalid private instance point")
    return value[0], value[1]


def _bounds(value: object) -> Bounds:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("invalid private anchor window")
    xmin, ymin = _point(value[:2], 0, ENVELOPE_V1.view_bounds[2])
    xmax, ymax = _point(value[2:], 0, ENVELOPE_V1.view_bounds[2])
    if not (xmin < xmax and ymin < ymax <= ENVELOPE_V1.view_bounds[3]):
        raise ValueError("invalid private anchor window")
    return xmin, ymin, xmax, ymax


def load_instance(data: bytes) -> Instance:
    """Validate a private instance; reject unknown versions, fields or target profiles."""
    try:
        spec = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
        if not isinstance(spec, dict) or spec.get("task") not in SUPPORTED_TASKS:
            raise ValueError("invalid private instance header")
        task = spec["task"]
        if task in (PF04_TASK, PF06_TASK, PF07_TASK):
            seed = spec.get("seed")
            if type(seed) is not int or not _seed_ok(seed):
                raise ValueError(f"invalid {task.upper()} private seed")
            case = make_instance(task, seed)
            private = {PF04_TASK: box_private_spec, PF06_TASK: crane_private_spec, PF07_TASK: construction_private_spec}[task]
            if _json(spec) != _json(private(case)):
                raise ValueError(f"{task.upper()} private instance does not match the seeded specification")
            return case
        slanted = task in _SLANTED_TASKS
        header_keys = {"schema_version", "template_version", "task", "seed", "requirements"}
        if slanted:
            header_keys.add("top_tip_depths")
        if (spec.keys() != header_keys
            or type(spec["schema_version"]) is not int
            or spec["template_version"] != _template_id(task)
            or spec["schema_version"] != _schema_version(task)
            or not _seed_ok(spec["seed"])
        ):
            raise ValueError("invalid private instance header")
        if task in (PF03_TASK, PF05_TASK):
            case = make_instance(task, spec["seed"])
            if _json(spec["requirements"]) != _json(_requirements(case)):
                raise ValueError(f"{task.upper()} private requirements do not match the seed")
            return case
        template = ENVELOPE_V1
        if slanted:
            depths = spec["top_tip_depths"]
            if not isinstance(depths, list) or len(depths) != 2 or any(type(depth) is not int for depth in depths):
                raise ValueError("invalid private top tip depths")
            build = {AREA_TASK: area_template, CONTRAST_TASK: contrast_template}.get(task, edge_template)
            template = build(*depths)
            if task == CONTRAST_TASK:
                midpoints, halfspans = _CONTRAST_LAYOUTS[spec["seed"] % 2]
                if sum(depths) / 2 not in midpoints or abs(depths[0] - depths[1]) / 2 not in halfspans:
                    raise ValueError("invalid private contrast top tip depths for seed")
        profile = _PROFILES[task]
        if not isinstance(spec["requirements"], list) or len(profile) != len(spec["requirements"]):
            raise ValueError("invalid private instance requirements")
        requirements = []
        for wire, (marker, state, visible) in zip(spec["requirements"], profile, strict=True):
            has_window = task in _WINDOW_TASKS and (marker, state) == ("mark-b", "open")
            has_band = task in _FRACTION_TASKS and (marker, state) == ("mark-b", "closed")
            keys = {"marker", "state", "visible"}
            if has_band:
                keys.add("origin_visible_fraction_range")
            elif visible is True:
                keys |= {"x_axis", "y_axis", "anchor_window" if has_window else "anchor"}
            if (not isinstance(wire, dict) or wire.keys() != keys or wire["marker"] != marker
                or wire["state"] != state or type(wire["visible"]) is not bool
                or (visible is not None and wire["visible"] is not visible)):
                raise ValueError("invalid private instance requirement")
            if has_band:
                band = _point(wire["origin_visible_fraction_range"], 0, 1)
                if task == CONTRAST_TASK:
                    allowed = _CONTRAST_FRACTIONS
                elif task == AREA_TASK:
                    allowed = (_AREA_FRACTIONS[spec["seed"] % 2],)
                else:
                    allowed = (_BAND_FRACTION,)
                if band not in allowed:
                    raise ValueError("invalid private origin visibility band")
                requirements.append(Requirement(marker, state, True, origin_visible_fraction_range=band))
                continue
            if visible is not True:
                if task == EDGE_TASK and (marker, state) == ("mark-b", "closed") and wire["visible"] is not bool(spec["seed"] % 2):
                    raise ValueError("invalid private closed B visibility for edge seed")
                requirements.append(Requirement(marker, state, wire["visible"]))
                continue
            x_axis, y_axis = _point(wire["x_axis"], -2, 2), _point(wire["y_axis"], -2, 2)
            if (x_axis, y_axis) not in ORIENTATIONS:
                raise ValueError("invalid target axes")
            if has_window:
                window = _bounds(wire["anchor_window"])
                if slanted and window != _EDGE_WINDOW:
                    raise ValueError("invalid private edge anchor window")
                requirements.append(Requirement(marker, state, True, x_axis=x_axis, y_axis=y_axis,
                                                anchor_window=window))
            else:
                anchor = _point(wire["anchor"], 0, ENVELOPE_V1.view_bounds[2])
                if anchor[1] > ENVELOPE_V1.view_bounds[3]:
                    raise ValueError("invalid exact target anchor")
                requirements.append(Requirement(marker, state, True, anchor, x_axis, y_axis))
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("invalid private instance encoding") from exc
    return Instance(task, spec["seed"], tuple(requirements), template=template)
