"""Coverage, leakage and an optional paint-only preview for PF06."""

from __future__ import annotations

from dataclasses import asdict

from .model import Instance
from .pf06_ink import PALETTE, measure_color, parse_paint, projected_paint
from .pf06_task import COVERAGE_MIN, FORBIDDEN_VISIBLE_MAX, LEAKAGE_MAX, SCORED_VIEWS
from .svg import SVGError
from .verifier import Verdict, check_names, format_failure


def verify_crane(instance: Instance, data: bytes | None) -> Verdict:
    if data is None:
        return format_failure("missing_answer", "Submit a PF06 paint layer.", task=instance.task)
    try:
        paint = parse_paint(data, instance.template)
    except SVGError as exc:
        return format_failure(exc.code, str(exc), task=instance.task)
    checks: dict[str, bool | None] = dict.fromkeys(check_names(instance.task), True)
    metrics = {}
    codes: list[str] = []

    def fail(state: str, code: str) -> None:
        checks[f"color_{state}_correct"] = False
        if code not in codes:
            codes.append(code)

    for state in SCORED_VIEWS:
        targets = {target.color: target for target in instance.color_targets if target.state == state}
        visible = projected_paint(instance.template, paint, state)
        rows = []
        for color in PALETTE:
            target = targets.get(color)
            m = measure_color(visible.get(color, ()), target.polygon_V if target is not None else None)
            if target is not None and m.coverage is not None:
                if m.coverage < COVERAGE_MIN - 1e-9:
                    fail(state, "wrong_color_coverage")
                if m.leakage > LEAKAGE_MAX + 1e-9:
                    fail(state, "color_leakage")
            elif m.visible_area > FORBIDDEN_VISIBLE_MAX:
                fail(state, "color_leakage")
            rows.append({"part": target.part if target is not None else None, "color": color, **asdict(m)})
        metrics[state] = rows
    return Verdict(not codes, checks, tuple(codes), color_measurements=metrics, unassessed={})


def preview_crane(instance: Instance, data: bytes, state: str) -> bytes:
    paint = parse_paint(data, instance.template)
    visible = projected_paint(instance.template, paint, state)
    x, y, r, b = instance.template.view_bounds
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x:g} {y:g} {r-x:g} {b-y:g}">']

    def draw(polygon, color):
        points = " ".join(f"{x:.10g},{y:.10g}" for x, y in polygon)
        lines.append(f'<polygon points="{points}" fill="{color}"/>')

    for surface in instance.template.surfaces(state):
        draw(surface.polygon, "#eeeae1")
    for color, polygons in sorted(visible.items()):
        for polygon in polygons:
            draw(polygon, color)
    return ("\n".join([*lines, "</svg>"]) + "\n").encode()
