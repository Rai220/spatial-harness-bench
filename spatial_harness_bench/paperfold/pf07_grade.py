"""Verification and developed-net preview for PF07."""

from __future__ import annotations

from .model import Instance
from .pf07_flat import EPS, FlatError, check_cut_outline, cut_area, flat_tab_bases, stock_fits
from .pf07_svg import parse_net
from .pf07_task import ROLES
from .svg import SVGError
from .verifier import Verdict, check_names, format_failure


def verify_construction(instance: Instance, data: bytes | None) -> Verdict:
    from .pf07_spatial import ConstructionError, check_ink, check_tabs, fold_panels

    box = instance.construction
    if box is None:
        raise ValueError("PF07 requires assembled dimensions and stock constraints")
    if data is None:
        return format_failure("missing_answer", "Submit an answer.svg net.", task=instance.task)
    try:
        net = parse_net(data, *box.stock)
    except SVGError as exc:
        return format_failure(exc.code, str(exc), task=instance.task)
    checks = dict.fromkeys(check_names(instance.task))
    checks["format_valid"] = True
    codes = []
    details = []

    def record(name: str, state: bool, code: str = "", detail: str = "") -> None:
        checks[name] = state
        if not state:
            codes.append(code)
            details.append(detail)

    record("stock_fit_correct", stock_fits(net, box.stock), "outside_stock", "a piece lies outside the permitted stock")
    try:
        bases = flat_tab_bases(net)
    except FlatError as exc:
        record("flat_geometry_valid", False, exc.code, str(exc))
    else:
        record("flat_geometry_valid", True)
        try:
            check_cut_outline(net)
        except FlatError as exc:
            record("cut_lines_correct", False, exc.code, str(exc))
        else:
            record("cut_lines_correct", True)
        record("cut_area_correct", cut_area(net) <= box.max_cut_area + EPS, "cut_area_exceeded",
               "actual face and tab area exceeds the cut-area budget")
        try:
            assembly = fold_panels(net, box.dimensions)
        except ConstructionError as exc:
            record("assembled_dimensions_correct", False, exc.code, str(exc))
        else:
            record("assembled_dimensions_correct", True)
            try:
                check_tabs(net, assembly, bases, min_area=12.0)
            except ConstructionError as exc:
                record("seams_and_tabs_correct", False, exc.code, str(exc))
            else:
                record("seams_and_tabs_correct", True)
            try:
                check_ink(net, assembly, dict(zip(ROLES, box.ink_centers, strict=True)))
            except ConstructionError as exc:
                record("print_correct", False, exc.code, str(exc))
            else:
                record("print_correct", True)
    return Verdict(not codes, checks, tuple(dict.fromkeys(codes)), detail="; ".join(details) or None,
                   unassessed={name: "invalid_prerequisite_geometry" for name, value in checks.items() if value is None})


def preview_construction(instance: Instance, data: bytes, state: str) -> bytes:
    if state != "net" or instance.construction is None:
        raise ValueError("PF07 previews only the developed net")
    from .svg import PALETTES

    w, h = instance.construction.stock
    net = parse_net(data, w, h)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">']
    for pieces, fill in ((net.faces, "#f0ede7"), (net.tabs, "#d5e5f0")):
        for piece in pieces:
            r = piece.rect
            lines.append(f'<rect x="{r.x:g}" y="{r.y:g}" width="{r.width:g}" height="{r.height:g}" fill="{fill}"/>')
    for segment, style in ((net.cuts, 'stroke="#222"'), (tuple((p.start, p.end) for p in net.hinges),
                            'stroke="#2166ac" stroke-dasharray="1 1"')):
        for (a, b), (c, d) in segment:
            lines.append(f'<line x1="{a:g}" y1="{b:g}" x2="{c:g}" y2="{d:g}" {style} stroke-width=".2"/>')
    for role, r in net.ink.items():
        lines.append(f'<rect x="{r.x:g}" y="{r.y:g}" width="{r.width:g}" height="{r.height:g}" '
                     f'fill="{PALETTES["mark-a"][role]}"/>')
    return ("\n".join([*lines, "</svg>"]) + "\n").encode()
