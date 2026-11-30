"""An optional assembled-view SVG for humans; never an input to grading."""

from __future__ import annotations

from .geometry import contains, intersection, rectangle
from .model import Instance
from .svg import PALETTES, parse_answer


def assembled_svg(instance: Instance, answer: bytes, state: str) -> bytes:
    """Render opaque layers back-to-front from the parsed U-coordinate layer."""
    template = instance.template
    layer = parse_answer(answer, template, instance.markers, instance.tolerances)
    by_panel: dict[str, list[tuple[str, str]]] = {}
    for marker, tiles in layer.items():
        owners = [p.id for p in template.panels if all(
            contains(p.polygon, tile.polygon, instance.tolerances.containment) for tile in tiles.values()
        )]
        if len(owners) != 1:
            raise ValueError(f"cannot render {marker}: marked area must belong to a single panel")
        for role in tiles:
            by_panel.setdefault(owners[0], []).append((marker, role))
    x0, y0, x1, y1 = template.view_bounds
    view = " ".join(f"{v:g}" for v in (x0, y0, x1 - x0, y1 - y0))
    canvas = rectangle(template.view_bounds)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}">']

    def draw(shape, color):
        if visible := intersection(shape, canvas):
            points = " ".join(f"{x:.9g},{y:.9g}" for x, y in visible)
            lines.append(f'  <polygon points="{points}" fill="{color}"/>')

    for surface in template.surfaces(state):
        draw(surface.polygon, "#f6f4ef" if surface.print_visible else "#cbd3d8")
        if surface.print_visible:
            for marker, role in by_panel.get(surface.panel, ()):
                draw(surface.projection.polygon(layer[marker][role].polygon), PALETTES[marker][role])
    lines.append("</svg>")
    return ("\n".join(lines) + "\n").encode()
