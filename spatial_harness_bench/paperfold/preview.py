"""An optional assembled-view SVG for humans; never an input to grading."""

from __future__ import annotations

from .depth import projected_visible_fragments
from .geometry import contains, intersection, rectangle
from .model import Instance
from .svg import PALETTES, parse_answer
from .views import DepthSurface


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

    surfaces = template.surfaces(state)
    for surface in surfaces:
        color = "#f6f4ef" if surface.print_visible else "#cbd3d8"
        if isinstance(surface, DepthSurface):
            if surface.depth is None:
                continue
            masks = tuple(opaque for other in surfaces if other.panel != surface.panel
                          and isinstance(other, DepthSurface) and (opaque := other.opaque_projection()) is not None)
            for part in projected_visible_fragments(surface.polygon, surface.depth, surface.layer, masks,
                                                    template.view_bounds):
                draw(part, color)
            if surface.print_visible:
                for marker, role in by_panel.get(surface.panel, ()):
                    tile = surface.projection.polygon(layer[marker][role].polygon)
                    for part in projected_visible_fragments(tile, surface.depth, surface.layer, masks,
                                                            template.view_bounds):
                        draw(part, PALETTES[marker][role])
        else:
            draw(surface.polygon, color)
            if surface.print_visible:
                for marker, role in by_panel.get(surface.panel, ()):
                    draw(surface.projection.polygon(layer[marker][role].polygon), PALETTES[marker][role])
    lines.append("</svg>")
    return ("\n".join(lines) + "\n").encode()
