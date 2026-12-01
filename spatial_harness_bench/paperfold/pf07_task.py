"""PF07: construct a cut-and-fold box net within finite stock."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

from .model import PF07_SCHEMA_VERSION, PF07_TASK, BoxRequirement, Instance
from .svg import MAX_SVG_BYTES
from .template import Bounds, Panel, Point, Surface

ROLES = ("origin", "x-tip", "y-tip")


@dataclass(frozen=True)
class StockLayout:
    width: int
    height: int

    @property
    def id(self) -> str:
        return "stock-v1"

    @property
    def print_bounds(self) -> Bounds:
        return 0, 0, self.width, self.height

    @property
    def view_bounds(self) -> Bounds:
        return self.print_bounds

    @property
    def panels(self) -> tuple[Panel, ...]:
        return ()

    def surfaces(self, state_id: str) -> tuple[Surface, ...]:
        raise ValueError("PF07 stock has no predesigned box layout")


def make_construction_instance(seed: int) -> Instance:
    data = sha256(f"paperfold-v11:pf07:{seed}".encode("ascii")).digest()
    length, width, height = (76 + 4 * (data[0] % 3), 10 + 2 * (data[1] % 3), 26 + 2 * (data[2] % 3))
    stock = 210, 64 if seed % 2 == 0 else 110
    max_area = 2 * (length * width + length * height + width * height) + 7 * 12 + 4
    origin: Point = (round(length / 2 + (data[3] % 9 - 4) / 10, 1), round(width / 2 + (data[4] % 5 - 2) / 10, 1))
    dx, dy = ((2, 2), (-2, 2), (-2, -2), (2, -2))[data[5] % 4]
    targets = origin, (round(origin[0] + dx, 1), origin[1]), (origin[0], round(origin[1] + dy, 1))
    box = BoxRequirement((length, width, height), stock, max_area, targets)
    return Instance(PF07_TASK, seed, (), template=StockLayout(*stock), construction=box)


def _box(instance: Instance) -> BoxRequirement:
    if instance.construction is None or not isinstance(instance.template, StockLayout):
        raise ValueError("PF07 requires stock and assembled box constraints")
    return instance.construction


def construction_private_spec(instance: Instance) -> dict:
    return {
        "task": PF07_TASK, "schema_version": PF07_SCHEMA_VERSION, "template_version": instance.template.id,
        "seed": instance.seed, "construction": asdict(_box(instance)),
    }


def construction_public_spec(instance: Instance) -> dict:
    box = _box(instance)
    width, height = box.stock
    return {
        "task": PF07_TASK, "schema_version": PF07_SCHEMA_VERSION, "template_version": instance.template.id,
        "box": {"outside_mm": box.dimensions, "axes": {"east": "+W_x", "south": "+W_y", "top": "+W_z"},
                "origin": "assembled corner shared by west, north, bottom"},
        "stock": {"width_mm": width, "height_mm": height, "max_cut_area_mm2": box.max_cut_area},
        "tabs": {"count": 7, "min_base_mm": 6, "min_depth_mm": 2, "min_contact_area_mm2": 12},
        "print": {"face": "top", "tile_centers": dict(zip(ROLES, box.ink_centers, strict=True)),
                  "mm_per_tile": 1, "size_tolerance_mm": 0.02, "position_tolerance_mm": 0.10},
        "answer": {"file": "answer.svg", "width": f"{width}mm", "height": f"{height}mm", "viewBox": (0, 0, width, height),
                   "max_bytes": MAX_SVG_BYTES},
    }


def stock_svg(spec: dict) -> bytes:
    width, height = spec["stock"]["width_mm"], spec["stock"]["height_mm"]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" '
            f'viewBox="0 0 {width} {height}">\n'
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="none" stroke="#999" stroke-width=".1"/>\n'
            '</svg>\n').encode()


def construction_prompt(spec: dict) -> bytes:
    dims, stock, answer = spec["box"]["outside_mm"], spec["stock"], spec["answer"]
    poses = ", ".join(f'{k} at {tuple(v)}' for k, v in spec["print"]["tile_centers"].items())
    return (
        "PaperFold PF07 — design, print and cut a box net\n"
        f"Design a single axis-aligned net from the supplied stock, to fold into a rectangular box "
        f"of L×W×H={tuple(dims)} mm. Stock {stock['width_mm']}×{stock['height_mm']} mm; "
        f"cut area (faces and glue tabs, not bounding rectangle) ≤{stock['max_cut_area_mm2']} mm². "
        "There is no preferred net or root face. The SVG must encode the pieces and an assembly sequence. "
        "This grades the ideal assembled geometry, not material thickness or clearance during motion.\n"
        "The outside/printed side of each original face is +U-z. W uses west/north/bottom as zero planes, "
        "east/south/top as opposing outer normals of a right-handed box. Use full common face edges for "
        "the five hinges. After folding the six distinct faces close the box. Each of the seven unused physical "
        "edges is joined by one rectangular tab attached to one side of that cut seam and glued to the other. "
        "A tab lies across its owner's cut edge in U, with base length at least 6 mm and depth at least 2 mm. "
        "After folding it lies fully on the receiving face without overlapping another tab, contact area ≥12 mm². "
        "Main folds and tabs use signed absolute ±90° about the positive U axis along their base, "
        "in the frame of the carrying face, with the right-hand rule. No interior overlaps in U. "
        "Only declared hinges and tab bases may share a positive-length flat edge; corner contact is allowed. "
        "A cut segment draws only exposed boundary; no duplicates, gaps or cuts through creases or tab bases.\n"
        f"Place three 1×1 mm tiles on the top outside: {poses} in assembled W x/y "
        "(position ±0.10 mm per coordinate; width and height ±0.02 mm). Keep their footprints disjoint.\n"
        f'Use UTF-8 SVG (max {answer["max_bytes"]} bytes); root width="{answer["width"]}" '
        f'height="{answer["height"]}" viewBox="0 0 {stock["width_mm"]} {stock["height_mm"]}" '
        'in the standard SVG namespace. Exactly these five direct g groups, each with id only:\n'
        '- faces: six rect elements with id, data-face (top,bottom,north,south,east,west once each), x,y,width,height.\n'
        '- hinges: five line elements with data-parent,data-child (face ids), data-angle (90 or -90), '
        'data-step (one each 1–5), x1,y1,x2,y2 directed in the positive U axis.\n'
        '- tabs: seven rect elements with id,data-owner,data-recipient (face ids), data-angle (90 or -90), '
        'data-step (one each 6–12), x,y,width,height. The base location is derived from contact with the owner.\n'
        '- cuts: line elements with x1,y1,x2,y2 only (up to 128), each longer than 1e-6 mm. '
        'Either direction, segmentation allowed.\n'
        '- ink: three rect elements with data-role (origin,x-tip,y-tip respectively), fill '
        '(#e53935,#43a047,#1e88e5 respectively), x,y,width,height.\n'
        'Use distinct letter-starting IDs (letters, digits, _ or -, up to 32 characters). '
        'Geometry uses bounded unitless SVG numbers; simple decimal and exponent notations are equivalent. '
        'No transforms, styles, scripts, other elements/attributes, DTD, entities or external resources.\n'
    ).encode()
