"""Parse and serialize the deliberately small PaperFold V0 print-layer format."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, localcontext
from xml.etree import ElementTree as ET
from typing import NoReturn
from xml.parsers import expat

from .model import Tolerances
from .template import Point, Polygon, PrintTemplate

SVG_NS = "http://www.w3.org/2000/svg"
MAX_SVG_BYTES = 16 * 1024
PALETTES = {
    "mark-a": {"origin": "#e53935", "x-tip": "#43a047", "y-tip": "#1e88e5"},
    "mark-b": {"origin": "#8e24aa", "x-tip": "#00acc1", "y-tip": "#fb8c00"},
}

_XML_SPACE = " \r\n\t"
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]+))?")
_SEPARATOR = re.compile(r"[ \r\n\t]*,[ \r\n\t]*|[ \r\n\t]+")
# Custom entity definitions are blocked by Expat callbacks. After parsing we
# also reject predefined/numeric references, except literal text in comments.
_COMMENT_OR_REFERENCE = re.compile(rb"<!--.*?-->|&[^;\s]+;", re.DOTALL)


class SVGError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    @property
    def center(self) -> Point:
        return self.x + self.width / 2, self.y + self.height / 2

    @property
    def polygon(self) -> Polygon:
        right, bottom = self.x + self.width, self.y + self.height
        return ((self.x, self.y), (right, self.y), (right, bottom), (self.x, bottom))


def _xml(data: bytes, *, max_nodes: int = 32) -> ET.Element:
    if not data or len(data) > MAX_SVG_BYTES:
        raise SVGError("invalid_svg", f"answer must contain 1–{MAX_SVG_BYTES} bytes")

    if b"\x00" in data:
        raise SVGError("invalid_svg", "NUL bytes are forbidden in UTF-8 XML")

    tree = ET.TreeBuilder()
    parser = expat.ParserCreate(encoding="UTF-8", namespace_separator="}")
    nodes = depth = 0

    def start(name: str, attrs: dict[str, str]) -> None:
        nonlocal nodes, depth
        nodes += 1
        depth += 1
        # A valid answer needs at most 9 nodes and 3 levels. Some headroom
        # lets ordinary duplicate groups and extra tiles get specific errors.
        if nodes > max_nodes or depth > 8:
            raise SVGError("unsupported_svg", "SVG nesting or element limit exceeded")
        tree.start("{" + name if "}" in name else name, attrs)

    def end(name: str) -> None:
        nonlocal depth
        depth -= 1
        tree.end("{" + name if "}" in name else name)

    def reject(*_args: object) -> NoReturn:
        raise SVGError("unsupported_svg", "DTD, entities, processing instructions and CDATA are forbidden")

    def declaration(version: str, encoding: str | None, _standalone: int) -> None:
        if version != "1.0" or (encoding and encoding.lower() != "utf-8"):
            raise SVGError("unsupported_svg", "only UTF-8 XML 1.0 is supported")

    def namespace(_prefix: str | None, uri: str | None) -> None:
        if uri != SVG_NS:
            raise SVGError("unsupported_svg", "only the SVG namespace is supported")

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = tree.data
    parser.StartDoctypeDeclHandler = reject
    parser.ExternalEntityRefHandler = reject
    parser.ProcessingInstructionHandler = reject
    parser.StartCdataSectionHandler = reject
    parser.XmlDeclHandler = declaration
    parser.StartNamespaceDeclHandler = namespace
    try:
        # Expat itself treats some non-UTF-8 byte streams as auto-detectable
        # XML; enforce the transport's UTF-8 requirement independently.
        data.decode("utf-8")
        parser.Parse(data, True)
    except (UnicodeDecodeError, expat.ExpatError) as exc:
        raise SVGError("invalid_svg", f"malformed UTF-8 XML: {exc}") from exc

    if any(item.group().startswith(b"&") for item in _COMMENT_OR_REFERENCE.finditer(data)):
        raise SVGError("unsupported_svg", "entity and character references are forbidden")
    return tree.close()


def _element(node: ET.Element, tag: str, attributes: set[str]) -> None:
    if node.tag != f"{{{SVG_NS}}}{tag}":
        raise SVGError("unsupported_svg", f"expected SVG {tag}, got {node.tag!r}")
    if extra := node.attrib.keys() - attributes:
        raise SVGError("unsupported_svg", f"unsupported {tag} attributes: {', '.join(sorted(extra))}")
    if (node.text or "").strip(_XML_SPACE) or (node.tail or "").strip(_XML_SPACE):
        raise SVGError("unsupported_svg", "SVG may not contain text")


def _required(node: ET.Element, attr: str, code: str = "invalid_svg") -> str:
    value = node.get(attr)
    if value is None:
        raise SVGError(code, f"missing {attr} attribute")
    return value


def _number(token: str) -> Decimal:
    match = _NUMBER.fullmatch(token) if len(token) <= 64 else None
    if not match or (match[1] is not None and abs(int(match[1])) > 308):
        raise SVGError("invalid_svg", "expected a bounded, finite SVG number")
    return Decimal(token)


def _viewport(template: PrintTemplate) -> tuple[float, float, float, float]:
    left, top, right, bottom = template.print_bounds
    return left, top, right - left, bottom - top


def parse_answer(data: bytes, template: PrintTemplate, markers: tuple[str, ...], tolerances: Tolerances) -> dict[str, dict[str, Rect]]:
    """Return canonical marker/role order, independent of XML serialization order.

    Panel containment, hinge crossings and inter-tile overlap are physical
    checks made by the verifier, not part of the XML format.
    """
    root = _xml(data)
    _element(root, "svg", {"width", "height", "viewBox"})
    view_box = _SEPARATOR.split(_required(root, "viewBox").strip(_XML_SPACE))
    expected = tuple(Decimal(str(value)) for value in _viewport(template))
    if len(view_box) != 4 or tuple(map(_number, view_box)) != expected:
        raise SVGError("invalid_svg", "viewBox does not match the print viewport")
    for attr, dimension in zip(("width", "height"), expected[2:]):
        value = _required(root, attr).strip(_XML_SPACE)
        if not value.endswith("mm") or _number(value[:-2]) != dimension:
            raise SVGError("invalid_svg", f"{attr} must be {dimension}mm")

    xmin, ymin, xmax, ymax = (Decimal(str(value)) for value in template.print_bounds)
    tile_size = Decimal(str(tolerances.tile_size))
    tile_tolerance = Decimal(str(tolerances.tile_tolerance))
    parsed: dict[str, dict[str, Rect]] = {}
    # Keep decimal viewport and tolerance comparisons exact for bounded
    # input tokens; convert to floats only for downstream geometry.
    with localcontext() as ctx:
        ctx.prec = 400
        for group in root:
            _element(group, "g", {"id"})
            marker = _required(group, "id", "unexpected_marker")
            if marker not in markers or marker not in PALETTES or marker in parsed:
                raise SVGError("unexpected_marker", f"unknown or duplicate group {marker!r}")
            roles = {color: role for role, color in PALETTES[marker].items()}
            rectangles: dict[str, Rect] = {}
            for tile in group:
                attributes = ("x", "y", "width", "height")
                _element(tile, "rect", {*attributes, "fill"})
                if len(tile):
                    raise SVGError("unsupported_svg", "rect must not contain elements")
                role = roles.get(_required(tile, "fill", "unexpected_marker").strip(_XML_SPACE).lower())
                if role is None or role in rectangles:
                    raise SVGError("unexpected_marker", f"unknown or duplicate tile color in {marker}")
                x, y, width, height = (_number(_required(tile, attr).strip(_XML_SPACE)) for attr in attributes)
                if any(dim <= 0 or abs(dim - tile_size) > tile_tolerance for dim in (width, height)):
                    raise SVGError("invalid_svg", "tile width and height must match the required size")
                if x < xmin or y < ymin or x + width > xmax or y + height > ymax:
                    raise SVGError("invalid_svg", "tile is outside the print viewport")
                rectangles[role] = Rect(float(x), float(y), float(width), float(height))
            if rectangles.keys() != PALETTES[marker].keys():
                raise SVGError("unexpected_marker", f"missing tile in {marker}")
            parsed[marker] = {role: rectangles[role] for role in PALETTES[marker]}
    if parsed.keys() != set(markers):
        raise SVGError("unexpected_marker", "answer does not contain all requested marker groups")
    return {marker: parsed[marker] for marker in sorted(parsed)}


def encode_answer(template: PrintTemplate, markers: dict[str, dict[str, Rect]]) -> bytes:
    """Serialize trusted marker rectangles as a standalone SVG print layer."""
    viewport = _viewport(template)
    root = ET.Element(
        "svg",
        xmlns=SVG_NS,
        viewBox=" ".join(map(str, viewport)),
        width=f"{viewport[2]}mm",
        height=f"{viewport[3]}mm",
    )
    for marker, rectangles in sorted(markers.items()):
        palette = PALETTES[marker]
        if rectangles.keys() != palette.keys():
            raise ValueError(f"wrong roles for {marker}")
        group = ET.SubElement(root, "g", id=marker)
        for role, color in palette.items():
            rect = rectangles[role]
            ET.SubElement(group, "rect", x=str(rect.x), y=str(rect.y), width=str(rect.width), height=str(rect.height), fill=color)
    return ET.tostring(root, encoding="utf-8") + b"\n"
