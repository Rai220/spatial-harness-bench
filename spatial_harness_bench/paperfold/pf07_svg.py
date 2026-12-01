"""Parse passive PF07 net instructions without interpreting their geometry."""

from __future__ import annotations

import re
from dataclasses import dataclass
from xml.etree import ElementTree as ET

from .svg import PALETTES, Rect, SVGError, _element, _number, _required, _SEPARATOR, _XML_SPACE, _xml
from .template import Point

FACE_LABELS = frozenset(("top", "bottom", "north", "south", "east", "west"))
_GROUPS = frozenset(("faces", "hinges", "tabs", "cuts", "ink"))
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}")
_RECT_ATTRS = {"x", "y", "width", "height"}
_LINE_ATTRS = {"x1", "y1", "x2", "y2"}
_INK = PALETTES["mark-a"]
MAX_CUTS = 128
_MAX_NODES = 1 + len(_GROUPS) + 6 + 5 + 7 + MAX_CUTS + 3


@dataclass(frozen=True)
class Face:
    id: str
    label: str
    rect: Rect


@dataclass(frozen=True)
class HingeLine:
    parent: str
    child: str
    angle: int
    step: int
    start: Point
    end: Point


@dataclass(frozen=True)
class Tab:
    id: str
    owner: str
    recipient: str
    angle: int
    step: int
    rect: Rect


@dataclass(frozen=True)
class Net:
    faces: tuple[Face, ...]
    hinges: tuple[HingeLine, ...]
    tabs: tuple[Tab, ...]
    cuts: tuple[tuple[Point, Point], ...]
    ink: dict[str, Rect]


def _leaf(node: ET.Element, tag: str, attributes: set[str]) -> None:
    _element(node, tag, attributes)
    if len(node):
        raise SVGError("unsupported_svg", f"{tag} must not contain elements")


def _coord(node: ET.Element, attr: str) -> float:
    value = _number(_required(node, attr).strip(_XML_SPACE))
    if not -1000 <= value <= 1000:
        raise SVGError("invalid_svg", f"{attr} must be within ±1000")
    return float(value)


def _rect(node: ET.Element) -> Rect:
    result = Rect(*(_coord(node, attr) for attr in ("x", "y", "width", "height")))
    if result.width <= 0 or result.height <= 0:
        raise SVGError("invalid_svg", "rectangle dimensions must be positive")
    return result


def _line(node: ET.Element) -> tuple[Point, Point]:
    return ((_coord(node, "x1"), _coord(node, "y1")), (_coord(node, "x2"), _coord(node, "y2")))


def _new_id(node: ET.Element, seen: set[str]) -> str:
    value = _required(node, "id")
    if not _ID.fullmatch(value) or value in seen:
        raise SVGError("invalid_svg", "rectangle IDs must be bounded ASCII tokens and unique")
    seen.add(value)
    return value


def _reference(node: ET.Element, attr: str, face_ids: set[str]) -> str:
    value = _required(node, attr)
    if value not in face_ids:
        raise SVGError("invalid_svg", f"{attr} must reference a declared face ID")
    return value


def _action(node: ET.Element, remaining_steps: set[str]) -> tuple[int, int]:
    angle, step = _required(node, "data-angle"), _required(node, "data-step")
    if angle not in ("90", "-90"):
        raise SVGError("invalid_svg", "fold angle must be 90 or -90")
    if step not in remaining_steps:
        raise SVGError("invalid_svg", "fold step must occur exactly once in its allowed range")
    remaining_steps.remove(step)
    return int(angle), int(step)


def parse_net(data: bytes, stock_width: int, stock_height: int) -> Net:
    """Read the PF07 net grammar; stock fit and fold validity are grading checks."""
    root = _xml(data, max_nodes=_MAX_NODES)
    _element(root, "svg", {"width", "height", "viewBox"})
    view_box = _SEPARATOR.split(_required(root, "viewBox").strip(_XML_SPACE))
    if len(view_box) != 4 or tuple(map(_number, view_box)) != (0, 0, stock_width, stock_height):
        raise SVGError("invalid_svg", "viewBox does not match the stock")
    for attr, expected in (("width", stock_width), ("height", stock_height)):
        value = _required(root, attr).strip(_XML_SPACE)
        if not value.endswith("mm") or _number(value[:-2]) != expected:
            raise SVGError("invalid_svg", f"{attr} must be {expected}mm")

    groups: dict[str, ET.Element] = {}
    for group in root:
        _element(group, "g", {"id"})
        name = _required(group, "id")
        if name not in _GROUPS or name in groups:
            raise SVGError("invalid_svg", "expected each net group exactly once")
        groups[name] = group
    if groups.keys() != _GROUPS:
        raise SVGError("invalid_svg", "expected faces, hinges, tabs, cuts, and ink groups")
    for name, count in (("faces", 6), ("hinges", 5), ("tabs", 7), ("ink", 3)):
        if len(groups[name]) != count:
            raise SVGError("invalid_svg", f"{name} must contain exactly {count} elements")
    if not 1 <= len(groups["cuts"]) <= MAX_CUTS:
        raise SVGError("invalid_svg", f"cuts must contain 1–{MAX_CUTS} elements")

    seen: set[str] = set(_GROUPS)
    faces = []
    labels = set(FACE_LABELS)
    for node in groups["faces"]:
        _leaf(node, "rect", _RECT_ATTRS | {"id", "data-face"})
        label = _required(node, "data-face")
        if label not in labels:
            raise SVGError("invalid_svg", "expected each box face label exactly once")
        labels.remove(label)
        faces.append(Face(_new_id(node, seen), label, _rect(node)))

    face_ids = {f.id for f in faces}
    hinge_steps = set(map(str, range(1, 6)))
    hinges = []
    for node in groups["hinges"]:
        _leaf(node, "line", _LINE_ATTRS | {"data-parent", "data-child", "data-angle", "data-step"})
        angle, step = _action(node, hinge_steps)
        start, end = _line(node)
        hinges.append(HingeLine(_reference(node, "data-parent", face_ids),
                                _reference(node, "data-child", face_ids), angle, step, start, end))

    tab_steps = set(map(str, range(6, 13)))
    tabs = []
    for node in groups["tabs"]:
        _leaf(node, "rect", _RECT_ATTRS | {"id", "data-owner", "data-recipient", "data-angle", "data-step"})
        angle, step = _action(node, tab_steps)
        tabs.append(Tab(_new_id(node, seen), _reference(node, "data-owner", face_ids),
                        _reference(node, "data-recipient", face_ids), angle, step, _rect(node)))

    cuts = []
    for node in groups["cuts"]:
        _leaf(node, "line", _LINE_ATTRS)
        cuts.append(_line(node))

    ink: dict[str, Rect] = {}
    for node in groups["ink"]:
        _leaf(node, "rect", _RECT_ATTRS | {"data-role", "fill"})
        role = _required(node, "data-role")
        fill = _required(node, "fill").strip(_XML_SPACE).lower()
        if role not in _INK or fill != _INK[role] or role in ink:
            raise SVGError("invalid_svg", "expected each ink role with its assigned color once")
        ink[role] = _rect(node)

    return Net(tuple(sorted(faces, key=lambda f: f.label)), tuple(sorted(hinges, key=lambda h: h.step)),
               tuple(sorted(tabs, key=lambda t: t.step)), tuple(cuts), {role: ink[role] for role in _INK})
