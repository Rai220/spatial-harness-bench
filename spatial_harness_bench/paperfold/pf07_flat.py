"""Recover flat-stock topology and its exact-enough boundary from SVG rectangles."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations, pairwise

from .pf07_svg import Net
from .svg import Rect
from .template import Point

type Segment = tuple[Point, Point]
type Interval = tuple[float, float]
EPS = 1e-6


class FlatError(ValueError):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


def _span(a0: float, a1: float, b0: float, b1: float) -> Interval:
    return max(a0, b0), min(a1, b1)


def _contacts(a: Rect, b: Rect) -> Segment | None:
    a_right, b_right = a.x + a.width, b.x + b.width
    a_bottom, b_bottom = a.y + a.height, b.y + b.height
    x0, x1 = _span(a.x, a_right, b.x, b_right)
    y0, y1 = _span(a.y, a_bottom, b.y, b_bottom)
    if x1 - x0 > EPS and y1 - y0 > EPS:
        raise FlatError("overlapping_pieces", "two cut pieces have overlapping interiors")
    if y1 - y0 > EPS and (abs(a.x - b_right) <= EPS or abs(b.x - a_right) <= EPS):
        x = (x0 + x1) / 2
        return (x, y0), (x, y1)
    if x1 - x0 > EPS and (abs(a.y - b_bottom) <= EPS or abs(b.y - a_bottom) <= EPS):
        y = (y0 + y1) / 2
        return (x0, y), (x1, y)
    return None


def _pieces(net: Net) -> dict[str, Rect]:
    return {piece.id: piece.rect for piece in (*net.faces, *net.tabs)}


def flat_tab_bases(net: Net) -> dict[str, Segment]:
    """Find physical adjacencies, including tab bases, without trusting annotations."""
    pieces = _pieces(net)
    expected_hinges = {frozenset((h.parent, h.child)) for h in net.hinges}
    expected_tabs = {frozenset((t.id, t.owner)): t for t in net.tabs}
    by_pair: dict[frozenset[str], Segment] = {}
    for (a_id, a), (b_id, b) in combinations(pieces.items(), 2):
        if (seam := _contacts(a, b)) is not None:
            by_pair[frozenset((a_id, b_id))] = seam
    if len(expected_hinges) != len(net.hinges) or by_pair.keys() != expected_hinges | expected_tabs.keys():
        raise FlatError("wrong_flat_adjacency", "positive-length contacts must be exactly the hinges and tab bases")
    bases = {}
    for key, tab in expected_tabs.items():
        (x0, y0), (x1, y1) = base = by_pair[key]
        along_x = abs(y1 - y0) <= EPS
        length = x1 - x0 if along_x else y1 - y0
        tab_side = tab.rect.width if along_x else tab.rect.height
        depth = tab.rect.height if along_x else tab.rect.width
        if abs(length - tab_side) > EPS or length < 6 - EPS or depth < 2 - EPS:
            raise FlatError("wrong_tab_base", "each full tab base must be at least 6 mm long and 2 mm deep")
        bases[tab.id] = base
    return bases


def stock_fits(net: Net, stock: tuple[int, int]) -> bool:
    w, h = stock
    return all(r.x >= -EPS and r.y >= -EPS and r.x + r.width <= w + EPS and r.y + r.height <= h + EPS
               for r in _pieces(net).values())


def cut_area(net: Net) -> float:
    return sum(r.width * r.height for r in _pieces(net).values())


def _edge(segment: Segment) -> tuple[int, float, float, float]:
    (x, y), (u, v) = segment
    if abs(y - v) <= EPS and abs(x - u) > EPS:
        return 0, (y + v) / 2, min(x, u), max(x, u)
    if abs(x - u) <= EPS and abs(y - v) > EPS:
        return 1, (x + u) / 2, min(y, v), max(y, v)
    raise FlatError("cut_outline_mismatch", "cut segments must be horizontal or vertical and nondegenerate")


def _levels(values: list[float]) -> list[float]:
    distinct: list[float] = []
    for value in sorted(values):
        if not distinct or value - distinct[-1] > EPS:
            distinct.append(value)
    return distinct


def check_cut_outline(net: Net) -> None:
    """Compare all exposed intervals, accepting reordered or subdivided cuts."""
    rows: dict[int, list[tuple[float, float, float, bool]]] = defaultdict(list)
    for piece in _pieces(net).values():
        poly = piece.polygon
        for p, q in pairwise(poly + poly[:1]):
            axis, fixed, lo, hi = _edge((p, q))
            rows[axis].append((fixed, lo, hi, False))
    for segment in net.cuts:
        axis, fixed, lo, hi = _edge(segment)
        rows[axis].append((fixed, lo, hi, True))
    for lines in rows.values():
        buckets: list[list[tuple[float, float, float, bool]]] = []
        for row in sorted(lines):
            if not buckets or row[0] > buckets[-1][0][0] + EPS:
                buckets.append([])
            buckets[-1].append(row)
        for group in buckets:
            points = _levels([v for _, lo, hi, _ in group for v in (lo, hi)])
            for lo, hi in pairwise(points):
                mid = (lo + hi) / 2
                covers = [cut for _, a, b, cut in group if a < mid < b]
                shape_count = covers.count(False)
                cut_count = covers.count(True)
                if shape_count > 2 or cut_count != int(shape_count == 1):
                    raise FlatError("cut_outline_mismatch", "cut segments must cover the exposed boundary exactly once")
