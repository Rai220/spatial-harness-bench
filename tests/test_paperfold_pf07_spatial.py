"""Literal unequal-box controls for the PF07 spatial verifier."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from unittest import TestCase

from spatial_harness_bench.paperfold.pf07_spatial import ConstructionError, check_ink, check_tabs, fold_panels
from spatial_harness_bench.paperfold.pf07_svg import Face, HingeLine, Net, Tab
from spatial_harness_bench.paperfold.svg import Rect
from spatial_harness_bench.paperfold.template import Point

_DIMS = (80, 12, 28)
_EXPECTED = {"origin": (28, 6), "x-tip": (30, 6), "y-tip": (28, 8)}


def _belt():
    net = Net(
        faces=(
            Face("N", "north", Rect(0, 0, 80, 28)),
            Face("E", "east", Rect(80, 0, 12, 28)),
            Face("S", "south", Rect(92, 0, 80, 28)),
            Face("W", "west", Rect(172, 0, 12, 28)),
            Face("T", "top", Rect(0, 28, 80, 12)),
            Face("B", "bottom", Rect(92, -12, 80, 12)),
        ),
        hinges=(
            HingeLine("N", "E", 90, 1, (80, 0), (80, 28)),
            HingeLine("E", "S", 90, 2, (92, 0), (92, 28)),
            HingeLine("S", "W", 90, 3, (172, 0), (172, 28)),
            HingeLine("N", "T", -90, 4, (0, 28), (80, 28)),
            HingeLine("S", "B", 90, 5, (92, 0), (172, 0)),
        ),
        tabs=(
            Tab("et", "E", "T", -90, 6, Rect(83, 28, 6, 2)),
            Tab("st", "S", "T", -90, 7, Rect(129, 28, 6, 2)),
            Tab("wt", "W", "T", -90, 8, Rect(175, 28, 6, 2)),
            Tab("nb", "N", "B", 90, 9, Rect(37, -2, 6, 2)),
            Tab("eb", "E", "B", 90, 10, Rect(83, -2, 6, 2)),
            Tab("wb", "W", "B", 90, 11, Rect(175, -2, 6, 2)),
            Tab("wn", "W", "N", 90, 12, Rect(184, 11, 2, 6)),
        ),
        cuts=(),
        ink={role: Rect(x - .5, y + 28 - .5, 1, 1) for role, (x, y) in _EXPECTED.items()},
    )
    bases = {"et": ((83, 28), (89, 28)), "st": ((129, 28), (135, 28)),
             "wt": ((175, 28), (181, 28)), "nb": ((37, 0), (43, 0)),
             "eb": ((83, 0), (89, 0)), "wb": ((175, 0), (181, 0)),
             "wn": ((184, 11), (184, 17))}
    return net, bases


class TestPF07Spatial(TestCase):
    def test_literal_belt_planes_and_both_artwork_axes(self):
        net, bases = _belt()
        assembly = fold_panels(net, _DIMS)
        expected = {
            # One vertex in print coordinates and its independently derived world pose.
            "N": ((40, 0, 14), (0, -1, 0), (40, 14, 0)),
            "E": ((80, 6, 14), (1, 0, 0), (86, 14, 0)),
            "S": ((40, 12, 14), (0, 1, 0), (132, 14, 0)),
            "W": ((0, 6, 14), (-1, 0, 0), (178, 14, 0)),
            "T": ((40, 6, 28), (0, 0, 1), (40, 34, 0)),
            "B": ((40, 6, 0), (0, 0, -1), (132, -6, 0)),
        }
        for id_, (world, normal, flat) in expected.items():
            self.assertEqual(assembly.pose(id_).point(flat), world)
            self.assertEqual(assembly.pose(id_).z, normal)
        self.assertEqual(set(point for edge in assembly.seams.values() for point in edge),
                         set(product((0, 80), (0, 12), (0, 28))))
        self.assertEqual(assembly.seams[frozenset(("W", "N"))], ((0, 0, 0), (0, 0, 28)))
        self.assertEqual(len(assembly.hinged_seams), 5)
        self.assertEqual(len(assembly.seams.keys() - assembly.hinged_seams), 7)
        check_tabs(net, assembly, bases)
        check_ink(net, assembly, _EXPECTED)

    def test_rerooted_construction_and_reordered_elements(self):
        net, bases = _belt()
        # A child becomes the root without changing its outward orientation.
        links = tuple(replace(h, parent=h.child, child=h.parent, angle=-h.angle)
                      if h.step == 1 else h for h in net.hinges)
        rerooted = replace(net, hinges=links[::-1], faces=net.faces[::-1], tabs=net.tabs[::-1])
        assembly = fold_panels(rerooted, _DIMS)
        self.assertEqual(assembly.poses, fold_panels(net, _DIMS).poses)
        check_tabs(rerooted, assembly, bases)
        check_ink(rerooted, assembly, _EXPECTED)

    def test_rotated_and_translated_print_net_builds_the_same_box(self):
        net, bases = _belt()

        def turn(p: Point) -> Point:
            return 50 - p[1], 2 + p[0]

        def rect_turn(rect: Rect) -> Rect:
            x, y = turn((rect.x, rect.y + rect.height))
            return Rect(x, y, rect.height, rect.width)

        def turn_edge(edge):
            a, b = map(turn, edge)
            return ((a, b), 1) if a < b else ((b, a), -1)

        hinges = []
        for hinge in net.hinges:
            (a, b), sign = turn_edge((hinge.start, hinge.end))
            hinges.append(replace(hinge, start=a, end=b, angle=hinge.angle * sign))
        tabs, turned_bases = [], {}
        for tab in net.tabs:
            turned_bases[tab.id], sign = turn_edge(bases[tab.id])
            tabs.append(replace(tab, rect=rect_turn(tab.rect), angle=tab.angle * sign))
        rotated = replace(net, faces=tuple(replace(f, rect=rect_turn(f.rect)) for f in net.faces),
                          hinges=tuple(hinges), tabs=tuple(tabs),
                          ink={role: rect_turn(tile) for role, tile in net.ink.items()})
        assembly = fold_panels(rotated, _DIMS)
        self.assertEqual(assembly.seams, fold_panels(net, _DIMS).seams)
        check_tabs(rotated, assembly, turned_bases)
        check_ink(rotated, assembly, _EXPECTED)

    def test_point_and_partial_hinges_are_not_full_sides(self):
        net, _ = _belt()
        for end in ((80, 0), (80, 28 - 1e-4)):
            wrong = replace(net, hinges=(replace(net.hinges[0], end=end), *net.hinges[1:]))
            with self.assertRaises(ConstructionError) as ctx:
                fold_panels(wrong, _DIMS)
            self.assertEqual(ctx.exception.code, "wrong_hinge")

    def test_correct_rectangles_fold_wrong_when_one_turn_is_flipped(self):
        net, _ = _belt()
        wrong = replace(net, hinges=(*net.hinges[:-1], replace(net.hinges[-1], angle=-90)))
        with self.assertRaises(ConstructionError) as ctx:
            fold_panels(wrong, _DIMS)
        self.assertEqual(ctx.exception.code, "wrong_assembled_box")

    def test_wrong_recipient_missing_tab_and_bad_contact_are_separate(self):
        net, bases = _belt()
        assembly = fold_panels(net, _DIMS)
        tab = net.tabs[0]
        for changed, code in ((net.tabs[:-1], "wrong_tab_seam"),
                              ((replace(tab, recipient="N"), *net.tabs[1:]), "wrong_tab_seam"),
                              ((replace(tab, angle=90), *net.tabs[1:]), "wrong_tab_contact"),
                              ((replace(tab, rect=Rect(84, 28, 4, 2)), *net.tabs[1:]), "wrong_tab_contact")):
            wrong_bases = bases if len(changed) != len(net.tabs) or changed[0].rect == tab.rect else {
                **bases, tab.id: ((84, 28), (88, 28))
            }
            with self.subTest(code=code, changed=changed), self.assertRaises(ConstructionError) as ctx:
                check_tabs(replace(net, tabs=changed), assembly, wrong_bases)
            self.assertEqual(ctx.exception.code, code)

    def test_tabs_can_be_flat_disjoint_but_overlap_after_assembly(self):
        net, bases = _belt()
        # E and S own tabs on distinct flat edges. Moving both toward the
        # same top corner makes their glued patches overlap by 2x2 mm.
        e, s, *others = net.tabs
        e = replace(e, rect=Rect(86, 28, 6, 2))
        s = replace(s, rect=Rect(92, 28, 6, 2))
        with self.assertRaises(ConstructionError) as ctx:
            check_tabs(replace(net, tabs=(e, s, *others)), fold_panels(net, _DIMS),
                       {**bases, "et": ((86, 28), (92, 28)), "st": ((92, 28), (98, 28))})
        self.assertEqual(ctx.exception.code, "overlapping_folded_tabs")

    def test_flat_coordinate_claim_does_not_replace_assembled_marking(self):
        net, _ = _belt()
        wrong = replace(net, ink={**net.ink, "y-tip": Rect(27.5, 31.5, 1, 1)})
        with self.assertRaises(ConstructionError) as ctx:
            check_ink(wrong, fold_panels(net, _DIMS), _EXPECTED)
        self.assertEqual(ctx.exception.code, "wrong_marking")
