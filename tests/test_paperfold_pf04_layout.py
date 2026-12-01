"""Independent Cartesian controls for the PF04 box net and cut seam."""

from dataclasses import FrozenInstanceError
from itertools import combinations, pairwise, product
from typing import cast
import unittest

from spatial_harness_bench.paperfold.geometry import area, intersection
from spatial_harness_bench.paperfold.pf04_layout import BoxLayout
from spatial_harness_bench.paperfold.rigid import Point3
from spatial_harness_bench.paperfold.template import PrintTemplate


class TestPF04Layout(unittest.TestCase):
    def test_literal_face_corners_and_outward_normals(self):
        layout = BoxLayout(40, 30, 12)
        expected = {
            "top": (((0, 0, 12), (40, 0, 12), (40, 30, 12), (0, 30, 12)), (0, 0, 1)),
            "north": (((0, 0, 0), (40, 0, 0), (40, 0, 12), (0, 0, 12)), (0, -1, 0)),
            "south": (((0, 30, 12), (40, 30, 12), (40, 30, 0), (0, 30, 0)), (0, 1, 0)),
            "west": (((0, 0, 0), (0, 0, 12), (0, 30, 12), (0, 30, 0)), (-1, 0, 0)),
            "east": (((40, 0, 12), (40, 0, 0), (40, 30, 0), (40, 30, 12)), (1, 0, 0)),
            "bottom": (((0, 30, 0), (40, 30, 0), (40, 0, 0), (0, 0, 0)), (0, 0, -1)),
        }
        self.assertEqual(layout.print_bounds, (-12, -12, 52, 72))
        self.assertEqual({panel.id for panel in layout.panels}, set(expected))
        for panel in layout.panels:
            with self.subTest(panel=panel.id):
                points, outward = expected[panel.id]
                pose = layout.pose(panel.id)
                self.assertEqual(tuple(pose.point((u, v, 0)) for u, v in panel.polygon), points)
                self.assertEqual(pose.vector((0, 0, 1)), outward)

    def test_every_size_closes_a_cartesian_box_from_nonoverlapping_panels(self):
        for length, width, height in product((36, 40, 44), (26, 30, 34), (10, 12, 14)):
            with self.subTest(length=length, width=width, height=height):
                layout = BoxLayout(length, width, height)
                vertices = set(product((0, length), (0, width), (0, height)))
                planes = {
                    "top": (2, height), "north": (1, 0), "south": (1, width),
                    "west": (0, 0), "east": (0, length), "bottom": (2, 0),
                }
                per_edge: dict[frozenset[Point3], int] = {}
                for panel in layout.panels:
                    axis, distance = planes[panel.id]
                    folded = tuple(layout.pose(panel.id).point((*p, 0)) for p in panel.polygon)
                    self.assertEqual(set(folded), {p for p in vertices if p[axis] == distance})
                    for start, end in pairwise((*folded, folded[0])):
                        edge = frozenset((start, end))
                        per_edge[edge] = per_edge.get(edge, 0) + 1
                self.assertEqual(per_edge, {
                    frozenset((a, b)): 2
                    for a, b in combinations(vertices, 2)
                    if sum(x != y for x, y in zip(a, b, strict=True)) == 1
                })
                for first, second in combinations(layout.panels, 2):
                    self.assertEqual(area(intersection(first.polygon, second.polygon)), 0)

    def test_disjoint_flat_cut_edges_coincide_with_the_same_world_parameter(self):
        for length, width, height in ((36, 34, 10), (40, 30, 12), (44, 26, 14)):
            layout = BoxLayout(length, width, height)
            for t in (0, 3.5, width, width - 2.25):
                with self.subTest(size=(length, width, height), t=t):
                    east = (length + height, t, 0)
                    bottom = (length, 2 * width + height - t, 0)
                    self.assertNotEqual(east, bottom)
                    self.assertEqual(layout.pose("east").point(east), (length, t, 0))
                    self.assertEqual(layout.pose("bottom").point(bottom), (length, t, 0))

    def test_public_crease_tree_contains_only_the_raw_folds(self):
        layout = BoxLayout(40, 30, 12)
        spec = layout.public_fold_spec()
        self.assertEqual(set(spec), {"root", "root_translation", "flat_print_normal", "hinges", "sequence"})
        self.assertEqual((spec["root"], spec["root_translation"]), ("top", (0, 0, 12)))
        self.assertEqual(spec["sequence"], [
            {"child": "north", "degrees": 90},
            {"child": "south", "degrees": -90},
            {"child": "west", "degrees": -90},
            {"child": "east", "degrees": 90},
            {"child": "bottom", "degrees": -90},
        ])
        panels = {panel.id: panel for panel in layout.panels}
        self.assertEqual({hinge["child"] for hinge in spec["hinges"]}, set(panels) - {"top"})
        for joint in spec["hinges"]:
            parent, child = joint["parent"], joint["child"]
            flat = tuple(end[:2] for end in (joint["start"], joint["end"]))
            self.assertEqual(panels[child].hinge, flat)
            self.assertTrue(set(flat) <= set(panels[parent].polygon) & set(panels[child].polygon))
            for p in (joint["start"], joint["end"]):
                self.assertEqual(layout.pose(parent).point(p), layout.pose(child).point(p))

    def test_layout_identity_and_validation(self):
        layout = BoxLayout(40, 30, 12)
        self.assertEqual(layout, BoxLayout(40, 30, 12))
        template: PrintTemplate = layout
        self.assertEqual(template.id, "box-net-v1")
        with self.assertRaises(FrozenInstanceError):
            setattr(layout, "height", 14)
        with self.assertRaisesRegex(ValueError, "no face"):
            layout.pose("not-a-face")
        for dims in ((41, 30, 12), (40, 0, 12), (40, 30, -12), (cast(int, 40.0), 30, 12)):
            with self.subTest(dims=dims), self.assertRaisesRegex(ValueError, "unsupported PF04"):
                BoxLayout(*dims)
