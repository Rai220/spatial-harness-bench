"""Literal geometric controls for the PF03 fixed folding program."""

from itertools import combinations
import json
from math import sqrt
from pathlib import Path
import unittest

from spatial_harness_bench.paperfold.fold_program import FoldProgram, FoldStep, Hinge
from spatial_harness_bench.paperfold.geometry import area, contains, intersection, rectangle
from spatial_harness_bench.paperfold.pf03_layout import DART
from spatial_harness_bench.paperfold.rigid import Rigid, rotation_about

FIXTURE = Path(__file__).parent / "fixtures/paperfold/pf03/nested_hinge.json"


class TestPF03NestedHinge(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(FIXTURE.read_bytes())
        self.hinges = tuple(Hinge(**(h | {"start": tuple(h["start"]), "end": tuple(h["end"])}))
                            for h in self.case["hinges"])
        self.program = FoldProgram(self.case["root"], self.hinges)
        self.steps = tuple(FoldStep(**s) for s in self.case["sequence"])

    def assert_vector(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, b, places=11)

    def assert_pose(self, pose, name):
        probes = self.case["probes"]
        reference = probes[name]
        for point, target in zip(probes["points_U"], reference["points_W"], strict=True):
            self.assert_vector(pose.point(tuple(point)), target)
        self.assert_vector(pose.vector(tuple(probes["normal_U"])), reference["normal_W"])
        for end, target in zip((self.hinges[1].start, self.hinges[1].end), reference["hinge_W"], strict=True):
            self.assert_vector(pose.point(end), target)

    def test_manual_points_normal_and_carried_hinge(self):
        after_wing, final = self.program.trace(self.steps)
        self.assert_pose(after_wing["tip"], "after_parent")
        self.assert_pose(final["tip"], "final")

    def test_chronological_reorder_changes_checkpoint_not_final_pose(self):
        first, final = self.program.trace(self.steps[::-1])
        self.assert_pose(first["tip"], "child_first_checkpoint")
        # The same local angles can yield the same final pose via another history.
        self.assert_pose(final["tip"], "final")
        wing, reference_final = self.program.trace(self.steps)
        self.assertNotEqual(first["tip"].point((3, 2, 0)), wing["tip"].point((3, 2, 0)))
        self.assert_pose(reference_final["tip"], "final")

    def test_wrong_composition_and_frozen_world_axis_do_not_match(self):
        wing, child = self.hinges
        a = rotation_about(wing.start, wing.end, 90)
        b = rotation_about(child.start, child.end, 90)
        expected = self.case["probes"]["final"]["points_W"][0]
        self.assert_vector(a.compose(b).point((3, 2, 0)), expected)
        for mutant in (b.compose(a), b, a, Rigid()):
            with self.subTest(mutant=mutant):
                self.assertGreater(sum((x-y)**2 for x, y in zip(mutant.point((3,2,0)), expected, strict=True)), 0.5)

    def test_hinge_order_in_input_does_not_change_the_tree(self):
        reordered = FoldProgram(self.case["root"], self.hinges[::-1])
        self.assert_pose(reordered.trace(self.steps)[-1]["tip"], "final")

    def test_signed_non_quarter_fold_preserves_axis_and_length(self):
        a, b = (4, 2, 0), (4, 5, 0)
        p = (6, 3, 0)
        forward = rotation_about(a, b, 60)
        back = rotation_about(a, b, -60)
        self.assert_vector(forward.point(a), a)
        self.assert_vector(forward.point(b), b)
        self.assert_vector(forward.point(p), (5, 3, -sqrt(3)))
        self.assert_vector(forward.vector((0, 0, 1)), (sqrt(3) / 2, 0, 0.5))
        self.assert_vector(back.point(forward.point(p)), p)

    def test_invalid_hinge_tree_and_commands(self):
        wing, child = self.hinges
        for bad in ((child,), (wing, wing), (Hinge("tip", "body", wing.start, wing.end), *self.hinges),
                    (Hinge("body", "wing", wing.start, wing.start),)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                FoldProgram("body", bad)
        for command in (FoldStep("missing", 90), FoldStep("body", 90), FoldStep("tip", float("nan"))):
            with self.subTest(command=command), self.assertRaises(ValueError):
                self.program.trace((command,))

    def test_literal_dart_material_and_final_layers(self):
        sheet = rectangle((-48, 0, 48, 120))
        self.assertEqual(len(DART.panels), 6)
        self.assertAlmostEqual(sum(area(panel.polygon) for panel in DART.panels), 96 * 120)
        for panel in DART.panels:
            self.assertTrue(contains(sheet, panel.polygon))
        for a, b in combinations(DART.panels, 2):
            self.assertAlmostEqual(area(intersection(a.polygon, b.polygon)), 0)
        panels = {p.id: p for p in DART.panels}
        spec = DART.public_fold_spec()
        for joint in spec["hinges"]:
            shared = tuple(tuple(endpoint[:2]) for endpoint in (joint["start"], joint["end"]))
            self.assertEqual(panels[joint["child"]].hinge, shared)
            self.assertTrue(contains(panels[joint["parent"]].polygon, shared))

        expected = {
            ("top", "left-wing"): ((-30, 64), (-1096 / 61, 4170 / 61), True),
            ("bottom", "right-nose"): ((38, 5), (-6533 / 305, 9694 / 305), True),
            ("bottom", "left-wing"): ((-30, 64), (1096 / 61, 4170 / 61), False),
            ("top", "right-nose"): ((38, 5), (6533 / 305, 9694 / 305), False),
        }
        for (view, panel), (point, v, printed) in expected.items():
            with self.subTest(view=view, panel=panel):
                surface = next(s for s in DART.surfaces(view) if s.panel == panel)
                self.assert_vector(surface.projection.point(point), v)
                self.assertEqual(surface.print_visible, printed)
        for side in ("left", "right"):
            layers = {v: [s.panel for s in DART.surfaces(v)] for v in ("top", "bottom")}
            self.assertLess(layers["top"].index(f"{side}-nose"), layers["top"].index(f"{side}-wing"))
            self.assertGreater(layers["bottom"].index(f"{side}-nose"), layers["bottom"].index(f"{side}-wing"))
