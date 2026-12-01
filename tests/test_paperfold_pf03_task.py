"""Independent public-geometry controls for the fixed PF03 dart."""

from fractions import Fraction
import json
import unittest
from xml.etree import ElementTree as ET

from spatial_harness_bench.paperfold.pf03_audit import audit_report, solve, unfolded_point
from spatial_harness_bench.paperfold.task import instance_json, load_instance, make_instance, public_files
from spatial_harness_bench.paperfold.verifier import verify


class TestPF03Task(unittest.TestCase):
    def test_literal_inverse_on_both_wings_and_both_nose_flaps(self):
        # Hand calculations: left wing U(-30,64) → S=-1096/61, F=4170/61.
        # Right nose U(38,5) → (r',y')=(134/5,137/5) after nose reflection;
        # bottom camera sees S=-6533/305, F=9694/305. Reflect signs for each pair.
        for sign in (-1, 1):
            self.assertEqual(
                unfolded_point((sign * Fraction(1096, 61), Fraction(4170, 61)), "top", sign),
                (sign * 30, 64),
            )
            self.assertEqual(
                unfolded_point((sign * Fraction(6533, 305), Fraction(9694, 305)), "bottom", sign),
                (-sign * 38, 5),
            )

    def test_one_layer_is_visible_on_opposite_sides_and_keeps_hidden_markers_hidden(self):
        case = make_instance("pf03", 0)
        candidate = solve(public_files(case)["task.json"])
        result = verify(case, candidate)
        self.assertTrue(result.passed, result)
        self.assertTrue(result.checks["visibility_top_correct"])
        self.assertTrue(result.checks["visibility_bottom_correct"])
        self.assertEqual(len(result.observations), 4)
        visible = {(o.marker, o.state): o.required_visible for o in result.observations}
        self.assertEqual(
            visible,
            {("mark-a", "top"): True, ("mark-a", "bottom"): False,
             ("mark-b", "top"): False, ("mark-b", "bottom"): True},
        )
        for observation in result.observations:
            amounts = tuple(observation.visible_fractions.values())
            self.assertEqual(len(amounts), 3)
            if observation.required_visible:
                self.assertTrue(observation.print_visible)
                self.assertGreaterEqual(min(amounts), 0.99)
            else:
                self.assertLessEqual(max(amounts), 0.01)

    def test_lexically_equivalent_svg(self):
        case = make_instance("pf03", 1)
        candidate = solve(public_files(case)["task.json"])
        equivalent = (candidate.replace(b'width="1" height="1"', b'height="1.0"  width="1e0"')
                                .replace(b"<g id=", b"\n  <g  id="))
        self.assertNotEqual(candidate, equivalent)
        self.assertTrue(verify(case, equivalent).passed)

    def test_reflecting_only_a_single_marker_rejects_handedness_at_correct_origin(self):
        case = make_instance("pf03", 2)
        root = ET.fromstring(solve(public_files(case)["task.json"]))
        for node in root.iter():
            node.tag = node.tag.rsplit("}", 1)[-1]
        root.set("xmlns", "http://www.w3.org/2000/svg")
        tiles = root[0]
        origin_x = Fraction(tiles[0].attrib["x"])
        for tile in list(tiles)[1:]:
            x = 2 * origin_x - Fraction(tile.attrib["x"])
            tile.set("x", f"{float(x):.12f}")
        result = verify(case, ET.tostring(root))
        self.assertFalse(result.passed)
        self.assertTrue(result.checks["geometry_valid"])
        self.assertTrue(result.checks["position_correct"])
        self.assertFalse(result.checks["chirality_correct"])
        self.assertIn("mirrored", result.codes)

    def test_private_reload_does_not_publish_seed_or_inversion(self):
        case = make_instance("pf03", 3)
        files = public_files(case)
        self.assertEqual(set(files), {"template.svg", "task.json", "prompt.txt"})
        spec = json.loads(files["task.json"])
        self.assertNotIn("seed", spec)
        self.assertNotIn("answer.svg", files)
        private = instance_json(case)
        self.assertEqual(json.loads(private)["seed"], 3)
        self.assertEqual(public_files(load_instance(private)), files)
        self.assertTrue(verify(load_instance(private), solve(files["task.json"])).passed)

    def test_generated_domain_is_solvable_but_ablations_are_not(self):
        report = audit_report()
        self.assertTrue(report["passed"])
        for label, expected in (("public", 5), ("offline", 100)):
            series = report[label]
            self.assertEqual(series["cases"], expected)
            self.assertEqual(series["reference_passed"], expected)
            self.assertEqual(series["ablations_rejected"], {"omit_nose_reflection": expected, "swap_wing": expected})
            for row in series["items"]:
                self.assertIn("wrong_side", row["ablation_codes"]["omit_nose_reflection"])
                self.assertIn("wrong_position", row["ablation_codes"]["swap_wing"])
        for observed in report["offline"]["span_profile"].values():
            self.assertEqual(set(observed), {"negative", "positive"})
