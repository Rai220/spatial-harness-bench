"""Public-only analytic witnesses for the PF04 assembled seam."""

import json
import unittest
from xml.etree import ElementTree

from spatial_harness_bench.paperfold.pf04_audit import audit_report, solve
from spatial_harness_bench.paperfold.task import instance_json, load_instance, make_instance, public_files
from spatial_harness_bench.paperfold.verifier import verify


class TestPF04Task(unittest.TestCase):
    def test_oracle_uses_only_public_dimensions_and_windows(self):
        # In W the common seam is (40,t,0). For t=3.5 the east and
        # bottom U-cap centers are (52,3.5) and (40,68.5), respectively.
        input_data = json.dumps({
            "task": "pf04", "box_dimensions": [40, 30, 12],
            "seam": {"east": {"t_window": [2, 4]}, "bottom": {"t_window": [3, 5]}},
        }).encode("utf-8")
        root = ElementTree.fromstring(solve(input_data))
        self.assertEqual(root.attrib, {"width": "64mm", "height": "84mm", "viewBox": "-12 -12 64 84"})
        expected = {
            "east-ink": "48,2.0 52,3.0 52,4.0 48,3.0",
            "bottom-ink": "36,67.0 40,68.0 40,69.0 36,68.0",
        }
        self.assertEqual({node.attrib["id"]: node.attrib["points"] for node in root}, expected)

    def test_private_roundtrip_and_public_files(self):
        case = make_instance("pf04", 3)
        files = public_files(case)
        self.assertEqual(set(files), {"template.svg", "task.json", "prompt.txt"})
        public = json.loads(files["task.json"])
        self.assertEqual(public["task"], "pf04")
        self.assertNotIn("seed", public)
        self.assertNotIn("seed", files["prompt.txt"].decode("utf-8").lower())
        private_bytes = instance_json(case)
        private = json.loads(private_bytes)
        self.assertEqual(private["seed"], 3)
        self.assertEqual(public["box_dimensions"], private["box_dimensions"])
        self.assertEqual(public["schema_version"], private["schema_version"])
        reloaded = load_instance(private_bytes)
        self.assertEqual(reloaded, case)
        self.assertEqual(public_files(reloaded), files)
        self.assertTrue(verify(reloaded, solve(files["task.json"])).passed)
        private["seam"]["east_window"][0] -= 1
        with self.assertRaises(ValueError):
            load_instance(json.dumps(private).encode("utf-8"))

    def test_reordered_polygons_and_cyclic_points_are_equivalent(self):
        case = make_instance("pf04", 0)
        candidate = solve(public_files(case)["task.json"])
        root = ElementTree.fromstring(candidate)
        for node in root.iter():
            node.tag = node.tag.rsplit("}", 1)[-1]
        root.set("xmlns", "http://www.w3.org/2000/svg")
        root[:] = list(reversed(root))
        for polygon in root:
            points = polygon.attrib["points"].split()
            polygon.set("points", " ".join((points[1], points[0], *points[2:][::-1])))
        alternative = ElementTree.tostring(root)
        self.assertNotEqual(candidate, alternative)
        self.assertTrue(verify(case, alternative).passed)

    def test_generated_domain_and_single_failure_ablations(self):
        report = audit_report()
        self.assertTrue(report["passed"])
        for label, expected in (("public", 5), ("offline", 100)):
            result = report[label]
            self.assertEqual(result["cases"], expected)
            self.assertEqual(result["reference_passed"], expected)
            self.assertEqual(result["ablations_rejected"], {
                "independent_window_centers": expected, "flip_bottom_drift": expected,
            })
            for row in result["items"]:
                self.assertEqual(row["ablation_codes"], {
                    "independent_window_centers": ("wrong_seam_position",),
                    "flip_bottom_drift": ("wrong_seam_tangent",),
                })
        observed = {tuple(row["box_dimensions"]) for row in report["offline"]["items"]}
        self.assertEqual(report["offline"]["distinct_dimension_triples"], len(observed))
        self.assertEqual(tuple(len(set(axis)) for axis in zip(*observed, strict=True)), (3, 3, 3))
