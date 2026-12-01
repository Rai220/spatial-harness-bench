"""Public-inverse controls and scored PF06 interventions."""

import json
from math import cos, dist, pi, sin
from unittest import TestCase
from xml.etree import ElementTree as ET

from spatial_harness_bench.paperfold.depth import DepthPlane, OpaqueProjection
from spatial_harness_bench.paperfold.geometry import GeometryLimit, rectangle
from spatial_harness_bench.paperfold.pf06_audit import _scene, audit_exposures, audit_pair, audit_report, solve
from spatial_harness_bench.paperfold.pf06_ink import _atlas_masks, projected_paint
from spatial_harness_bench.paperfold.pf06_layout import CRANE
from spatial_harness_bench.paperfold.task import instance_json, load_instance, make_instance, public_files
from spatial_harness_bench.paperfold.verifier import verify


class TestPF06Task(TestCase):
    def test_public_camera_inverse_reaches_literal_material_positions(self):
        # Numeric controls were derived from the authored fold trace, before
        # this observer-space inversion or task generation was implemented.
        fold = json.dumps(CRANE.public_fold_spec(), separators=(",", ":"))
        probes = (
            ("final-front", "m120", (55.092811, 76.293913), (66.2212, 11.6918), 31.664100),
            ("final-rear", "m007", (-55.092811, 76.293913), (188.3082, 133.7788), 31.664100),
            ("final-front", "m051", (58.363841, 131.196129), (1.8208, 183.5124), 0),
            ("final-rear", "m071", (-70.727007, 87.225686), (140.9034, 16.2762), 0),
            ("petal-back", "m053", (112.3843562, 88.9165562), (52.5048, 170.963), 0),
        )
        for view, atom, target, source, depth in probes:
            with self.subTest(view=view, atom=atom):
                chart = _scene(fold, view)[atom].chart
                self.assertLess(dist(chart.inverse(target), source), 5e-6)
                self.assertLess(dist(chart.project(source), target), 3e-6)
                self.assertAlmostEqual(chart.depth_at_v(target), depth, places=5)
                self.assertTrue(chart.expects_front)

    def test_fixed_ray_checks_the_entire_intermediate_patch_on_both_final_sides(self):
        payload = public_files(make_instance("pf06", 0))["task.json"]
        exposures = audit_exposures(payload)
        self.assertEqual(exposures["petal-mark"],
                         {"petal-back": "clear", "final-front": "full_cover", "final-rear": "backside"})
        self.assertEqual(exposures["wing-a"]["final-front"], "clear")
        self.assertEqual(exposures["wing-c"]["final-rear"], "clear")

    def test_fixed_role_solver_does_not_need_the_sequence_or_unscored_checkpoint(self):
        # This ablation assumes the witness solver already knows which atom
        # carries each role. It does not measure the cost of finding those atoms.
        for seed in (0, 1):
            with self.subTest(seed=seed):
                case = make_instance("pf06", seed)
                original = public_files(case)["task.json"]
                reduced = json.loads(original)
                fold = reduced["fold_program"]
                del fold["sequence"]
                del fold["views"]["closed-base"]
                fold["stages"] = [{"step": s["step"], "material": s["material"]}
                                  for s in fold["stages"] if s["step"] in (5, 11)]
                for key in ("label", "parts"):
                    del fold["wing_lift"][key]
                answer = solve(json.dumps(reduced).encode())
                self.assertEqual(answer, solve(original))
                self.assertTrue(verify(case, answer).passed)

    def test_public_files_private_roundtrip_and_seed_safety(self):
        case = make_instance("pf06", 31)
        artifacts = public_files(case)
        self.assertEqual(set(artifacts), {"template.svg", "task.json", "prompt.txt"})
        task = json.loads(artifacts["task.json"])
        self.assertNotIn("seed", task)
        self.assertTrue(all("atom" not in target and "material" not in target for target in task["targets"]))
        restored = load_instance(instance_json(case))
        self.assertEqual(restored, case)
        self.assertEqual(public_files(restored), artifacts)
        self.assertTrue(verify(restored, solve(artifacts["task.json"])).passed)
        for bad in (-2, 1, True, 2**63 - 1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit_pair(bad)

    def test_reversed_winding_alternate_numbers_and_polygon_order_are_equivalent(self):
        case = make_instance("pf06", 3)
        candidate = solve(public_files(case)["task.json"])
        root = ET.fromstring(candidate)
        for node in root.iter():
            node.tag = node.tag.rsplit("}", 1)[-1]
        root.set("xmlns", "http://www.w3.org/2000/svg")
        root.set("width", "2e2mm")
        root.set("viewBox", "0,0,200.0,2e2")
        for child in list(root)[::-1]:
            root.remove(child)
            child.set("points", "  ".join(child.attrib["points"].split()[::-1]))
            child.set("fill", child.attrib["fill"].upper())
            root.append(child)
        self.assertTrue(verify(case, ET.tostring(root)).passed)

    def test_oversized_intermediate_patch_fails_leakage_without_harming_final_views(self):
        case = make_instance("pf06", 0)
        files = public_files(case)
        target = next(t for t in json.loads(files["task.json"])["targets"] if t["part"] == "petal-mark")
        root = ET.fromstring(solve(files["task.json"]))
        for node in root.iter():
            node.tag = node.tag.rsplit("}", 1)[-1]
        root.set("xmlns", "http://www.w3.org/2000/svg")
        polygon = next(p for p in root if p.attrib["fill"] == target["color"])
        points = [tuple(map(float, token.split(","))) for token in polygon.attrib["points"].split()]
        x, y = (sum(coords) / len(points) for coords in zip(*points, strict=True))
        polygon.set("points", " ".join(f"{x + 1.2*(a-x):.12f},{y + 1.2*(b-y):.12f}" for a, b in points))
        verdict = verify(case, ET.tostring(root))
        self.assertEqual(verdict.codes, ("color_leakage",), verdict.detail)
        self.assertEqual({k for k, ok in verdict.checks.items() if ok is False}, {"color_petal-back_correct"})

    def test_full_sheet_is_graded_and_numerical_atlas_seams_do_not_abort_a_series(self):
        candidate = (b'<svg xmlns="http://www.w3.org/2000/svg" width="200mm" height="200mm" '
                     b'viewBox="0 0 200 200"><polygon fill="#e53935" points="0,0 200,0 200,200 0,200"/></svg>')
        verdict = verify(make_instance("pf06", 0), candidate)
        self.assertFalse(verdict.passed)
        self.assertTrue(verdict.checks["geometry_valid"])
        self.assertEqual(set(verdict.codes), {"wrong_color_coverage", "color_leakage"})
        # Mask construction validates every full pair, even before encountering paint.
        for state in ("petal-back", "closed-base", "final-front", "final-rear"):
            self.assertEqual(projected_paint(CRANE, (), state), {})

    def test_near_collinear_crossing_pentagram_is_rejected_as_invalid_syntax(self):
        points = " ".join(f"{75 + 10*cos(0.1 + 4*pi*n/5):.14f},{75 + 1e-11*sin(0.1 + 4*pi*n/5):.14f}"
                          for n in range(5))
        candidate = (f'<svg xmlns="http://www.w3.org/2000/svg" width="200mm" height="200mm" '
                     f'viewBox="0 0 200 200"><polygon fill="#e53935" points="{points}"/></svg>').encode()
        verdict = verify(make_instance("pf06", 0), candidate)
        self.assertEqual(verdict.codes, ("invalid_paint_polygon",))
        self.assertFalse(verdict.checks["geometry_valid"])

    def test_atlas_seam_exception_does_not_hide_positive_area_layer_conflicts(self):
        a = OpaqueProjection(rectangle((0, 0, 1, 1)), DepthPlane(), 2)
        edge_roundoff = OpaqueProjection(rectangle((1-5e-9, 0, 2, 1)), DepthPlane(), 2)
        conflict = OpaqueProjection(rectangle((1-1e-4, 0, 2, 1)), DepthPlane(), 2)
        distinct_layer = OpaqueProjection(edge_roundoff.polygon, DepthPlane(), 3)
        self.assertEqual(_atlas_masks(a, (edge_roundoff, distinct_layer)), (distinct_layer,))
        with self.assertRaisesRegex(GeometryLimit, "declared layer order"):
            _atlas_masks(a, (conflict,))

    def test_full_audit_accepts_all_references_and_rejects_intermediate_controls(self):
        report = audit_report()
        self.assertTrue(report["passed"])
        for partition, pairs in (("public", 5), ("offline", 100)):
            data = report[partition]
            self.assertEqual(data["pairs"], pairs)
            self.assertEqual(data["reference_passed"], 2*pairs)
            self.assertEqual(data["swapped_failed_only_intermediate"], 2*pairs)
            self.assertEqual(data["omitted_failed_only_intermediate"], 2*pairs)
            self.assertEqual(data["analytic_certified_cases"], 2*pairs)
