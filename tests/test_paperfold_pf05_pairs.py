"""Independent numeric, file-contract, and paired diagnostic PF05 checks."""

from copy import deepcopy
from dataclasses import replace
import json
import unittest

from spatial_harness_bench.paperfold.pf05_audit import _area, _contains, _tile_exposure, _triangles, audit_report, solve
from spatial_harness_bench.paperfold.task import instance_json, load_instance, make_instance, public_files
from spatial_harness_bench.paperfold.verifier import verify


class TestPF05Pairs(unittest.TestCase):
    def test_literal_rays_change_foreground_material_inside_one_frame(self):
        ray = (.5, .59)
        expected = (
            ("aperture-a", ((0, 0), (0, 1), (1, 1)), 0.08157050214774077),
            ("aperture-b", ((0, 0), (1, 0), (1, 1)), 0.7949558417934945),
        )
        for view, front_q, depth in expected:
            with self.subTest(view=view):
                carrier, others = _triangles(view, 1)
                faces = [f for f in (carrier, *others) if _area(f.polygon) > 1e-8 and _contains(f.polygon, ray)]
                foremost = max(faces, key=lambda f: f.ray_depth(ray))
                self.assertEqual(foremost.q, front_q)
                self.assertAlmostEqual(foremost.ray_depth(ray), depth, places=12)
                self.assertGreater(foremost.ray_depth(ray), 0)
                # Both north and east sectors still project within the same
                # frame, i.e. this difference is not caused by camera crop.
                self.assertTrue(all(-1.2 <= x <= 1.2 and -1.2 <= y <= 1.2
                                    for f in (carrier, *others) for x, y in f.polygon))

    def test_literal_opening_witnesses_have_strict_full_tile_margins(self):
        views = ("aperture-a", "aperture-b", "reveal")
        bounds = (-240, -240, 240, 240)
        for origin, b_expected in (((156, 380), "opaque_cover"), ((190, 384), "clear")):
            # A probe expanded beyond all admissible center shifts (+/-0.6
            # mm), axis offsets (2 mm) and half-tile extents (0.51 mm).
            results = tuple(_tile_exposure(origin, 3.2, state, 200, bounds) for state in views)
            self.assertEqual(results, ("clear", b_expected, "clear"))

    def test_roundtrip_preserves_inputs_and_hides_seed(self):
        for seed in (0, 1, 1000, 1001):
            with self.subTest(seed=seed):
                case = make_instance("pf05", seed)
                serialized = instance_json(case)
                reloaded = load_instance(serialized)
                files = public_files(case)
                self.assertEqual(reloaded, case)
                self.assertEqual(set(files), {"template.svg", "task.json", "prompt.txt"})
                self.assertEqual(public_files(reloaded), files)
                self.assertNotIn("seed", json.loads(files["task.json"]))
                self.assertTrue(verify(reloaded, solve(files["task.json"])).passed)

    def test_svg_can_be_lexically_rewritten(self):
        case = make_instance("pf05", 0)
        answer = solve(public_files(case)["task.json"])
        rewritten = answer.replace(b'width="1" height="1"', b'height="1e0"  width="1.00"')
        self.assertNotEqual(answer, rewritten)
        self.assertTrue(verify(case, rewritten).passed)

    def test_inclusive_aperture_window_contributes_to_score(self):
        hidden = make_instance("pf05", 0)
        files = public_files(hidden)
        spec = json.loads(files["task.json"])
        modified = deepcopy(spec)
        next(r for r in modified["requirements"] if r["state"] == "aperture-a")["anchor_window"] = (0, 0, 1, 1)
        with self.assertRaisesRegex(ValueError, "aperture-A"):
            solve(json.dumps(modified).encode())

        case = replace(hidden, requirements=tuple(
            replace(req, anchor_window=(0, 0, 1, 1)) if req.state == "aperture-a" else req
            for req in hidden.requirements
        ))
        verdict = verify(case, solve(files["task.json"]))
        self.assertFalse(verdict.passed)
        self.assertEqual(verdict.codes, ("wrong_position",))
        self.assertEqual({k for k, v in verdict.checks.items() if v is False}, {"position_correct"})

    def test_pairs_are_diagnostic_and_confirmed_by_analytic_rays(self):
        report = audit_report()
        for section, count in (("public", 5), ("offline", 100)):
            scores = report[section]
            self.assertEqual(scores["pairs"], count)
            self.assertEqual(scores["cases"], 2 * count)
            self.assertEqual(scores["proven_pairs"], count)
            self.assertEqual(scores["reference_passed"], 2 * count)
            self.assertEqual(scores["ray_certified_cases"], 2 * count)
            self.assertEqual(scores["swapped_failed_only_aperture_b"], 2 * count)
            self.assertEqual(scores["blind_placement_passed"], count)
        self.assertTrue(report["passed"])
