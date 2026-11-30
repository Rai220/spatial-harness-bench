"""PF02-band acceptance, continuity witness, and offset-transfer checks."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from spatial_harness_bench.paperfold.band_audit import OFFLINE_PAIRS, PUBLIC_PAIRS, audit_pair, audit_report, solve
from spatial_harness_bench.paperfold.model import BAND_TASK, Instance, Requirement
from spatial_harness_bench.paperfold.task import instance_json, load_instance, make_instance, public_files
from spatial_harness_bench.paperfold.template import FoldState, edge_template
from spatial_harness_bench.paperfold.verifier import verify

ROOT = Path(__file__).resolve().parent.parent


def literal_case() -> Instance:
    """Build a hand-labeled case without using the production generator."""
    return Instance(BAND_TASK, 0, (
        Requirement("mark-a", "closed", True, (42, 12), (2, 0), (0, 2)),
        Requirement("mark-a", "open", False),
        Requirement("mark-b", "closed", True, origin_visible_fraction_range=(0.45, 0.55)),
        Requirement("mark-b", "open", True, x_axis=(2, 0), y_axis=(0, 2), anchor_window=(33, 38, 67, 47)),
    ), template=edge_template(15, 51))


def literal_svg(fraction: str, width: str = "1", height: str = "1") -> bytes:
    # V line at x=64 is y = 15 + (64-15)*36/70 = 40.2. B is on bottom:
    # U center = (36, 140 - (40.2 + d)). A is held fixed on top.
    w, h = Decimal(width), Decimal(height)
    d = (Decimal(fraction) - Decimal("0.5")) * h
    y = Decimal("99.8") - d - h / 2
    xmin = Decimal(36) - w / 2
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="160mm" height="186mm" viewBox="-30 -74 160 186">
  <g id="mark-a">
    <rect x="57.5" y="-12.5" width="1" height="1" fill="#e53935"/>
    <rect x="55.5" y="-12.5" width="1" height="1" fill="#43a047"/>
    <rect x="57.5" y="-14.5" width="1" height="1" fill="#1e88e5"/>
  </g>
  <g id="mark-b">
    <rect x="{xmin}" y="{y}" width="{w}" height="{h}" fill="#8e24aa"/>
    <rect x="{xmin - 2}" y="{y}" width="{w}" height="{h}" fill="#00acc1"/>
    <rect x="{xmin}" y="{y - 2}" width="{w}" height="{h}" fill="#fb8c00"/>
  </g>
</svg>""".encode()


class TestPaperfoldBand(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit_report()

    def test_partial_fraction_thresholds_accept_both_endpoints_and_reject_outside(self):
        instance = literal_case()
        sizes = (("1", "1"), (".98", ".98"), (".98", "1.02"), ("1.02", ".98"), ("1.02", "1.02"))
        for width, height in sizes:
            for target, accepted in ((".449", False), (".45", True), (".5", True), (".55", True), (".551", False)):
                with self.subTest(width=width, height=height, target=target):
                    verdict = verify(instance, literal_svg(target, width, height))
                    closed = next(o for o in verdict.observations if (o.marker, o.state) == ("mark-b", "closed"))
                    self.assertAlmostEqual(closed.visible_fractions["origin"], float(target), places=12)
                    self.assertEqual(closed.allowed_visible_fraction, (0.45, 0.55))
                    self.assertEqual(closed.visibility_roles, ("origin",))
                    self.assertEqual(verdict.passed, accepted)
                    self.assertEqual(verdict.codes, () if accepted else ("wrong_visibility_fraction",))
                    self.assertEqual(verdict.checks["visibility_closed_correct"], accepted)

    def test_closed_band_ignores_other_tiles_but_requires_full_open_visibility(self):
        case = literal_case()
        svg = literal_svg(".5")
        accepted = verify(case, svg)
        self.assertTrue(accepted.passed)
        closed, opened = [o for o in accepted.observations if o.marker == "mark-b"]
        self.assertAlmostEqual(closed.visible_fractions["origin"], 0.5)
        self.assertEqual(closed.visible_fractions["x-tip"], 0.0)
        self.assertEqual(closed.visible_fractions["y-tip"], 1.0)
        self.assertEqual(opened.visible_fractions, {"origin": 1.0, "x-tip": 1.0, "y-tip": 1.0})
        self.assertEqual(accepted.as_dict()["observations"][2]["visibility_roles"], ("origin",))
        self.assertNotIn("visibility_roles", accepted.as_dict()["observations"][3])
        # Isolate the open visibility check by holding the top folded when
        # observing B in an evaluator-only typed probe. Remove A/open since
        # retaining that fold would otherwise fail its unrelated hidden check.
        top_folded = case.template.states[0]
        remasked = replace(
            case, requirements=case.requirements[:1] + case.requirements[2:],
            template=replace(case.template, states=(top_folded, FoldState("open", top_folded.poses))),
        )
        rejected = verify(remasked, svg)
        self.assertEqual(rejected.codes, ("occluded",))
        self.assertEqual(rejected.checks["visibility_closed_correct"], True)
        self.assertEqual(rejected.checks["visibility_open_correct"], False)

    def test_paired_shift_fails_even_for_identical_signed_slope(self):
        report = audit_pair(0)
        self.assertTrue(report["identical_nonlayout_inputs"])
        self.assertEqual(report["depth_shift_mm"], 1.0)
        self.assertAlmostEqual(report["maximum_band_width_mm_with_rounding"], 0.102, places=6)
        self.assertTrue(report["disjoint_acceptance_strips"])
        self.assertEqual(report["reference_passed"], [True, True])
        self.assertEqual(report["cross_codes"], [("wrong_visibility_fraction",)] * 2)
        self.assertTrue(report["coarse_depth_baseline_identical_svg"])
        self.assertEqual(report["coarse_depth_baseline_passed"], [True, False])
        for start in (True, -2, 1, 2**63):
            with self.subTest(start=start), self.assertRaises(ValueError):
                audit_pair(start)

    def test_wire_round_trips_fraction_without_survey_metadata_in_public(self):
        instance = make_instance(BAND_TASK, 0)
        data = instance_json(instance)
        files = public_files(instance)
        private, public = json.loads(data), json.loads(files["task.json"])
        self.assertEqual(load_instance(data), instance)
        self.assertEqual(public_files(load_instance(data)), files)
        self.assertEqual((public["schema_version"], public["task"]), (4, BAND_TASK))
        self.assertIn("top_tip_depths", private)
        self.assertNotIn("top_tip_depths", public)
        self.assertNotIn("seed", public)
        closed = private["requirements"][2]
        self.assertEqual(closed["origin_visible_fraction_range"], [0.45, 0.55])
        self.assertNotIn("anchor", closed)
        self.assertTrue(verify(instance, solve(files["task.json"])).passed)
        for wrong in (
            {"origin_visible_fraction_range": [0.44, 0.55]},
            {"origin_visible_fraction_range": [0.45, 0.55, 0.6]},
            {"origin_visible_fraction_range": ["0.45", "0.55"]},
            {"origin_visible_fraction_range": [True, False]},
            {"visible": False},
            {"anchor": [64, 40.2]},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                bad = private | {"requirements": private["requirements"][:2] + [closed | wrong]
                                 + private["requirements"][3:]}
                load_instance(json.dumps(bad).encode())

    def test_all_public_and_offline_cases_and_baseline(self):
        self.assertTrue(self.report["passed"])
        self.assertTrue(set(PUBLIC_PAIRS).isdisjoint(OFFLINE_PAIRS))
        for partition, n in (("public", 5), ("offline", 100)):
            part = self.report[partition]
            for key in ("pairs", "proven_pairs", "coarse_depth_baseline_passed", "deterministic_depth_blind_pass_upper_bound"):
                self.assertEqual(part[key], n, key)
            for key in ("cases", "reference_passed", "cross_rejected_only_closed_visibility"):
                self.assertEqual(part[key], 2 * n, key)
            self.assertEqual(part["coarse_depth_baseline_full_pairs"], 0)
            self.assertEqual(set(part["depth_class_by_sign_counts"]),
                             {"shallow_negative", "shallow_positive", "deep_negative", "deep_positive"})
            for marker in ("a", "b"):
                histogram = part[f"{marker}_x_axis_orientation_counts"]
                self.assertEqual(len(histogram), 4)
                self.assertEqual(sum(histogram.values()), n)

    def test_audit_cli_output_is_reproducible_and_not_overwritten(self):
        cli = [sys.executable, "-m", "spatial_harness_bench.paperfold.band_audit"]
        with TemporaryDirectory() as directory:
            out = Path(directory) / "report.json"
            subprocess.run([*cli, "--output", str(out)], cwd=ROOT, timeout=30, check=True)
            original = out.read_bytes()
            self.assertEqual(json.loads(original), json.loads(json.dumps(self.report)))
            existing = subprocess.run([*cli, "--output", str(out)], cwd=ROOT, timeout=30, capture_output=True, check=False)
            self.assertEqual(existing.returncode, 2)
            self.assertEqual(out.read_bytes(), original)
