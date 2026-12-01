"""Independent endpoint geometry and matched-pair checks for PF02-contrast."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from spatial_harness_bench.paperfold.contrast_audit import (
    METRICS,
    OFFLINE_PAIRS,
    PUBLIC_PAIRS,
    audit_pair,
    audit_report,
    solve,
    transport,
)
from spatial_harness_bench.paperfold.model import CONTRAST_TASK, Instance, Requirement
from spatial_harness_bench.paperfold.task import instance_json, load_instance, make_instance, public_files
from spatial_harness_bench.paperfold.template import contrast_template
from spatial_harness_bench.paperfold.verifier import Verdict, verify

ROOT = Path(__file__).resolve().parent.parent


def _literal_svg(x: Decimal, y: Decimal, w: Decimal, h: Decimal) -> bytes:
    u, v = 100 - x - w / 2, 140 - y - h / 2
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="160mm" height="202mm" viewBox="-30 -90 160 202">
  <g id="mark-a">
    <rect x="57.5" y="-10.5" width="1" height="1" fill="#e53935"/>
    <rect x="55.5" y="-10.5" width="1" height="1" fill="#43a047"/>
    <rect x="57.5" y="-12.5" width="1" height="1" fill="#1e88e5"/>
  </g>
  <g id="mark-b">
    <rect x="{u}" y="{v}" width="{w}" height="{h}" fill="#8e24aa"/>
    <rect x="{u - 2}" y="{v}" width="{w}" height="{h}" fill="#00acc1"/>
    <rect x="{u}" y="{v - 2}" width="{w}" height="{h}" fill="#fb8c00"/>
  </g>
</svg>""".encode()


def _closed_b(verdict: Verdict):
    return next(o for o in verdict.observations if (o.marker, o.state) == ("mark-b", "closed"))


class TestPaperfoldContrast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit_report()

    def test_literal_fraction_endpoints_and_rejects_outside_with_independent_sizes(self):
        # Include both endpoint slopes of both regimes, paired with a literal
        # edge midpoint for each. Calculate areas in mm, not with audit helpers.
        profiles = ((41, 2), (45, 5), (58, 28), (60, 29))
        sizes = tuple(product((".98", "1.02"), repeat=2)) + (("1", "1"),)
        for (mid, half), mirrored, high, (width, height) in product(profiles, (False, True), (False, True), sizes):
            band = (.795, .805) if high else (.195, .205)
            case = Instance(CONTRAST_TASK, 0, (
                Requirement("mark-a", "closed", True, (42, 10), (2, 0), (0, 2)),
                Requirement("mark-a", "open", False),
                Requirement("mark-b", "closed", True, origin_visible_fraction_range=band),
                Requirement("mark-b", "open", True, x_axis=(2, 0), y_axis=(0, 2), anchor_window=(33, 38, 67, 47)),
            ), template=contrast_template(mid + half if mirrored else mid - half, mid - half if mirrored else mid + half))
            fractions = (".794", ".795", ".800", ".805", ".806") if high else (".194", ".195", ".200", ".205", ".206")
            with localcontext() as ctx:
                ctx.prec = 25
                w, h = Decimal(width), Decimal(height)
                m = Decimal(half) / 28
                shallow = half <= 5
                x = Decimal(50 if shallow else (64 if mirrored else 36))
                edge_y = Decimal(mid) if shallow else mid - 14 * m
                for index, fraction in enumerate(fractions):
                    with self.subTest(mid=mid, half=half, mirrored=mirrored, width=width, height=height, q=fraction):
                        q = Decimal(fraction)
                        q_small = min(q, 1 - q)
                        if shallow:
                            # Average the visible height of the trapezoid's
                            # two parallel sides to get its area at x=x_center.
                            down = h * (q_small - Decimal(".5"))
                        else:
                            # The exposed corner triangle's area in mm^2 is
                            # vertical_leg^2 / (2*m), hence invert its leg.
                            leg = (q_small * w * h * (2 * m)).sqrt()
                            down = leg - (h + m * w) / 2
                        signed = -down if high else down
                        verdict = verify(case, _literal_svg(x, edge_y + signed, w, h))
                        observation = _closed_b(verdict)
                        self.assertAlmostEqual(observation.visible_fractions["origin"], float(q), places=11)
                        self.assertEqual(observation.allowed_visible_fraction, band)
                        self.assertEqual(observation.visibility_roles, ("origin",))
                        self.assertTrue(verdict.checks["visibility_open_correct"])
                        self.assertEqual(verdict.passed, 0 < index < 4)
                        self.assertEqual(verdict.codes, () if 0 < index < 4 else ("wrong_visibility_fraction",))
                        if verdict.passed:
                            regime = "shallow" if shallow else "steep"
                            bounds = self.report["all_dimensions_absolute_offset_bounds"][regime]
                            perpendicular = signed / (1 + m**2).sqrt()
                            measures = (signed / h, signed, perpendicular / h, perpendicular)
                            for metric, measure in zip(METRICS, measures, strict=True):
                                low, high_value = bounds[metric]
                                self.assertLessEqual(low, abs(float(measure)))
                                self.assertLessEqual(abs(float(measure)), high_value)

    def test_disjoint_intervals_cover_width_and_height_independently(self):
        bounds = self.report["all_dimensions_absolute_offset_bounds"]
        gaps = self.report["all_dimensions_separation_gaps"]
        for metric in METRICS:
            with self.subTest(metric=metric):
                a, b = bounds["shallow"][metric], bounds["steep"][metric]
                actual = max(b[0] - a[1], a[0] - b[1])
                self.assertAlmostEqual(gaps[metric], actual)
                self.assertGreater(actual, 0.0028)
        self.assertGreater(gaps["vertical_over_height"], 0.047)
        self.assertGreater(gaps["vertical_mm"], 0.034)

    def test_matched_pair_transports_signed_offsets_not_absolute_svg(self):
        for first in PUBLIC_PAIRS:
            with self.subTest(seed=first):
                row = audit_pair(first)
                self.assertTrue(row["matched_except_surveyed_top_tip"])
                target = sum(row["target_band"]) / 2
                self.assertEqual(row["reference_passed"], [True, True])
                for seen in row["reference_visible_fractions"]:
                    self.assertAlmostEqual(seen, target)
                self.assertEqual(row["shortcut_passed"], {"fixed_030": [True, False], "fixed_035": [False, False],
                                                          "two_bin": [True, True]})
                for metric in METRICS:
                    self.assertEqual(row["transferred_offsets_rejected_only_closed_visibility"][metric], [True, True])
        for bad in (True, -2, 1, 2**63):
            with self.subTest(seed=bad), self.assertRaises(ValueError):
                audit_pair(bad)
        task = public_files(make_instance(CONTRAST_TASK, 0))["task.json"]
        with self.assertRaisesRegex(ValueError, "unknown offset metric"):
            transport(task, task, metric="pixels")

    def test_wire_round_trip_preserves_public_inputs_and_keeps_private_fields_private(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                case = make_instance(CONTRAST_TASK, seed)
                data, files = instance_json(case), public_files(case)
                private, public = json.loads(data), json.loads(files["task.json"])
                self.assertEqual((public["schema_version"], public["task"]), (6, CONTRAST_TASK))
                self.assertEqual(load_instance(data), case)
                self.assertEqual(public_files(load_instance(data)), files)
                self.assertIn("top_tip_depths", private)
                self.assertNotIn("top_tip_depths", public)
                self.assertNotIn("seed", public)
                self.assertTrue(verify(case, solve(files["task.json"])).passed)

    def test_full_report_proves_all_pairs_and_records_baseline_limitation(self):
        self.assertTrue(self.report["passed"])
        self.assertTrue(set(PUBLIC_PAIRS).isdisjoint(OFFLINE_PAIRS))
        for partition, count in (("public", 5), ("offline", 100)):
            with self.subTest(partition=partition):
                series = self.report[partition]
                self.assertEqual(series["pairs"], count)
                self.assertEqual(series["proven_pairs"], count)
                self.assertEqual(series["reference_passed"], 2 * count)
                self.assertEqual(series["cases"], 2 * count)
                self.assertEqual(series["shortcut_passed"], {"fixed_030": count, "fixed_035": 0, "two_bin": 2 * count})
                self.assertEqual(series["shortcut_complete_pairs"], {"fixed_030": 0, "fixed_035": 0, "two_bin": count})
                self.assertEqual(series["transferred_offsets_rejected_only_closed_visibility"],
                                 dict.fromkeys(METRICS, 2 * count))
                self.assertEqual(set(series["directions"]), {"ascending", "descending"})
                self.assertEqual(len(series["target_band_counts"]), 2)
                self.assertEqual(len(series["a_axis_rotation_counts"]), 4)
                self.assertEqual(len(series["b_axis_rotation_counts"]), 4)

    def test_cli_writes_complete_report_exclusively(self):
        command = [sys.executable, "-m", "spatial_harness_bench.paperfold.contrast_audit"]
        with TemporaryDirectory() as directory:
            out = Path(directory) / "report.json"
            subprocess.run([*command, "--output", str(out)], cwd=ROOT, timeout=30, check=True)
            data = out.read_bytes()
            self.assertEqual(json.loads(data), json.loads(json.dumps(self.report)))
            existing = subprocess.run([*command, "--output", str(out)], cwd=ROOT, timeout=30,
                                      capture_output=True, check=False)
            self.assertEqual(existing.returncode, 2)
            self.assertEqual(out.read_bytes(), data)
