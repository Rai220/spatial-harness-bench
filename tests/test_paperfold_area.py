"""PF02-area tests: triangular occlusion measurements and paired controls."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from spatial_harness_bench.paperfold.area_audit import OFFLINE_PAIRS, PUBLIC_PAIRS, audit_pair, audit_report, solve
from spatial_harness_bench.paperfold.model import AREA_TASK, Instance, Requirement
from spatial_harness_bench.paperfold.task import instance_json, load_instance, make_instance, public_files
from spatial_harness_bench.paperfold.template import area_template
from spatial_harness_bench.paperfold.verifier import verify

ROOT = Path(__file__).resolve().parent.parent


def literal_case(high_fraction: bool, reverse_edge: bool = False) -> Instance:
    """Hand-labeled case; the line passes through (50, 44) with |slope|=6/7."""
    tips = (68, 20) if reverse_edge else (20, 68)
    return Instance(AREA_TASK, int(high_fraction), (
        Requirement("mark-a", "closed", True, (42, 12), (2, 0), (0, 2)),
        Requirement("mark-a", "open", False),
        Requirement("mark-b", "closed", True, origin_visible_fraction_range=(0.78, 0.82) if high_fraction
                    else (0.18, 0.22)),
        Requirement("mark-b", "open", True, x_axis=(2, 0), y_axis=(0, 2), anchor_window=(33, 38, 67, 47)),
    ), template=area_template(*tips))


def _svg(width: Decimal, height: Decimal, down: Decimal) -> bytes:
    xmin = 50 - width / 2
    # At x=50, V edge y=44. On the bottom flap U center y=140-Vy.
    ymin = 96 - down - height / 2
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="160mm" height="186mm" viewBox="-30 -74 160 186">
  <g id="mark-a">
    <rect x="57.5" y="-12.5" width="1" height="1" fill="#e53935"/>
    <rect x="55.5" y="-12.5" width="1" height="1" fill="#43a047"/>
    <rect x="57.5" y="-14.5" width="1" height="1" fill="#1e88e5"/>
  </g>
  <g id="mark-b">
    <rect x="{xmin}" y="{ymin}" width="{width}" height="{height}" fill="#8e24aa"/>
    <rect x="{xmin - 2}" y="{ymin}" width="{width}" height="{height}" fill="#00acc1"/>
    <rect x="{xmin}" y="{ymin - 2}" width="{width}" height="{height}" fill="#fb8c00"/>
  </g>
</svg>""".encode()


def literal_svg(fraction: str, width: str, height: str, high_fraction: bool) -> bytes:
    """Construct using unnormalized triangular leg lengths and the literal chart."""
    w, h, q = Decimal(width), Decimal(height), Decimal(fraction)
    with localcontext() as ctx:
        ctx.prec = 24
        # Area = legs' product / 2 = (7/12)*vertical_leg^2 at slope 6/7.
        q = 1 - q if high_fraction else q
        leg = (q * w * h * Decimal(12) / 7).sqrt()
        down = leg - h / 2 - w * 3 / 7
        return _svg(w, h, -down if high_fraction else down)


def _closed_b(verdict):
    return next(o for o in verdict.observations if (o.marker, o.state) == ("mark-b", "closed"))


class TestPaperfoldArea(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit_report()

    def test_triangle_fraction_endpoints_and_outside_for_independent_dimensions(self):
        sizes = (("1", "1"), (".98", ".98"), (".98", "1.02"), ("1.02", ".98"), ("1.02", "1.02"))
        for high in (False, True):
            targets = ("0.779", "0.78", "0.80", "0.82", "0.821") if high else (
                "0.179", "0.18", "0.20", "0.22", "0.221",
            )
            for reverse in (False, True):
                instance = literal_case(high, reverse)
                for w, h in sizes:
                    for i, target in enumerate(targets):
                        with self.subTest(high=high, reverse=reverse, width=w, height=h, fraction=target):
                            verdict = verify(instance, literal_svg(target, w, h, high))
                            observation = _closed_b(verdict)
                            self.assertAlmostEqual(observation.visible_fractions["origin"], float(target), places=11)
                            self.assertEqual(observation.allowed_visible_fraction, (0.78, 0.82) if high else (0.18, 0.22))
                            self.assertEqual(observation.visibility_roles, ("origin",))
                            self.assertEqual(verdict.passed, 0 < i < 4)
                            self.assertEqual(verdict.codes, () if 0 < i < 4 else ("wrong_visibility_fraction",))
                            self.assertTrue(verdict.checks["visibility_open_correct"])

    def test_centering_and_linear_displacement_miss_both_bands(self):
        for high in (False, True):
            case = literal_case(high)
            center = verify(case, _svg(Decimal(1), Decimal(1), Decimal(0)))
            self.assertAlmostEqual(_closed_b(center).visible_fractions["origin"], 0.5)
            self.assertEqual(center.codes, ("wrong_visibility_fraction",))
            for w, h in ((Decimal(".98"), Decimal("1.02")), (Decimal("1.02"), Decimal(".98"))):
                with self.subTest(high=high, width=w, height=h):
                    down = h * Decimal(".3") * (1 if high else -1)
                    verdict = verify(case, _svg(w, h, down))
                    k = Decimal(6) * w / (7 * h)
                    expected = (1 + k - Decimal(".6")) ** 2 / (8 * k)
                    fraction = _closed_b(verdict).visible_fractions["origin"]
                    self.assertAlmostEqual(fraction, float(1 - expected if high else expected), places=11)
                    self.assertEqual(verdict.codes, ("wrong_visibility_fraction",))
                    self.assertTrue(verdict.checks["visibility_open_correct"])

    def test_pair_changes_fraction_only_and_swap_fails_only_closed_visibility(self):
        row = audit_pair(0)
        self.assertTrue(row["matched_except_target_fraction"])
        self.assertEqual(row["target_bands"], [[0.18, 0.22], [0.78, 0.82]])
        self.assertEqual(row["reference_passed"], [True, True])
        self.assertEqual(row["cross_rejected_only_closed_visibility"], [True, True])
        self.assertEqual(row["center_shortcut_passed"], [False, False])
        self.assertEqual(row["linear_shortcut_passed"], [False, False])
        self.assertAlmostEqual(row["reference_visible_fractions"][0], 0.2)
        self.assertAlmostEqual(row["reference_visible_fractions"][1], 0.8)
        for seed in (True, -2, 1, 2**63):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                audit_pair(seed)

    def test_wire_round_trips_both_fractions_and_protects_private_template_parameters(self):
        for seed, target in enumerate(([0.18, 0.22], [0.78, 0.82])):
            instance = make_instance(AREA_TASK, seed)
            data = instance_json(instance)
            files = public_files(instance)
            private = json.loads(data)
            public = json.loads(files["task.json"])
            self.assertEqual((public["schema_version"], public["task"]), (5, AREA_TASK))
            self.assertEqual(load_instance(data), instance)
            self.assertEqual(public_files(load_instance(data)), files)
            self.assertIn("top_tip_depths", private)
            self.assertNotIn("top_tip_depths", public)
            self.assertNotIn("seed", public)
            self.assertEqual(private["requirements"][2]["origin_visible_fraction_range"], target)
            self.assertTrue(verify(instance, solve(files["task.json"])).passed)

    def test_all_public_and_offline_controls(self):
        self.assertTrue(self.report["passed"])
        self.assertTrue(set(PUBLIC_PAIRS).isdisjoint(OFFLINE_PAIRS))
        for partition, n in (("public", 5), ("offline", 100)):
            report = self.report[partition]
            self.assertEqual(report["pairs"], n)
            self.assertEqual(report["proven_pairs"], n)
            self.assertEqual(report["cases"], 2 * n)
            self.assertEqual(report["reference_passed"], 2 * n)
            self.assertEqual(report["cross_rejected_only_closed_visibility"], 2 * n)
            self.assertEqual(report["center_shortcut_passed"], 0)
            self.assertEqual(report["linear_shortcut_passed"], 0)
            self.assertEqual(report["tuned_fixed_offset_passed"],
                             sum(sum(row["tuned_fixed_offset_passed"]) for row in report["items"]))
            self.assertTrue(all(len(row["tuned_fixed_offset_visible_fractions"]) == 2 for row in report["items"]))
            self.assertGreater(report["minimum_linear_low_fraction_over_all_dimensions"], 0.22)
            self.assertEqual(set(report["directions"]), {"ascending", "descending"})

    def test_cli_report_is_reproducible_and_not_overwritten(self):
        cli = [sys.executable, "-m", "spatial_harness_bench.paperfold.area_audit"]
        with TemporaryDirectory() as directory:
            out = Path(directory) / "report.json"
            subprocess.run([*cli, "--output", str(out)], cwd=ROOT, timeout=30, check=True)
            original = out.read_bytes()
            self.assertEqual(json.loads(original), json.loads(json.dumps(self.report)))
            existing = subprocess.run([*cli, "--output", str(out)], cwd=ROOT, timeout=30, capture_output=True, check=False)
            self.assertEqual(existing.returncode, 2)
            self.assertEqual(out.read_bytes(), original)
