"""Independent oriented-edge fixtures, compatibility of the new wire format, and audit gates."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from spatial_harness_bench.paperfold.edge_audit import OFFLINE_BLOCKS, PUBLIC_BLOCKS, audit_block, audit_report, solve
from spatial_harness_bench.paperfold.geometry import validate_template
from spatial_harness_bench.paperfold.model import EDGE_TASK, Instance, Requirement
from spatial_harness_bench.paperfold.task import instance_json, load_instance, make_instance, public_files
from spatial_harness_bench.paperfold.template import edge_template
from spatial_harness_bench.paperfold.verifier import verify

ROOT = Path(__file__).resolve().parent.parent

# A's origin is U=(58,-12) => V=(42,12) on the top. B's origin on the
# bottom is U=(36,99.8) => V=(64,40.2). For top depths 15 and 51 at V_x=15
# and 85, the V edge at x=64 has y=15 + 49*(36/70) = 40.2.
SLOPE_SVG = b"""<svg xmlns="http://www.w3.org/2000/svg" width="160mm" height="186mm" viewBox="-30 -74 160 186">
  <g id="mark-a">
    <rect x="57.5" y="-12.5" width="1" height="1" fill="#e53935"/>
    <rect x="55.5" y="-12.5" width="1" height="1" fill="#43a047"/>
    <rect x="57.5" y="-14.5" width="1" height="1" fill="#1e88e5"/>
  </g>
  <g id="mark-b">
    <rect x="35.5" y="99.3" width="1" height="1" fill="#8e24aa"/>
    <rect x="33.5" y="99.3" width="1" height="1" fill="#00acc1"/>
    <rect x="35.5" y="97.3" width="1" height="1" fill="#fb8c00"/>
  </g>
</svg>
"""
SHIFTED_SLOPE_SVG = SLOPE_SVG.replace(b'y="99.3"', b'y="99.2"').replace(b'y="97.3"', b'y="97.2"')
CORNER_SLOPE_SVG = SLOPE_SVG.replace(b'y="99.3"', b'y="98.9"').replace(b'y="97.3"', b'y="96.9"')


class TestPaperfoldEdge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit_report()

    def test_literal_slanted_edge_between_full_visibility_thresholds(self):
        for visible, code in ((False, "visible_when_hidden"), (True, "occluded")):
            instance = Instance(EDGE_TASK, int(visible), (
                Requirement("mark-a", "closed", True, (42, 12), (2, 0), (0, 2)),
                Requirement("mark-a", "open", False),
                Requirement("mark-b", "closed", visible),
                Requirement("mark-b", "open", True, x_axis=(2, 0), y_axis=(0, 2), anchor_window=(33, 38, 67, 47)),
            ), template=edge_template(15, 51))
            fixtures = ((SLOPE_SVG, 0.5), (SHIFTED_SLOPE_SVG, 0.6), (CORNER_SLOPE_SVG, 1 - 125 / 1008))
            for svg, expected in fixtures:
                with self.subTest(visible=visible, expected=expected):
                    # A line through a square's center bisects its area.
                    # Moving downward 0.1 in V adds 0.1*1 to the visible
                    # side: the edge still crosses both vertical tile sides.
                    # At V_y=40.6 the obscured corner is a right triangle:
                    # height 5/14 at V_x=64.5, base (5/14)/(18/35)=25/36.
                    result = verify(instance, svg)
                    origin = next(o for o in result.observations if (o.marker, o.state) == ("mark-b", "closed"))
                    self.assertAlmostEqual(origin.visible_fractions["origin"], expected)
                    if svg != CORNER_SLOPE_SVG:
                        self.assertEqual(origin.visible_fractions["x-tip"], 0)
                    self.assertEqual(origin.visible_fractions["y-tip"], 1)
                    self.assertEqual(result.codes, (code,))
                    self.assertEqual({k for k, v in result.checks.items() if v is False},
                                     {"visibility_closed_correct"})

    def test_distinct_slopes_block_transfer_even_with_same_visibility_clause(self):
        report = audit_block(0)
        self.assertTrue(report["same_non_geometry_inputs"])
        self.assertTrue(report["same_fixed_panels"])
        self.assertTrue(report["depth_conflict_premise"])
        self.assertEqual(set(report["slope_transfer_witnesses"]), {"shallow_hidden", "deep_visible"})
        for clash in report["slope_transfer_witnesses"].values():
            self.assertTrue(clash["rejected_only_closed_visibility"])
        self.assertEqual(sum(report["fixed_x_50"]), 4)
        self.assertEqual(sum(report["fixed_x_66"]), 6)
        for start in (True, -8, 1, 2**63):
            with self.subTest(start=start), self.assertRaises(ValueError):
                audit_block(start)

    def test_every_profile_is_a_convex_non_overlapping_sheet(self):
        for mid in (33, 34, 51, 52):
            for half in (18, 19, 20, 21):
                for tips in ((mid - half, mid + half), (mid + half, mid - half)):
                    with self.subTest(tips=tips):
                        validate_template(edge_template(*tips))

    def test_wire_round_trips_geometry_and_does_not_expose_private_depth_fields(self):
        instance = make_instance(EDGE_TASK, 0)
        data = instance_json(instance)
        private = json.loads(data)
        files = public_files(instance)
        public = json.loads(files["task.json"])
        self.assertEqual(load_instance(data), instance)
        self.assertEqual(public_files(load_instance(data)), files)
        self.assertEqual(files, public_files(make_instance(EDGE_TASK, 0)))
        self.assertEqual(public["schema_version"], 3)
        self.assertIn("top_tip_depths", private)
        self.assertNotIn("top_tip_depths", public)
        self.assertNotIn("seed", public)
        self.assertEqual(public["answer"]["viewBox"], [-30, -74, 160, 186])
        self.assertTrue(verify(instance, solve(files["task.json"])).passed)
        for bad in (
            private | {"top_tip_depths": [True, 51]},
            private | {"top_tip_depths": [15.0, 51]},
            private | {"top_tip_depths": [15]},
            private | {"top_tip_depths": [1, 99]},
            private | {"top_tip_depths": [34, 34]},
            private | {"schema_version": 2},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_instance(json.dumps(bad).encode())

    def test_default_audit_proves_all_pairs_and_transfer_blocks(self):
        self.assertTrue(self.report["passed"])
        self.assertTrue(set(PUBLIC_BLOCKS).isdisjoint(OFFLINE_BLOCKS))
        for partition, n in (("public", 5), ("offline", 100)):
            totals = self.report[partition]
            for key in ("blocks", "proven_blocks"):
                self.assertEqual(totals[key], n, key)
            for key in ("cases", "reference_passed", "cross_rejected_only_closed_visibility"):
                self.assertEqual(totals[key], 8 * n, key)
            self.assertEqual(totals["slope_transfers_rejected_only_closed_visibility"], 4 * n)
            self.assertEqual(totals["fixed_x_50_passed"], 4 * n)
            self.assertEqual(totals["fixed_x_66_passed"], 6 * n)
            self.assertEqual(totals["deterministic_layout_blind_pass_upper_bound"], 6 * n)
            self.assertEqual(len(totals["tip_depth_counts_by_layout"]), 4)
            for marker in ("a", "b"):
                histogram = totals[f"{marker}_x_axis_orientation_counts"]
                self.assertEqual(len(histogram), 4)
                self.assertEqual(sum(histogram.values()), n)

    def test_audit_cli_writes_reproducible_json_without_overwrite(self):
        cli = [sys.executable, "-m", "spatial_harness_bench.paperfold.edge_audit"]
        with TemporaryDirectory() as directory:
            out = Path(directory) / "report.json"
            subprocess.run([*cli, "--output", str(out)], cwd=ROOT, timeout=30, check=True)
            original = out.read_bytes()
            self.assertEqual(json.loads(original), json.loads(json.dumps(self.report)))
            existing = subprocess.run([*cli, "--output", str(out)], cwd=ROOT, timeout=30, capture_output=True, check=False)
            self.assertEqual(existing.returncode, 2)
            self.assertEqual(out.read_bytes(), original)
