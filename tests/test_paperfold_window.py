"""Contract and independent geometry witnesses for the opt-in PF02 windows."""

import json
import subprocess
import sys
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from spatial_harness_bench.paperfold.model import WINDOW_TASK, Instance, Requirement
from spatial_harness_bench.paperfold.task import instance_json, load_instance, make_instance, public_files
from spatial_harness_bench.paperfold.verifier import verify
from spatial_harness_bench.paperfold.window_audit import (
    OFFLINE_PAIRS, PUBLIC_PAIRS, audit_report, candidate_at_height, pose_targets_only,
)

ROOT = Path(__file__).resolve().parent.parent

# Handwritten print chart: A U=(60,-36) -> V=(40,36) on the top;
# B U=(40,103) -> V=(60,37) on the bottom, covered by the top in closed view.
HIDDEN_SVG = b"""<svg xmlns="http://www.w3.org/2000/svg" width="160mm" height="154mm" viewBox="-30 -42 160 154">
  <g id="mark-a">
    <rect x="59.5" y="-36.5" width="1" height="1" fill="#e53935"/>
    <rect x="57.5" y="-36.5" width="1" height="1" fill="#43a047"/>
    <rect x="59.5" y="-38.5" width="1" height="1" fill="#1e88e5"/>
  </g>
  <g id="mark-b">
    <rect x="39.5" y="102.5" width="1" height="1" fill="#8e24aa"/>
    <rect x="37.5" y="102.5" width="1" height="1" fill="#00acc1"/>
    <rect x="39.5" y="100.5" width="1" height="1" fill="#fb8c00"/>
  </g>
</svg>
"""
# B U=(40,93) -> V=(60,47). V=47 is clear of the top's last edge at y=42.
VISIBLE_SVG = HIDDEN_SVG.replace(b'y="102.5"', b'y="92.5"').replace(b'y="100.5"', b'y="90.5"')


def _literal(visible: bool) -> Instance:
    return Instance(WINDOW_TASK, int(visible), (
        Requirement("mark-a", "closed", True, (40, 36), (2, 0), (0, 2)),
        Requirement("mark-a", "open", False),
        Requirement("mark-b", "closed", visible),
        Requirement("mark-b", "open", True, x_axis=(2, 0), y_axis=(0, 2), anchor_window=(54, 34, 66, 50)),
    ))


def _b_in(item, state):
    return next(o for o in item.observations if (o.marker, o.state) == ("mark-b", state))


def _translate_b(svg: bytes, dx: str, dy: str) -> bytes:
    root = ET.fromstring(svg)
    for tile in root[1]:
        tile.set("x", str(Decimal(tile.attrib["x"]) + Decimal(dx)))
        tile.set("y", str(Decimal(tile.attrib["y"]) + Decimal(dy)))
    return ET.tostring(root)


class TestPaperfoldWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit_report()

    def test_literal_pair_rejects_only_closed_visibility_in_both_directions(self):
        for variant, correct, wrong, b_y, fractions, reason in (
            (False, HIDDEN_SVG, VISIBLE_SVG, 37, [0, 0, 0], "visible_when_hidden"),
            (True, VISIBLE_SVG, HIDDEN_SVG, 47, [1, 1, 1], "occluded"),
        ):
            with self.subTest(closed_b_visible=variant):
                case = _literal(variant)
                result = verify(case, correct)
                self.assertTrue(result.passed, result.as_dict())
                self.assertEqual(_b_in(result, "open").centers["origin"], (60, b_y))
                self.assertEqual(list(_b_in(result, "open").visible_fractions.values()), [1, 1, 1])
                self.assertEqual(list(_b_in(result, "closed").visible_fractions.values()), fractions)
                self.assertIsNone(_b_in(result, "closed").position_error)
                self.assertEqual(_b_in(result, "closed").axis_errors, {})
                crossed = verify(case, wrong)
                self.assertEqual(crossed.codes, (reason,))
                self.assertEqual([k for k, val in crossed.checks.items() if val is False], ["visibility_closed_correct"])
                relaxed = replace(case, requirements=case.requirements[:2] + case.requirements[3:])
                self.assertTrue(verify(relaxed, correct).passed)
                self.assertTrue(verify(relaxed, wrong).passed)

    def test_region_boundary_is_inclusive_without_point_tolerance(self):
        # B's center goes from V_x=60 to 54 or 66 while its tips may extend
        # outside the anchor window (they still belong to the printed panel).
        for dx, x in (("6", 54), ("-6", 66)):
            with self.subTest(x=x):
                result = verify(_literal(False), _translate_b(HIDDEN_SVG, dx, "0"))
                self.assertTrue(result.passed, result.as_dict())
                self.assertEqual(_b_in(result, "open").centers["origin"], (x, 37))
        for visible, svg, dy, y in ((False, HIDDEN_SVG, "3", 34), (True, VISIBLE_SVG, "-3", 50)):
            with self.subTest(y=y):
                result = verify(_literal(visible), _translate_b(svg, "0", dy))
                self.assertTrue(result.passed, result.as_dict())
                self.assertEqual(_b_in(result, "open").centers["origin"], (60, y))
        for dx in ("6.001", "-6.001"):
            with self.subTest(dx=dx):
                result = verify(_literal(False), _translate_b(HIDDEN_SVG, dx, "0"))
                self.assertEqual(result.codes, ("wrong_position",))
                self.assertTrue(result.checks["orientation_correct"])
                self.assertTrue(result.checks["visibility_open_correct"])
        for visible, svg, dy in ((False, HIDDEN_SVG, "3.001"), (True, VISIBLE_SVG, "-3.001")):
            with self.subTest(dy=dy):
                result = verify(_literal(visible), _translate_b(svg, "0", dy))
                self.assertEqual(result.codes, ("wrong_position",))
                self.assertTrue(result.checks["orientation_correct"])
                self.assertTrue(result.checks["visibility_open_correct"])

    def test_region_position_does_not_waive_axis_requirement(self):
        result = verify(_literal(False), HIDDEN_SVG.replace(b'x="37.5"', b'x="37.25"'))
        self.assertEqual(result.codes, ("wrong_orientation",))
        self.assertTrue(result.checks["position_correct"])
        self.assertTrue(result.checks["visibility_closed_correct"])

    def test_partially_covered_layer_passes_open_but_fails_both_closed_clauses(self):
        # Moving B's anchor to V_y=42 places its origin tile exactly halfway
        # across the closed top edge, an area result independent of clipping.
        partial = _translate_b(HIDDEN_SVG, "0", "-5")
        for variant, reason in ((False, "visible_when_hidden"), (True, "occluded")):
            with self.subTest(closed_b_visible=variant):
                result = verify(_literal(variant), partial)
                self.assertEqual(result.codes, (reason,))
                self.assertTrue(result.checks["visibility_open_correct"])
                self.assertAlmostEqual(_b_in(result, "closed").visible_fractions["origin"], 0.5)

    def test_generated_pair_public_data_and_determinism(self):
        first = 18
        hidden, visible = (make_instance(WINDOW_TASK, seed) for seed in (first, first + 1))
        left, right = map(public_files, (hidden, visible))
        self.assertEqual(left, public_files(make_instance(WINDOW_TASK, first)))
        self.assertEqual(left["template.svg"], right["template.svg"])
        self.assertNotEqual(left["prompt.txt"], right["prompt.txt"])
        for files, expectation in ((left, False), (right, True)):
            spec = json.loads(files["task.json"])
            self.assertNotIn("seed", spec)
            self.assertNotIn("reference", spec)
            self.assertNotIn("seed", files["prompt.txt"].decode().lower())
            self.assertEqual(spec["schema_version"], 2)
            b_closed = next(r for r in spec["requirements"] if (r["marker"], r["state"]) == ("mark-b", "closed"))
            self.assertEqual(b_closed, {"marker": "mark-b", "state": "closed", "visible": expectation})
        conditioned = [pose_targets_only(bundle["task.json"]) for bundle in (left, right)]
        self.assertEqual(conditioned[0], conditioned[1])
        self.assertEqual(candidate_at_height(conditioned[0], 37), candidate_at_height(conditioned[1], 37))
        common_prompts = [
            [line for line in bundle["prompt.txt"].splitlines() if not line.startswith(b"- mark-b in closed:")]
            for bundle in (left, right)
        ]
        self.assertEqual(common_prompts[0], common_prompts[1])

    def test_private_manifest_rejects_malformed_windows_and_mixed_pose_contracts(self):
        one = make_instance(WINDOW_TASK, 1)
        data = instance_json(one)
        self.assertEqual(load_instance(data), one)
        spec = json.loads(data)
        self.assertEqual(spec["schema_version"], 2)

        def mutate(index, **fields):
            clauses = [rule.copy() for rule in spec["requirements"]]
            clauses[index].update(fields)
            return spec | {"requirements": clauses}

        for bad in (
            spec | {"schema_version": 1},
            mutate(3, anchor_window=[60, 34, 54, 50]),
            mutate(3, anchor_window=[60, 34, 60, 50]),
            mutate(3, anchor_window=[54, 34, 60]),
            mutate(3, anchor_window=[54, 34, 60, 71]),
            mutate(3, anchor_window=[True, 34, 60, 50]),
            mutate(3, anchor_window=[54, 34, float("nan"), 50]),
            mutate(3, anchor_window=[54, 34, float("inf"), 50]),
            mutate(3, anchor=[60, 37]),
            mutate(3, x_axis=[0, 0]),
            mutate(0, anchor_window=[30, 34, 45, 38]),
            mutate(2, anchor=[60, 47], x_axis=[2, 0], y_axis=[0, 2]),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_instance(json.dumps(bad).encode())

    def test_default_audit_proves_every_pair_and_the_pose_only_ceiling(self):
        self.assertTrue(self.report["passed"])
        self.assertTrue(set(PUBLIC_PAIRS).isdisjoint(OFFLINE_PAIRS))
        for partition, count in (("public", 5), ("offline", 100)):
            info = self.report[partition]
            self.assertEqual(info["pairs"], count)
            self.assertEqual(info["proven_pairs"], count)
            self.assertEqual(info["reference_passed"], 2 * count)
            self.assertEqual(info["fixed_height_y37_passed"], count)
            self.assertEqual(info["fixed_height_y47_passed"], count)
            self.assertEqual(info["deterministic_pose_only_pass_upper_bound"], count)
            self.assertEqual(info["unique_pose_only_inputs"], count)
            for marker in ("a", "b"):
                histogram = info[f"{marker}_x_axis_orientation_counts"]
                self.assertEqual(len(histogram), 4)
                self.assertEqual(sum(histogram.values()), count)

    def test_audit_cli_matches_api_report(self):
        rendered = subprocess.check_output(
            [sys.executable, "-m", "spatial_harness_bench.paperfold.window_audit"], cwd=ROOT, timeout=10,
        )
        self.assertEqual(json.loads(rendered), json.loads(json.dumps(self.report)))

    def test_audit_does_not_overwrite_existing_output(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            output.write_bytes(b"keep this file")
            result = subprocess.run(
                [sys.executable, "-m", "spatial_harness_bench.paperfold.window_audit", "--output", str(output)],
                cwd=ROOT, timeout=10, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertEqual(output.read_bytes(), b"keep this file")
