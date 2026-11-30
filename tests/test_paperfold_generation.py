"""Generator determinism, hand-fixture baselines, and offline V0 coverage."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from spatial_harness_bench.paperfold.baselines import (
    FIXED_ROLES, closed_requirements, counterexample, fixed_roles_visible_targets_only, open_position_counterexample,
)
from spatial_harness_bench.paperfold.coverage import coverage_report, load_fixture_instances
from spatial_harness_bench.paperfold.reference import solve
from spatial_harness_bench.paperfold.task import (
    OFFLINE_SEEDS, PUBLIC_SEEDS, instance_json, load_instance, make_instance, public_files,
)
from spatial_harness_bench.paperfold.verifier import verify


ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "paperfold"


def manual_instances():
    """Read literal target data independently of the generator's seed recipe."""
    return load_fixture_instances(FIXTURES)


class TestPaperfoldGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manual = manual_instances()
        cls.report = coverage_report(examples=cls.manual)

    def test_public_bundle_matches_private_requirements_without_private_information(self):
        instance = make_instance("pf02", 6)
        public = public_files(instance)
        self.assertEqual(public.keys(), {"template.svg", "task.json", "prompt.txt"})
        spec = json.loads(public["task.json"])
        private_spec = json.loads(instance_json(instance))
        self.assertEqual(spec["requirements"], private_spec["requirements"])
        self.assertEqual(spec["template_version"], private_spec["template_version"])
        self.assertNotIn("seed", spec)
        self.assertNotIn("seed", public["prompt.txt"].decode().lower())
        self.assertNotIn("reference", spec)
        prompt = public["prompt.txt"].decode()
        self.assertIn("No transform attributes", prompt)
        self.assertIn("single composed matrix or nested transforms", prompt)
        self.assertIn("answer.svg", prompt)
        for rule in instance.requirements:
            if rule.visible:
                for point in (rule.anchor, rule.x_axis, rule.y_axis):
                    self.assertIn("(" + ", ".join(f"{v:g}" for v in point) + ")", prompt)
            else:
                self.assertIn(f"{rule.marker} in {rule.state}: hidden", prompt)
        template = ET.fromstring(public["template.svg"])
        ids = {element.attrib["id"] for element in template}
        self.assertEqual(ids, {"base", "bottom", "top", "left", "right",
                               "hinge-bottom", "hinge-top", "hinge-left", "hinge-right"})
        self.assertEqual(tuple(map(int, template.attrib["viewBox"].split())), tuple(spec["answer"]["viewBox"]))

    def test_private_wire_validation(self):
        instance = make_instance("pf02", 6)
        data = instance_json(instance)
        self.assertEqual(load_instance(data), instance)
        self.assertEqual(instance_json(load_instance(data)), data)
        spec = json.loads(data)

        def replace_rule(index, **fields):
            rules = list(spec["requirements"])
            rules[index] = dict(rules[index], **fields)
            return spec | {"requirements": rules}

        for bad in (
            spec | {"schema_version": 99},
            spec | {"schema_version": True},
            spec | {"template_version": "envelope-v2"},
            spec | {"seed": True},
            spec | {"seed": -1},
            spec | {"seed": 2**63},
            spec | {"task": "pf03"},
            spec | {"reference": "privileged-layer.svg"},
            spec | {"requirements": spec["requirements"][:-1]},
            replace_rule(0, anchor=[0, float("nan")]),
            replace_rule(0, anchor=[50, 71]),
            replace_rule(0, x_axis=[True, 0]),
            replace_rule(0, x_axis=[-2, 0], y_axis=[0, 2]),
            replace_rule(1, anchor=[50, 20]),
            replace_rule(1, visible=0),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_instance(json.dumps(bad).encode())
        with self.assertRaises(ValueError):
            load_instance(data.replace(b'"seed": 6', b'"seed": 12, "seed": 6'))
        with self.assertRaises(ValueError):
            load_instance(b"\xff")
        with self.assertRaises(ValueError):
            instance_json(closed_requirements(instance))
        for args in (("PF02", 0), ("pf02", -1), ("pf02", 2**63), ("pf02", 0.0), ("pf02", False)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                make_instance(*args)

    def test_reproducible_in_separate_processes(self):
        code = """
import json
from spatial_harness_bench.paperfold.task import PUBLIC_SEEDS, instance_json, make_instance, public_files
result = {}
for task, seeds in PUBLIC_SEEDS.items():
    for seed in seeds:
        instance = make_instance(task, seed)
        files = public_files(instance) | {'instance.json': instance_json(instance)}
        result[f'{task}:{seed}'] = {k: v.hex() for k, v in files.items()}
print(json.dumps(result, sort_keys=True))
"""
        first, second = (
            subprocess.check_output([sys.executable, "-c", code], cwd=ROOT,
                                    env=os.environ | {"PYTHONHASHSEED": hash_seed}, timeout=10)
            for hash_seed in ("52", "593")
        )
        self.assertEqual(first, second)
        expected = {}
        for task, seeds in PUBLIC_SEEDS.items():
            for seed in seeds:
                instance = make_instance(task, seed)
                files = public_files(instance) | {"instance.json": instance_json(instance)}
                expected[f"{task}:{seed}"] = {k: v.hex() for k, v in files.items()}
        self.assertEqual(json.loads(first), expected)

    def test_offline_coverage_and_public_demos(self):
        series = self.report["tasks"]
        self.assertEqual(len(OFFLINE_SEEDS), 100)
        for task in PUBLIC_SEEDS:
            for name, minimum, count in (("public", 1, 5), ("offline", 5, 100)):
                with self.subTest(task=task, series=name):
                    data = series[task][name]
                    self.assertEqual(data["cases"], count)
                    self.assertEqual(data["analytical_passed"], count)
                    self.assertEqual(data["duplicate_fraction"], 0)
                    self.assertTrue(set(PUBLIC_SEEDS[task]).isdisjoint(OFFLINE_SEEDS))
                    distribution = data["distributions"]
                    markers = ("mark-a",) if task == "pf01" else ("mark-a", "mark-b")
                    for marker in markers:
                        for angle in (0, 90, 180, 270):
                            self.assertGreaterEqual(distribution["target_orientation"][f"{marker}:{angle}"], minimum)
                    if task == "pf01":
                        for panel in ("bottom", "top", "left", "right"):
                            self.assertGreaterEqual(distribution["panel"][f"mark-a:closed:{panel}"], minimum)
                    else:
                        self.assertEqual(distribution["visibility_by_marker"],
                                         {"mark-a:visible->hidden": count, "mark-b:hidden->visible": count})
                        self.assertEqual(distribution["occluders"]["mark-b:closed:top"], count)
                        self.assertEqual(distribution["occluded_area_mm2"]["mark-b:closed:3.000"], count)
                        self.assertEqual(distribution["print_side"]["mark-a:open:back"], count)
                        self.assertEqual(data["counterfactuals"]["open_state"]["found_cases"], count)
                        for case in data["items"]:
                            witness = case["open_state_witness"]
                            self.assertTrue(witness["found"])
                            self.assertTrue(witness["remaining_states_passed"])
                            self.assertEqual(witness["full_codes"], ["wrong_position"])
                            instance = make_instance(task, case["seed"])
                            target_b = instance.requirements[-1].anchor
                            self.assertAlmostEqual(witness["actual_anchor"][0], target_b[0] + 4)
                            self.assertAlmostEqual(witness["actual_anchor"][1], target_b[1])
                    self.assertEqual(data["counterfactuals"]["position"]["found_cases"], count)
                    self.assertEqual(data["counterfactuals"]["orientation"]["found_cases"], count)

    def test_fixed_roles_without_visibility_or_reference(self):
        scores = self.report["generated_baselines"]["pf02"][FIXED_ROLES]
        self.assertEqual(scores, {"public": {"cases": 5, "passed": 5},
                                  "offline": {"cases": 100, "passed": 100},
                                  "total": {"cases": 105, "passed": 105}})
        for partition in self.report["tasks"]["pf02"].values():
            for case in partition["items"]:
                self.assertTrue(case["baselines"][FIXED_ROLES]["passed"])
                self.assertEqual(case["baselines"][FIXED_ROLES]["codes"], [])

        instance = make_instance("pf02", 6)
        public = public_files(instance)["task.json"]
        spec = json.loads(public)
        minimized = {
            "task": "pf02",
            "requirements": [
                {key: req[key] for key in ("visible", "marker", "anchor", "x_axis", "y_axis")}
                for req in spec["requirements"] if req["visible"]
            ] + [{"visible": False}],  # Hidden entries need not even identify a state or marker.
            "answer": {key: spec["answer"][key]
                       for key in ("viewBox", "width", "height", "tile_size_mm", "palettes")},
        }
        with (patch("spatial_harness_bench.paperfold.baselines.placement", side_effect=AssertionError),
              patch("spatial_harness_bench.paperfold.baselines.solve", side_effect=AssertionError),
              patch("spatial_harness_bench.paperfold.baselines.encode_answer", side_effect=AssertionError)):
            actual = fixed_roles_visible_targets_only(json.dumps(minimized).encode())
            self.assertEqual(actual, fixed_roles_visible_targets_only(public))
        self.assertTrue(verify(instance, actual).passed)

    def test_coverage_cli_emits_full_report_using_fixture_data(self):
        raw = subprocess.check_output(
            [sys.executable, "-m", "spatial_harness_bench.paperfold.coverage", "--with-fixtures"],
            cwd=ROOT, timeout=10,
        )
        self.assertEqual(json.loads(raw), json.loads(json.dumps(self.report)))

    def test_strategies_and_constructed_counterexamples_on_handwritten_targets(self):
        baselines = self.report["diagnostic_baselines"]
        constructions = self.report["diagnostic_counterexamples"]
        diagnostics = (
            (baselines, "pf01", "copy_view_coordinates", "wrong_position"),
            (baselines, "pf01", "ignore_print_side", "wrong_side"),
            (constructions, "pf01", "anchor_without_correct_axes", "wrong_orientation"),
            (constructions, "pf02", "occlusion_blind_lower_first", "occluded"),
            (constructions, "pf02", "open_position_counterexample", "wrong_position"),
        )
        for matrix, task, strategy, code in diagnostics:
            with self.subTest(task=task, strategy=strategy):
                case = matrix[task][strategy]
                self.assertFalse(case["passed"])
                self.assertIn(code, case["codes"])
                self.assertTrue(case["checks"]["format_valid"])
                self.assertTrue(case["checks"]["geometry_valid"])
        for task in self.manual:
            self.assertTrue(baselines[task]["analytical"]["passed"])
            self.assertTrue(verify(self.manual[task], solve(self.manual[task])).passed)
            self.assertTrue(baselines[task].keys().isdisjoint(constructions[task]))
        self.assertTrue(baselines["pf02"][FIXED_ROLES]["passed"])
        self.assertEqual(constructions["pf01"]["anchor_without_correct_axes"]["codes"], ["wrong_orientation"])

        instance = self.manual["pf02"]
        result = verify(instance, counterexample(instance, "occlusion_blind_lower_first"))
        a = next(o for o in result.observations if o.marker == "mark-a" and o.state == "closed")
        self.assertEqual(a.panel, "bottom")
        self.assertEqual(a.centers["origin"], (38, 35))
        self.assertEqual(a.occluders, ("top",))
        self.assertEqual(set(a.visible_fractions.values()), {0})

        witness = open_position_counterexample(instance)
        self.assertTrue(verify(closed_requirements(instance), witness).passed)
        result = verify(instance, witness)
        self.assertEqual(result.codes, ("wrong_position",))
        b = next(o for o in result.observations if o.marker == "mark-b" and o.state == "open")
        self.assertEqual(b.centers["origin"], (66, 35))
        self.assertEqual(set(b.visible_fractions.values()), {1})


if __name__ == "__main__":
    unittest.main()
