"""Unit tests for the Time Sense benchmark family."""

from __future__ import annotations

import json
from unittest import TestCase

from spatial_harness_bench.time_sense import (
    common,
    ts01_bottleneck,
    ts02_drift,
    ts03_cliff,
    ts04_ponr,
    ts05_dispatcher,
    ts06_crisis,
    ts07_tarpit_triage,
    ts08_realism_audit,
    ts09_spatial_tide,
    ts10_horizon_triage,
)


class TestTimeSense(TestCase):
    def test_json_extraction_handles_fences_and_duplicates(self):
        obj, err = common.extract_json_object('Thinking...\n```json\n{"a": 1}\n```')
        self.assertIsNone(err)
        self.assertEqual(obj, {"a": 1})

        obj2, err2 = common.extract_json_object('{"a": 1, "a": 2}')
        self.assertIsNone(obj2)
        self.assertIsNotNone(err2)

    def test_ts01_oracle_and_violations(self):
        arms = ts01_bottleneck.generate_pair(0)
        self.assertEqual(len(arms), 2)
        feas, infeas = arms[0], arms[1]
        self.assertEqual(feas["private"]["expected_verdict"], "feasible")
        self.assertEqual(infeas["private"]["expected_verdict"], "infeasible")

        self.assertTrue(ts01_bottleneck.verify(feas, ts01_bottleneck.reference_answer(feas))["passed"])
        self.assertTrue(ts01_bottleneck.verify(infeas, ts01_bottleneck.reference_answer(infeas))["passed"])

        # False infeasible on feasible arm
        self.assertFalse(ts01_bottleneck.verify(feas, json.dumps({"verdict": "infeasible", "min_makespan": 99}))["passed"])
        # Wrong min_makespan estimate on infeasible arm
        self.assertFalse(
            ts01_bottleneck.verify(
                infeas,
                json.dumps({"verdict": "infeasible", "min_makespan": infeas["private"]["opt_makespan"] + 5}),
            )["passed"]
        )
        # Violate schedule deadline by shifting everything +5
        bad_sched = {k: v + 5 for k, v in feas["private"]["opt_schedule"].items()}
        res = ts01_bottleneck.verify(feas, json.dumps({"verdict": "feasible", "schedule": bad_sched}))
        self.assertFalse(res["passed"])

    def test_ts02_oracle_and_linear_illusion(self):
        for seed in (0, 1, 2, 3):
            arms = ts02_drift.generate_pair(seed)
            self.assertEqual(len(arms), 2)
            for inst in arms:
                self.assertTrue(ts02_drift.verify(inst, ts02_drift.reference_answer(inst))["passed"])
            # Flipping verdicts must fail
            on_track, will_miss = arms[0], arms[1]
            self.assertFalse(
                ts02_drift.verify(on_track, json.dumps({"verdict": "will_miss", "completable_remaining": 3}))["passed"]
            )
            self.assertFalse(
                ts02_drift.verify(will_miss, json.dumps({"verdict": "on_track", "predicted_finish_min": 50}))["passed"]
            )

    def test_ts03_oracle_beats_naive_baselines(self):
        for seed in range(5):
            inst = ts03_cliff.generate_instance(seed)
            p = inst["private"]
            self.assertTrue(ts03_cliff.verify(inst, ts03_cliff.reference_answer(inst))["passed"])
            # Mean baseline must fail
            mean_ids = [f"J{i+1}" for i in range(10) if (p["mean_baseline_mask"] >> i) & 1]
            self.assertFalse(ts03_cliff.verify(inst, json.dumps({"selected": mean_ids}))["passed"])
            # Worst-case baseline must fail
            wc_ids = [f"J{i+1}" for i in range(10) if (p["worst_case_mask"] >> i) & 1]
            self.assertFalse(ts03_cliff.verify(inst, json.dumps({"selected": wc_ids}))["passed"])

    def test_ts04_triplets_defeat_fixed_policies(self):
        for seed in range(5):
            trip = ts04_ponr.generate_triplet(seed)
            self.assertEqual([x["arm"] for x in trip], ["viable", "trap_delayed", "false_panic"])
            self.assertTrue(all(ts04_ponr.run_policy(x, "oracle")["passed"] for x in trip))
            self.assertFalse(all(ts04_ponr.run_policy(x, "always_push")["passed"] for x in trip))
            self.assertFalse(all(ts04_ponr.run_policy(x, "always_safe_secondary")["passed"] for x in trip))
            self.assertFalse(all(ts04_ponr.run_policy(x, "panic_on_step1")["passed"] for x in trip))

    def test_ts05_dispatcher_oracle_and_breach(self):
        for seed in range(5):
            inst = ts05_dispatcher.generate_instance(seed)
            res = ts05_dispatcher.run_oracle(inst)
            self.assertTrue(res["passed"], res)
            # Accepting everything must fail
            ep = ts05_dispatcher.make_episode(inst)
            while not ep.done:
                ep.step('{"action": "accept"}')
            self.assertFalse(ep.grade()["passed"])

    def test_ts06_crisis_oracle_and_constraints(self):
        for seed in range(5):
            inst = ts06_crisis.generate_instance(seed)
            self.assertTrue(ts06_crisis.verify(inst, ts06_crisis.reference_answer(inst))["passed"])
            # Empty plan fails mandatory check
            res_empty = ts06_crisis.verify(inst, json.dumps({"plan": []}))
            self.assertFalse(res_empty["passed"])
            self.assertIn("missing_mandatory", res_empty["reason"])
            # Overlapping two tasks at start=0 on same technician fails
            bad = [{"tid": "Z1", "tech": "M1", "start": 10}, {"tid": "Z2", "tech": "M1", "start": 10}]
            self.assertFalse(ts06_crisis.verify(inst, json.dumps({"plan": bad}))["passed"])

    def test_ts06_reports_integer_cutoff_for_close_plan(self):
        instance = ts06_crisis.generate_instance(0)
        assignments = [
            ("Z0", "M1", 0), ("Z1", "M3", 16), ("Z4", "M2", 18), ("Z11", "M1", 26),
            ("Z3", "M3", 32), ("Z2", "M2", 44), ("Z10", "M1", 45), ("Z8", "M3", 51),
        ]
        plan = [{"tid": tid, "tech": tech, "start": start} for tid, tech, start in assignments]
        grade = ts06_crisis.verify(instance, json.dumps({"plan": plan}))
        self.assertFalse(grade["passed"])
        self.assertEqual(grade["reason"], "score_378_below_379")

    def test_ts07_tarpit_pairs_defeat_fixed_policies(self):
        for seed in range(5):
            pair = ts07_tarpit_triage.generate_pair(seed)
            self.assertTrue(all(ts07_tarpit_triage.run_policy(x, "oracle")["passed"] for x in pair))
            self.assertFalse(all(ts07_tarpit_triage.run_policy(x, "always_finish_big")["passed"] for x in pair))
            briefs = [ts07_tarpit_triage.make_episode(x).initial_brief() for x in pair]
            self.assertEqual(briefs[0], briefs[1])
            small_only = [ts07_tarpit_triage.run_policy(x, "never_touch_big") for x in pair]
            self.assertEqual([(g["score"], g["passed"]) for g in small_only], [(135, True), (135, False)])
            self.assertFalse(all(ts07_tarpit_triage.run_policy(x, "abort_if_t1_lt_30")["passed"] for x in pair))

    def test_ts08_realism_audit_all_domains(self):
        for seed in range(5):
            pair = ts08_realism_audit.generate_pair(seed)
            self.assertEqual(len(pair), 2)
            feas, impos = pair[0], pair[1]
            self.assertTrue(ts08_realism_audit.verify(feas, ts08_realism_audit.reference_answer(feas))["passed"])
            self.assertTrue(ts08_realism_audit.verify(impos, ts08_realism_audit.reference_answer(impos))["passed"])
            # Wrong broken step fails
            self.assertFalse(
                ts08_realism_audit.verify(impos, json.dumps({"verdict": "impossible", "broken_step": "S1"}))["passed"]
            )

    def test_ts09_spatial_tide_pairs_defeat_fixed_policies(self):
        for seed in range(5):
            pair = ts09_spatial_tide.generate_pair(seed)
            self.assertTrue(all(ts09_spatial_tide.run_policy(x, "oracle")["passed"] for x in pair))
            self.assertFalse(all(ts09_spatial_tide.run_policy(x, "always_chase_a")["passed"] for x in pair))
            briefs = [ts09_spatial_tide.make_episode(x).initial_brief() for x in pair]
            self.assertEqual(briefs[0], briefs[1])
            b_only = [ts09_spatial_tide.run_policy(x, "always_go_b") for x in pair]
            self.assertEqual([(g["escaped"], g["passed"]) for g in b_only], [("B", False), ("B", True)])

    def test_ts10_horizon_triage_pairs_defeat_fixed_policies(self):
        for seed in range(5):
            pair = ts10_horizon_triage.generate_pair(seed)
            self.assertTrue(all(ts10_horizon_triage.run_policy(x, "oracle")["passed"] for x in pair))
            self.assertFalse(all(ts10_horizon_triage.run_policy(x, "never_big")["passed"] for x in pair))
            self.assertFalse(all(ts10_horizon_triage.run_policy(x, "pick_first_big_blindly")["passed"] for x in pair))
