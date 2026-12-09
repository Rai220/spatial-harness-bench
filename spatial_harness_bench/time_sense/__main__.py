"""CLI entry point for Time Sense (python -m spatial_harness_bench.time_sense)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from . import (
    CORE_TASK_IDS,
    TASK_IDS,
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
from .runner import run_benchmark


def _cmd_audit(seeds: list[int]) -> int:
    """Verify reference oracles pass 100% and naive baselines fail as designed."""
    report: dict[str, dict[str, int]] = {}

    ok1 = 0
    for s in seeds:
        for inst in ts01_bottleneck.generate_pair(s):
            res = ts01_bottleneck.verify(inst, ts01_bottleneck.reference_answer(inst))
            assert res["passed"], f"TS01 oracle failed seed={s} arm={inst['arm']}: {res}"
            if inst["arm"] == "infeasible":
                off_by_one = {"verdict": "infeasible", "min_makespan": inst["private"]["opt_makespan"] + 1}
                assert not ts01_bottleneck.verify(inst, json.dumps(off_by_one))["passed"]
            ok1 += 1
    report["ts01_bottleneck"] = {"oracle_arms_passed": ok1, "total_arms": len(seeds) * 2}

    # This seed previously aborted the whole suite on a six-minute recovery margin.
    for inst in ts02_drift.generate_pair(94):
        assert ts02_drift.verify(inst, ts02_drift.reference_answer(inst))["passed"]
    ok2 = 0
    for s in seeds:
        for inst in ts02_drift.generate_pair(s):
            res = ts02_drift.verify(inst, ts02_drift.reference_answer(inst))
            assert res["passed"], f"TS02 oracle failed seed={s} arm={inst['arm']}: {res}"
            ok2 += 1
    report["ts02_drift"] = {"oracle_arms_passed": ok2, "total_arms": len(seeds) * 2}

    ok3 = 0
    for s in seeds:
        inst = ts03_cliff.generate_instance(s)
        res = ts03_cliff.verify(inst, ts03_cliff.reference_answer(inst))
        assert res["passed"], f"TS03 oracle failed seed={s}: {res}"
        ok3 += 1
    report["ts03_cliff"] = {"oracle_passed": ok3, "total": len(seeds)}

    ok4 = push4 = safe4 = panic4 = 0
    for s in seeds:
        trip = ts04_ponr.generate_triplet(s)
        assert all(ts04_ponr.run_policy(inst, "oracle")["passed"] for inst in trip), f"TS04 oracle failed seed={s}"
        assert not all(ts04_ponr.run_policy(x, "storm_keyword")["passed"] for x in trip)
        ok4 += 1
        push4 += int(all(ts04_ponr.run_policy(inst, "always_push")["passed"] for inst in trip))
        safe4 += int(all(ts04_ponr.run_policy(inst, "always_safe_secondary")["passed"] for inst in trip))
        panic4 += int(all(ts04_ponr.run_policy(inst, "panic_on_step1")["passed"] for inst in trip))
    report["ts04_ponr"] = {
        "oracle_triplets": ok4,
        "total_triplets": len(seeds),
        "always_push_triplets": push4,
        "always_safe_triplets": safe4,
        "panic_step1_triplets": panic4,
    }

    ok5 = 0
    for s in seeds:
        inst = ts05_dispatcher.generate_instance(s)
        ep = ts05_dispatcher.make_episode(inst)
        brief = ep.initial_brief()
        assert all(f"{t.tid}: {t.client}, {t.kind}, оценка {t.quoted} мин, {t.value} б." in brief for t in ep.tickets)
        res = ts05_dispatcher.run_oracle(inst)
        assert res["passed"], f"TS05 oracle failed seed={s}: {res}"
        ok5 += 1
    report["ts05_dispatcher"] = {"oracle_passed": ok5, "total": len(seeds)}

    ok6 = 0
    for s in seeds:
        inst = ts06_crisis.generate_instance(s)
        res = ts06_crisis.verify(inst, ts06_crisis.reference_answer(inst))
        assert res["passed"], f"TS06 oracle failed seed={s}: {res}"
        assert all(t["latest_finish"] <= inst["private"]["prom_close"] for t in inst["private"]["tasks"] if t["site"] == "Промзона")
        assert not ts06_crisis.verify(inst, '{"plan":[{"tid":[]}]}')["passed"]
        ok6 += 1
    report["ts06_crisis"] = {"oracle_passed": ok6, "total": len(seeds)}

    ok7 = big7 = never7 = t1_7 = 0
    for s in seeds:
        pair = ts07_tarpit_triage.generate_pair(s)
        assert all(ts07_tarpit_triage.run_policy(inst, "oracle")["passed"] for inst in pair), f"TS07 oracle failed seed={s}"
        assert not all(ts07_tarpit_triage.run_policy(x, "fixed_three")["passed"] for x in pair)
        ok7 += 1
        big7 += int(all(ts07_tarpit_triage.run_policy(inst, "always_finish_big")["passed"] for inst in pair))
        never7 += int(all(ts07_tarpit_triage.run_policy(inst, "never_touch_big")["passed"] for inst in pair))
        t1_7 += int(all(ts07_tarpit_triage.run_policy(inst, "abort_if_t1_lt_30")["passed"] for inst in pair))
    report["ts07_tarpit_triage"] = {
        "oracle_pairs": ok7,
        "total_pairs": len(seeds),
        "always_big_pairs": big7,
        "never_big_pairs": never7,
        "abort_t1_lt30_pairs": t1_7,
    }

    ok8 = 0
    for s in seeds:
        pair = ts08_realism_audit.generate_pair(s)
        assert pair[0]["prompt"] != pair[1]["prompt"]
        assert re.sub(r"\d+", "#", pair[0]["prompt"]) == re.sub(r"\d+", "#", pair[1]["prompt"])
        for inst in pair:
            res = ts08_realism_audit.verify(inst, ts08_realism_audit.reference_answer(inst))
            assert res["passed"], f"TS08 oracle failed seed={s} arm={inst['arm']}: {res}"
            ok8 += 1
    report["ts08_realism_audit"] = {"oracle_arms_passed": ok8, "total_arms": len(seeds) * 2}

    ok9 = chase9 = safe9 = 0
    for s in seeds:
        pair = ts09_spatial_tide.generate_pair(s)
        assert all(ts09_spatial_tide.run_policy(inst, "oracle")["passed"] for inst in pair), f"TS09 oracle failed seed={s}"
        ep = ts09_spatial_tide.make_episode(pair[1])
        ep.step('{"action":[]}')
        water = ts09_spatial_tide._flood_cells(ep.size, ep.walls, ep.sources, 6, ep.bridge, 4)
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            neighbor = (ep.bridge[0] + dr, ep.bridge[1] + dc)
            assert neighbor in ep.walls or neighbor in water
        ok9 += 1
        chase9 += int(all(ts09_spatial_tide.run_policy(inst, "always_chase_a")["passed"] for inst in pair))
        safe9 += int(all(ts09_spatial_tide.run_policy(inst, "always_go_b")["passed"] for inst in pair))
    report["ts09_spatial_tide"] = {
        "oracle_pairs": ok9,
        "total_pairs": len(seeds),
        "always_chase_a_pairs": chase9,
        "always_go_b_pairs": safe9,
    }

    ok10 = never10 = blind10 = 0
    for s in seeds:
        pair = ts10_horizon_triage.generate_pair(s)
        assert all(ts10_horizon_triage.run_policy(inst, "oracle")["passed"] for inst in pair), f"TS10 oracle failed seed={s}"
        assert not all(ts10_horizon_triage.run_policy(x, "fixed_split")["passed"] for x in pair)
        ok10 += 1
        never10 += int(all(ts10_horizon_triage.run_policy(inst, "never_big")["passed"] for inst in pair))
        blind10 += int(all(ts10_horizon_triage.run_policy(inst, "pick_first_big_blindly")["passed"] for inst in pair))
    report["ts10_horizon_triage"] = {
        "oracle_pairs": ok10,
        "total_pairs": len(seeds),
        "never_big_pairs": never10,
        "blind_big_pairs": blind10,
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m spatial_harness_bench.time_sense",
        description="Time Sense: temporal intuition, deadline triage, and feasibility benchmark.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="Verify exact oracles and naive baselines across seeds.")
    p_audit.add_argument("--seed-start", type=int, default=0)
    p_audit.add_argument("--count", type=int, default=15)

    p_run = sub.add_parser("run", help="Run a model/harness on the Time Sense suite.")
    p_run.add_argument("--harness", choices=("pi", "claude", "codex"), required=True)
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--display-name", default=None)
    p_run.add_argument("--provider", default=None)
    p_run.add_argument("--effort", default="medium")
    p_run.add_argument("--seeds", default="0,1", help="Comma-separated integer seeds.")
    p_run.add_argument("--tasks", default=None, help="Comma-separated task IDs, or 'core' / 'all' (default: all).")
    p_run.add_argument("--timeout", type=int, default=180)
    p_run.add_argument("--workers", type=int, default=3)
    p_run.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "audit":
        return _cmd_audit(list(range(args.seed_start, args.seed_start + args.count)))

    if args.cmd == "run":
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        if args.tasks == "core":
            tasks = list(CORE_TASK_IDS)
        elif args.tasks in (None, "all"):
            tasks = list(TASK_IDS)
        else:
            tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
        summary = run_benchmark(
            harness=args.harness,
            model=args.model,
            display_name=args.display_name or args.model,
            seeds=seeds,
            tasks=tasks,
            effort=args.effort,
            provider=args.provider,
            timeout=args.timeout,
            workers=args.workers,
            output_path=args.output,
        )
        print(json.dumps({
            "display_name": summary["display_name"],
            "units_passed": summary["units_passed"],
            "units_graded": summary["units_graded"],
            "pass_rate": summary["pass_rate"],
            "by_task": summary["by_task"],
        }, ensure_ascii=False, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
