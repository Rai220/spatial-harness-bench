"""Run or replay the paid-measurement pilot."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from random import Random
import secrets
import sys

from ..jsonl import _write_private
from . import engine, scenes, verify
from .runner import play

POLICIES = ("reference", "full", "random", "no_queries", "stop")


def _policy(network, name, seed):
    rng = Random(f"random-meter/v2/{seed}")

    def decide(packet):
        obs = packet["observation"]
        readings, budget = obs["readings"], obs["budget_remaining"]
        if name in ("reference", "full"):
            return engine.exact_action(network, readings, budget, obs["decisions_remaining"])
        if name == "stop":
            return {"type": "stop"}
        return engine.weak_action(network, readings, budget, name, rng)

    return decide


def _faults(seed, network, smoke):
    faults = list(network.valves)
    Random(f"case-order/v2/{seed}").shuffle(faults)
    if not smoke:
        return faults
    initial = engine.Diagnosis.start(network, faults[0]).observe()
    reachable = verify._evidence(network, verify._signatures(network), initial)["reachable_isolations"]
    selected = {next(fault for fault in faults if fault in reachable),
                next(fault for fault in faults if fault not in reachable)}
    return [fault for fault in faults if fault in selected]


def _row(network, case, trace):
    result = verify.diagnosis(network, case["fault"], [step["action"] for step in trace],
                              disclosure=case["disclosure"])
    issue = case["adapter_issue"]
    if issue == "response_limit":
        result.update(status="response_limit", points=0, reason=issue)
    elif issue is not None:
        result.update(status="technical_error", points=None, reason=issue)
    identity = {key: case[key] for key in ("scene", "policy", "variant", "episode")}
    return {"task": engine.TASK, **identity, **result}


def _totals(items):
    counts = defaultdict(lambda: {"passed": 0, "scored": 0, "technical_errors": 0})
    for item in items:
        count = counts[f"{item['policy']}/{item['variant']}"]
        if item["points"] is None:
            count["technical_errors"] += 1
        else:
            count["passed"] += item["points"]
            count["scored"] += 1
    return dict(counts)


def run(output, private_seeds=(), *, scene=None, baseline=False, smoke=False, disclose=False, command=None, timeout=120):
    entries = [{"label": f"scene-{index + 1:02}", "split": "development" if index < 3 else "held_out",
                "seed": seed, "topology": scenes.TOPOLOGIES[index % len(scenes.TOPOLOGIES)]}
               for index, seed in enumerate((*scenes.PUBLIC_SEEDS, *private_seeds))]
    if scene is not None:
        entries = [entries[scene - 1]]
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    if private_seeds:
        _write_private(output / "seeds.json", {"private_seeds": private_seeds})
    cases, items = [], []
    for entry in entries:
        label, seed = entry["label"], entry["seed"]
        network = scenes.network(seed, entry["topology"])
        index = 0
        for fault in _faults(seed, network, smoke):
            for name in POLICIES if baseline else ("agent",):
                index += 1
                episode = f"{label}/case-{index:02}"
                disclosure = name == "full" or disclose
                state = engine.Diagnosis.start(network, fault, disclosure=disclosure)
                policy = _policy(network, name, seed) if baseline else None
                _, trace, issue = play(state, output / episode, engine.INSTRUCTIONS, policy=policy,
                                       command=command, timeout=timeout)
                case = {"scene": label, "policy": name, "variant": "mixed", "fault": fault,
                        "disclosure": disclosure, "episode": episode, "adapter_issue": issue}
                _write_private(output / episode / "diagnostics.json",
                               verify.diagnostics(network, fault, disclosure, trace))
                cases.append(case)
                items.append(_row(network, case, trace))
    _write_private(output / "replay.json", {"task": engine.TASK, "scenes": entries, "cases": cases})
    failed = any(item["points"] is None for item in items)
    summary = {"task": engine.TASK, "status": "technical_error" if failed else "complete",
               "totals": _totals(items), "items": items}
    if not baseline:
        summary.update(score=None if failed else sum(item["points"] for item in items), max_score=len(items))
    _write_private(output / "result.json", summary)
    return summary


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(folder):
    manifest = _read_json(folder / "replay.json")
    if manifest["task"] != engine.TASK:
        raise ValueError("unknown measurement replay version")
    expected = _read_json(folder / "result.json")
    networks = {entry["label"]: scenes.network(entry["seed"], entry["topology"]) for entry in manifest["scenes"]}
    items = []
    for case in manifest["cases"]:
        network = networks[case["scene"]]
        episode = folder / case["episode"]
        trace = [json.loads(line) for line in (episode / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
        diagnostics = verify.diagnostics(network, case["fault"], case["disclosure"], trace)
        if diagnostics != _read_json(episode / "diagnostics.json"):
            raise ValueError("measurement diagnostics differ from replay")
        items.append(_row(network, case, trace))
    totals = _totals(items)
    if expected["items"] != items or expected["totals"] != totals:
        raise ValueError("measurement scores differ from replay")
    return {"task": engine.TASK, "verified_cases": len(items), "totals": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    launch = commands.add_parser("run", help="run baselines or a JSONL adapter")
    launch.add_argument("--output", required=True, type=Path, help="new private output directory")
    launch.add_argument("--baseline", action="store_true", help="run the exact reference and four controls")
    launch.add_argument("--scene", type=int, choices=range(1, 16))
    sample = launch.add_mutually_exclusive_group()
    sample.add_argument("--public", action="store_true", help="use only the three development scenes")
    sample.add_argument("--smoke", action="store_true", help="one fault per outcome on each public scene")
    sample.add_argument("--seed-file", type=Path, help="private seeds.json from an earlier run")
    launch.add_argument("--disclose", action="store_true", help="start with all readings revealed")
    launch.add_argument("--timeout", type=float, default=120, help="per-decision adapter timeout")
    check = commands.add_parser("replay", help="verify recorded decisions and diagnostics")
    check.add_argument("--output", required=True, type=Path, help="existing private output directory")

    argv = sys.argv[1:]
    separator = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:separator])
    command = argv[separator + 1:]
    if args.operation == "replay":
        if separator < len(argv):
            check.error("replay takes no adapter command")
        try:
            print(json.dumps(replay(args.output)))
        except (OSError, KeyError, ValueError) as exc:
            check.exit(1, f"Could not replay measurement run ({type(exc).__name__}).\n")
        return 0
    if args.baseline == bool(command):
        launch.error("provide --baseline or an adapter command after --")
    if args.baseline and (args.smoke or args.disclose):
        launch.error("the baseline already covers all causes and the disclosure control")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        launch.error("timeout must be positive and finite")
    seeds = []
    if args.seed_file:
        try:
            seeds = _read_json(args.seed_file)["private_seeds"]
            if (not isinstance(seeds, list) or len(seeds) != scenes.PRIVATE_COUNT
                    or any(not isinstance(seed, str) or not seed for seed in seeds)
                    or len(set(seeds) | set(scenes.PUBLIC_SEEDS)) != scenes.PRIVATE_COUNT + len(scenes.PUBLIC_SEEDS)):
                raise ValueError
        except (OSError, KeyError, TypeError, ValueError):
            launch.error("seed file must contain twelve distinct private seeds")
    elif args.baseline and not args.public:
        seeds = [secrets.token_hex(16) for _ in range(scenes.PRIVATE_COUNT)]
    if args.scene and args.scene > len(scenes.PUBLIC_SEEDS) and not seeds:
        launch.error("held-out scenes require private seeds")
    scene = args.scene
    if scene is None and not (args.baseline or args.public or args.smoke or seeds):
        scene = 1
    try:
        result = run(args.output.resolve(), seeds, scene=scene, baseline=args.baseline, smoke=args.smoke,
                     disclose=args.disclose, command=command, timeout=args.timeout)
    except OSError as exc:
        launch.exit(1, f"Could not write measurement run ({type(exc).__name__}).\n")
    print(json.dumps({key: value for key, value in result.items() if key != "items"}))
    return int(result["status"] == "technical_error")


if __name__ == "__main__":
    sys.exit(main())
