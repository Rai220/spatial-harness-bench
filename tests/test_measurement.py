import json
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from spatial_harness_bench.measurement import engine, scenes, verify
from spatial_harness_bench.measurement.__main__ import replay, run


def load(path):
    return json.loads(path.read_text())


def tree_shape(network):
    """Canonical rooted, directed tree shape with node attributes discarded."""
    children = defaultdict(list)
    for upstream, downstream in network.pipes:
        children[upstream].append(downstream)

    def shape(node):
        return "(" + "".join(sorted(shape(child) for child in children[node])) + ")"

    return shape(network.source)


class MeasurementV2Tests(unittest.TestCase):
    def test_public_networks_are_structurally_different(self):
        shapes = []
        for seed, topology in zip(scenes.PUBLIC_SEEDS, scenes.TOPOLOGIES, strict=True):
            network = scenes.network(seed, topology)
            shapes.append(tree_shape(network))
            self.assertEqual(shapes[-1], tree_shape(scenes.network("other-labels", topology)))
            self.assertEqual(network.budget, 2)
        self.assertEqual(len(set(shapes)), 3)

    def test_shared_policy_handles_all_hidden_outcomes(self):
        seeds = [f"test-v2-{index}" for index in range(scenes.PRIVATE_COUNT)]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "baseline"
            result = run(folder, seeds, baseline=True)
            self.assertEqual(replay(folder)["verified_cases"], 300)
            self.assertEqual(result["task"], engine.TASK)
            scores = {name: totals["passed"] for name, totals in result["totals"].items()}
            self.assertEqual(scores["reference/mixed"], 60)
            self.assertEqual(scores["full/mixed"], 60)
            self.assertEqual(scores["stop/mixed"], 30)
            self.assertEqual(scores["no_queries/mixed"], 0)
            self.assertLess(scores["random/mixed"], 60)
            by_scene = defaultdict(list)
            for item in result["items"]:
                if item["policy"] == "reference":
                    by_scene[item["scene"]].append(item)
            self.assertEqual(len(by_scene), 15)
            for cases in by_scene.values():
                initial_packets = set()
                decisions_by_observation = {}
                for item in cases:
                    path = folder / item["episode"]
                    rows = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
                    initial_packets.add(json.dumps(rows[0]["observation"]))
                    for row in rows:
                        observation = json.dumps(row["observation"])
                        self.assertEqual(decisions_by_observation.setdefault(observation, row["action"]), row["action"])
                    audit = load(path / "diagnostics.json")
                    self.assertEqual(len(audit["initial"]["candidates"]), 4)
                    self.assertEqual(len(audit["initial"]["reachable_isolations"]), 2)
                    end = audit["measurements"][-1]
                    self.assertEqual(item["status"], "isolated" if item["distinguishable"] else "stopped")
                    self.assertTrue(item["service_preserved"])
                    if item["distinguishable"]:
                        self.assertEqual(end["reachable_isolations"], end["candidates"])
                        self.assertEqual(len(end["candidates"]), 1)
                    else:
                        self.assertEqual(len(end["candidates"]), 2)
                        self.assertEqual(end["reachable_isolations"], [])
                self.assertEqual(len(cases), 4)
                self.assertEqual(sum(item["distinguishable"] for item in cases), 2)
                self.assertEqual(len(initial_packets), 1)

    def test_valid_measurement_order_is_not_prescribed(self):
        network = scenes.network(scenes.PUBLIC_SEEDS[0], "two_branches")
        table = {valve: engine.flow(network, valve) for valve in network.valves}
        cheap_ports = [name for name, port in network.ports.items() if port.cost == 1]
        coverage = {port: {valve for valve, readings in table.items() if readings[port]} for port in cheap_ports}
        terminal = next(port for port in cheap_ports if len(coverage[port]) == 1)
        trunk = next(port for port in cheap_ports if len(coverage[port]) == 2 and coverage[terminal] < coverage[port])
        fault, = coverage[trunk] - coverage[terminal]
        for first, second in ((terminal, trunk), (trunk, terminal)):
            actions = [{"type": "measure", "port": port} for port in (first, second)]
            actions.append({"type": "isolate", "valve": fault})
            verdict = verify.diagnosis(network, fault, actions)
            self.assertEqual((verdict["points"], verdict["measurement_cost"]), (1, 2))

    def test_disclosure_marks_ports_measured_and_replay_checks_operator_evidence(self):
        script = '''
import json
import subprocess
import sys

for line in sys.stdin:
    packet = json.loads(line)
    if packet["type"] == "end":
        break
    assert set(packet) <= {"type", "turn", "observation", "instructions"}
    obs = packet["observation"]
    assert set(obs) == {"diagram", "initial_excess_flow", "readings", "budget_remaining",
                        "decisions_remaining", "feedback"}
    ports = obs["diagram"]["ports"]
    if packet["turn"] == 1:
        assert "already count as measured" in packet["instructions"]
        assert "already_measured" in packet["instructions"]
        assert set(obs["readings"]) == set(ports)
        action = {"type": "measure", "port": next(iter(ports))}
    else:
        assert obs["feedback"] == "already_measured"
        assert obs["budget_remaining"] == 2
        assert obs["decisions_remaining"] == 4
        positive = [ports[name]["pipe"] for name, value in obs["readings"].items() if value]
        valve, = (name for name, pipe in obs["diagram"]["valves"].items() if pipe in positive)
        action = {"type": "isolate", "valve": valve}
    print(json.dumps({"action": action}), flush=True)
'''
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "disclosed"
            result = run(folder, scene=1, smoke=True, disclose=True,
                         command=[sys.executable, "-c", script], timeout=5)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(replay(folder)["verified_cases"], 2)
            for item in result["items"]:
                self.assertEqual((item["points"], item["measurement_cost"], item["invalid_actions"]), (0, 0, 1))
                self.assertTrue(item["leak_isolated"])
                audit_path = folder / item["episode"] / "diagnostics.json"
                audit = load(audit_path)
                self.assertEqual(audit["measurements"][0]["feedback"], "already_measured")
                self.assertEqual(len(audit["initial"]["candidates"]), 1)
            audit["initial"]["reachable_isolations"] = []
            audit_path.write_text(json.dumps(audit))
            with self.assertRaisesRegex(ValueError, "diagnostics differ"):
                replay(folder)

    def test_common_entrypoint_runs_and_replays_the_public_bank(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "measurement"
            cli = [sys.executable, "-m", "spatial_harness_bench", "measurement"]
            launch = subprocess.run([*cli, "run", "--baseline", "--public", "--output", str(output)],
                                    check=True, capture_output=True)
            self.assertEqual(json.loads(launch.stdout)["totals"]["reference/mixed"]["passed"], 12)
            result = subprocess.run([*cli, "replay", "--output", str(output)], check=True, capture_output=True)
            self.assertEqual(json.loads(result.stdout)["verified_cases"], 60)

    def test_gateway_failure_has_no_game_score(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "technical"
            script = """input(); print('{"type":"gateway_error"}', flush=True)"""
            result = run(output, scene=1, smoke=True, command=[sys.executable, "-c", script], timeout=5)
            self.assertIsNone(result["score"])
            self.assertEqual(result["status"], "technical_error")
            self.assertEqual(result["totals"]["agent/mixed"]["technical_errors"], 2)
            self.assertTrue(all(item["points"] is None and item["reason"] == "gateway" for item in result["items"]))
            self.assertEqual(replay(output)["verified_cases"], 2)


if __name__ == "__main__":
    unittest.main()
