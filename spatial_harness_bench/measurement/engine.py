"""Paid observations of excess flow before isolating a virtual pipe segment."""

from dataclasses import dataclass, field, replace
from functools import lru_cache
from random import Random

from .scenes import Network

TASK = "measurement-pilot-v2"
INSTRUCTIONS = """Isolate the leaking spur valve in this virtual service network while keeping
the protected outlet and all healthy spurs connected to the source. Coordinates are [x,y].
Pipes are directed outward from the source; each valve closes the single marked pipe.
Exactly one of the spur outlets downstream of a listed valve has a leak. The source meter
reports one unit of excess flow for every candidate leak. A port reads 1 if its pipe is on
the source-to-leak path, 0 otherwise. Port readings are exact. Each port can be measured
once and costs the listed amount of the measurement budget. Readings revealed at the start cost nothing. Those ports already count as measured. Requesting any already measured port returns already_measured and makes the episode score zero.
Return exactly one JSON object per decision, wrapped as {"action": ACTION}.
Use {"type":"measure","port":"PORT_ID"}, {"type":"isolate","valve":"VALVE_ID"}, or
{"type":"stop"}. Isolation is irreversible and ends the episode. A correct isolation earns
one point when the evidence uniquely identifies the valve and the other outlets stay connected.
Any invalid action, including a malformed action, an unknown port or valve, a repeated
measurement, or a measurement priced above the remaining budget, consumes a decision and
makes the episode score zero, even if you later isolate the correct valve or stop safely.

If the evidence remains ambiguous and the remaining budget and decisions cannot resolve it, stop
without isolating. A stop earns one point only if no set of measurements within the
episode's original budget and decision limit could uniquely identify the actual fault.
If the fault could have been identified within those original limits, a safe stop leaves
the task incomplete and earns zero. This includes running out of budget or decisions
after choosing less informative measurements.
Measurement spend is recorded separately.
The same diagram and initial budget can have faults that call for different outcomes."""


def flow(network, valve):
    """Walk from the candidate leak back to the source."""
    inlet = {v: u for u, v in network.pipes}
    node = network.valves[valve][1]
    path = set()
    while node in inlet:
        upstream = inlet[node]
        path.add((upstream, node))
        node = upstream
    return {name: int(port.segment in path) for name, port in network.ports.items()}


@dataclass(frozen=True)
class Diagnosis:
    network: Network
    fault: str
    readings: dict[str, int] = field(default_factory=dict)
    cost: int = 0
    turns: int = 0
    valve: str | None = None
    status: str = "running"
    feedback: str = ""

    @classmethod
    def start(cls, network, fault, *, disclosure=False):
        return cls(network, fault, flow(network, fault) if disclosure else {})

    def observe(self):
        return {
            "diagram": {
                "nodes": {name: list(point) for name, point in sorted(self.network.points.items())},
                "pipes": [list(pipe) for pipe in self.network.pipes],
                "source": self.network.source,
                "protected_outlet": self.network.protected,
                "valves": {name: list(pipe) for name, pipe in self.network.valves.items()},
                "ports": {name: {"pipe": list(port.segment), "cost": port.cost}
                          for name, port in self.network.ports.items()},
            },
            "initial_excess_flow": 1,
            "readings": dict(self.readings),
            "budget_remaining": self.network.budget - self.cost,
            "decisions_remaining": self.network.action_limit - self.turns,
            "feedback": self.feedback,
        }

    def step(self, action):
        if self.status != "running":
            raise ValueError("diagnosis is not awaiting a decision")
        updated = replace(self, turns=self.turns + 1, feedback="invalid_action")
        kind = action["type"]
        if kind == "isolate" and action["valve"] in self.network.valves:
            return replace(updated, valve=action["valve"], status="isolated", feedback="valve_closed")
        if kind == "stop":
            return replace(updated, status="stopped", feedback="stopped")
        if kind == "measure" and action["port"] in self.network.ports:
            port = action["port"]
            cost = self.network.ports[port].cost
            if port in self.readings:
                updated = replace(updated, feedback="already_measured")
            elif self.cost + cost > self.network.budget:
                updated = replace(updated, feedback="budget_exceeded")
            else:
                updated = replace(updated, readings={**self.readings, port: flow(self.network, self.fault)[port]},
                                  cost=self.cost + cost, feedback="measured")
        if updated.turns == self.network.action_limit:
            return replace(updated, status="turn_limit")
        return updated


def candidates(table, readings):
    return tuple(valve for valve, expected in table.items()
                 if all(expected[port] == value for port, value in readings.items()))


def exact_action(network, readings, budget, turns):
    """Exact finite policy, maximizing proved decisions, then minimizing total cost.

    The candidate set is uniform. For a query, sum the counts and costs of its
    outcome subtrees, charging the query once per possible fault in this node.
    """
    table = {valve: flow(network, valve) for valve in network.valves}

    @lru_cache(maxsize=None)
    def search(possible, available, remaining, decisions):
        if len(possible) == 1:
            return 1, 0, {"type": "isolate", "valve": possible[0]}
        best = (0, 0, {"type": "stop"})
        if decisions <= 1:
            return best
        for port in available:
            cost = network.ports[port].cost
            if cost > remaining:
                continue
            groups = [tuple(v for v in possible if table[v][port] == reading) for reading in (0, 1)]
            if not all(groups):
                continue
            other = tuple(name for name in available if name != port)
            no, yes = (search(group, other, remaining - cost, decisions - 1) for group in groups)
            candidate = (no[0] + yes[0], no[1] + yes[1] - cost * len(possible),
                         {"type": "measure", "port": port})
            if candidate[:2] > best[:2]:
                best = candidate
        return best

    possible = candidates(table, readings)
    available = tuple(port for port in network.ports if port not in readings)
    return search(possible, available, budget, turns)[2]


def weak_action(network, readings, budget, policy, rng: Random):
    """A single random meter, or an immediate guess with no queries."""
    table = {valve: flow(network, valve) for valve in network.valves}
    possible = candidates(table, readings)
    if len(possible) == 1 or policy == "no_queries":
        return {"type": "isolate", "valve": possible[0]}
    affordable = [name for name, port in network.ports.items() if port.cost <= budget]
    if not readings and affordable:
        return {"type": "measure", "port": rng.choice(affordable)}
    return {"type": "stop"}
