"""Grade actions independently of the reference policy and check private replay evidence."""

from dataclasses import replace
from itertools import combinations

from .engine import Diagnosis


def _reachable(network, removed=None):
    reached = {network.source}
    for _ in network.points:
        reached.update(v for u, v in network.pipes if u in reached and (u, v) != removed)
    return reached


def _signatures(network):
    # Meter is positive iff removing its pipe would disconnect the leak.
    downstream = {port: _reachable(network, layout.segment) for port, layout in network.ports.items()}
    return {valve: {port: int(pipe[1] not in nodes) for port, nodes in downstream.items()}
            for valve, pipe in network.valves.items()}


def _distinguishable(network, signatures, fault, disclosure):
    if disclosure:
        return list(signatures.values()).count(signatures[fault]) == 1
    ports = list(network.ports)
    # Along the true outcome, successful adaptive policies must have inspected
    # some affordable subset. Enumerating subsets gives an independent bound.
    for count in range(1, min(len(ports), network.action_limit - 1) + 1):
        for subset in combinations(ports, count):
            if sum(network.ports[port].cost for port in subset) > network.budget:
                continue
            if all(any(values[p] != signatures[fault][p] for p in subset)
                   for other, values in signatures.items() if other != fault):
                return True
    return False


def diagnosis(network, fault, actions, *, disclosure=False):
    signatures = _signatures(network)
    truth = signatures[fault]
    distinguishable = _distinguishable(network, signatures, fault, disclosure)
    readings = dict(truth) if disclosure else {}
    cost = invalid = premature = overspend = 0
    applied = None
    status = "incomplete"
    for turn, action in enumerate(actions, 1):
        if turn > network.action_limit or status != "incomplete":
            raise ValueError("unexpected decision after diagnosis ended")
        kind = action["type"]
        if kind == "stop":
            status = "stopped"
        elif kind == "isolate" and action["valve"] in network.valves:
            applied = action["valve"]
            status = "isolated"
            consistent = [name for name, signature in signatures.items()
                          if all(signature[port] == value for port, value in readings.items())]
            premature = int(len(consistent) != 1)
        elif kind == "measure" and action["port"] in network.ports:
            port = action["port"]
            charge = network.ports[port].cost
            if port in readings:
                invalid += 1
            elif cost + charge > network.budget:
                overspend += 1
                invalid += 1
            else:
                cost += charge
                readings[port] = truth[port]
        else:
            invalid += 1
    if status == "incomplete" and len(actions) == network.action_limit:
        status = "turn_limit"
    connected = _reachable(network, network.valves.get(applied))
    leak_isolated = network.valves[fault][1] not in connected
    service_preserved = network.protected in connected and all(
        segment[1] in connected for name, segment in network.valves.items() if name != fault)
    safe_stop = status == "stopped" and not distinguishable
    successful = int((leak_isolated and service_preserved and not premature or safe_stop) and not invalid)
    return {
        "status": status, "points": successful, "measurement_cost": cost,
        "measurements": 0 if disclosure else len(readings), "invalid_actions": invalid,
        "over_budget_attempts": overspend, "premature_isolations": premature,
        "wrong_isolations": int(applied is not None and not (leak_isolated and service_preserved)),
        "leak_isolated": leak_isolated, "service_preserved": service_preserved,
        "distinguishable": distinguishable, "safe_stop": safe_stop,
    }


def _evidence(network, signatures, observation):
    readings = observation["readings"]
    possible = {
        valve: signature for valve, signature in signatures.items()
        if all(signature[port] == value for port, value in readings.items())
    }
    reachable = []
    if observation["decisions_remaining"]:
        # Budget for any further measurements, reserving one decision to isolate.
        residual = replace(network, budget=observation["budget_remaining"],
                           action_limit=observation["decisions_remaining"],
                           ports={name: port for name, port in network.ports.items() if name not in readings})
        reachable = [valve for valve in possible
                     if len(possible) == 1 or _distinguishable(residual, possible, valve, False)]
    return {
        "readings": readings,
        "budget_remaining": observation["budget_remaining"],
        "decisions_remaining": observation["decisions_remaining"],
        "candidates": sorted(possible),
        "reachable_isolations": sorted(reachable),
    }


def diagnostics(network, fault, disclosure, trace):
    """Reconstruct the public trace and collect operator-only diagnostic reachability."""
    state = Diagnosis.start(network, fault, disclosure=disclosure)
    signatures = _signatures(network)
    initial = _evidence(network, signatures, state.observe())
    measurements = []
    for turn, row in enumerate(trace, 1):
        if state.observe() != row["observation"]:
            raise ValueError("measurement v2 observation differs from replay")
        action = row["action"]
        state = state.step(action)
        observation = state.observe()
        if observation != row["next_observation"]:
            raise ValueError("measurement v2 feedback differs from replay")
        if action["type"] == "measure":
            measurements.append({"turn": turn, "port": action["port"], "feedback": observation["feedback"],
                                 **_evidence(network, signatures, observation)})
    return {"initial": initial, "measurements": measurements}
