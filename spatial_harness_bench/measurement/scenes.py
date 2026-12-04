"""Deterministic public diagrams. Case selection stays with the evaluator."""

from dataclasses import dataclass
from random import Random

PUBLIC_SEEDS = tuple(f"development-{index}" for index in range(1, 4))
PRIVATE_COUNT = 12


def geometry(rng, coordinates):
    """Assign opaque node names and reorient the supplied 2D layout."""
    names = list("ABCDEFGHIJKLM"[:len(coordinates)])
    rng.shuffle(names)
    x_sign, y_sign = rng.choice((-1, 1)), rng.choice((-1, 1))
    x_offset, y_offset = rng.randrange(8), rng.randrange(8)
    transpose = rng.choice((False, True))
    points = {}
    for name, (x, y) in zip(names, coordinates):
        if transpose:
            x, y = y, x
        points[name] = (x * x_sign + x_offset, y * y_sign + y_offset)
    return names, points


@dataclass(frozen=True)
class Port:
    segment: tuple[str, str]
    cost: int


@dataclass(frozen=True)
class Network:
    points: dict[str, tuple[int, int]]
    pipes: tuple[tuple[str, str], ...]  # Directed away from the source.
    source: str
    protected: str
    valves: dict[str, tuple[str, str]]
    ports: dict[str, Port]
    budget: int
    action_limit: int = 5


# Each entry contains a 2D embedding and the directed pipes with their meter prices.
# A-D are the candidate outlets. X is the protected outlet.
_LAYOUTS = {
    "two_branches": (
        {"S": (0, -2), "H": (0, 0), "X": (0, 2), "L": (-3, 0), "R": (3, 0),
         "A": (-3, 2), "B": (-3, -2), "C": (3, 2), "D": (3, -2)},
        [("S", "H", 1), ("H", "X", 1), ("H", "L", 1), ("H", "R", 1),
         ("L", "A", 1), ("L", "B", 2), ("R", "C", 3), ("R", "D", 3)],
    ),
    "manifold": (
        {"S": (-4, 0), "H": (0, 0), "X": (0, 4), "A": (3, 3), "B": (4, 0),
         "C": (3, -3), "D": (0, -4)},
        [("S", "H", 1), ("H", "X", 1), ("H", "A", 1), ("H", "B", 1), ("H", "C", 3), ("H", "D", 3)],
    ),
    "cascade": (
        {"S": (-3, 0), "H": (0, 0), "X": (0, 3), "M": (3, 0), "T": (6, 0),
         "A": (0, -3), "B": (3, 3), "C": (6, -3), "D": (6, 3)},
        [("S", "H", 1), ("H", "X", 1), ("H", "A", 2), ("H", "M", 1),
         ("M", "B", 2), ("M", "T", 1), ("T", "C", 3), ("T", "D", 3)],
    ),
}
TOPOLOGIES = tuple(_LAYOUTS)


def network(seed, topology):
    rng = Random(f"measurement/v2/{topology}/{seed}")
    coordinates, links = _LAYOUTS[topology]
    scale_x, scale_y = rng.randint(1, 3), rng.randint(1, 3)
    names, points = geometry(rng, [(x * scale_x, y * scale_y) for x, y in coordinates.values()])
    labels = dict(zip(coordinates, names, strict=True))
    pipes = tuple(sorted((labels[a], labels[b]) for a, b, _ in links))
    terminals = [(labels[a], labels[b]) for a, b, _ in links if b in {"A", "B", "C", "D"}]
    rng.shuffle(terminals)
    valves = {f"V{i}": pipe for i, pipe in enumerate(terminals, 1)}
    meters = [(labels[a], labels[b], cost) for a, b, cost in links]
    rng.shuffle(meters)
    ports = {f"P{i}": Port((a, b), cost) for i, (a, b, cost) in enumerate(meters, 1)}
    return Network(points, pipes, labels["S"], labels["X"], valves, ports, budget=2)
