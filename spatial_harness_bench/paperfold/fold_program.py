"""Fixed hinge trees for rigid folding of a trusted, initially flat template."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .rigid import Point3, Rigid, rotation_about, unit_axis


@dataclass(frozen=True)
class Hinge:
    """Unfolded endpoints, in coordinates carried by the parent panel."""

    parent: str
    child: str
    start: Point3
    end: Point3


@dataclass(frozen=True)
class FoldStep:
    child: str
    degrees: float  # Absolute local angle from the flat rest pose; not an increment.


class FoldProgram:
    """A panel tree with one moving side per hinge; no continuous collision model."""

    def __init__(self, root: str, hinges: Iterable[Hinge]):
        self.root = root
        parents: dict[str, Hinge] = {}
        children: dict[str, list[Hinge]] = {}
        for hinge in hinges:
            if hinge.child == root or hinge.child in parents:
                raise ValueError("a non-root panel must have exactly one parent hinge")
            unit_axis(hinge.start, hinge.end)
            parents[hinge.child] = hinge
            children.setdefault(hinge.parent, []).append(hinge)
        ordered: list[Hinge] = []
        pending = [root]
        while pending:
            panel = pending.pop()
            for hinge in children.get(panel, ()):
                ordered.append(hinge)
                pending.append(hinge.child)
        if len(ordered) != len(parents):
            raise ValueError("all panels must be connected to the root without cycles")
        self._ordered = tuple(ordered)
        self._by_child = parents

    def trace(self, steps: Iterable[FoldStep]) -> tuple[dict[str, Rigid], ...]:
        """Return an independent pose snapshot after each command."""
        local = {hinge.child: Rigid() for hinge in self._ordered}
        snapshots = []
        for step in steps:
            if step.child not in self._by_child:
                raise ValueError(f"fold command has no hinge for panel {step.child!r}")
            joint = self._by_child[step.child]
            local[step.child] = rotation_about(joint.start, joint.end, step.degrees)
            world = {self.root: Rigid()}
            for joint in self._ordered:
                world[joint.child] = world[joint.parent].compose(local[joint.child])
            snapshots.append(world)
        return tuple(snapshots)
