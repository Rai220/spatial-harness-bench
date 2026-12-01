"""The ten fabrication drawings in their fixed display order."""

from .case import Case
from .parts.blueprint import mould_insert
from .parts.cycloid import cycloidal_case
from .parts.fixtures import connector, linkage
from .parts.folds import channel_case, fold_case
from .parts.lamp import faceted_lamp
from .parts.puzzle import nesting_case
from .parts.tooling import oblique_coupler, removable_jaw

DRAWINGS = (
    mould_insert,
    faceted_lamp,
    fold_case,
    channel_case,
    removable_jaw,
    oblique_coupler,
    cycloidal_case,
    nesting_case,
    linkage,
    connector,
)


def cases(seed: int, level: int | None = None) -> list[Case]:
    if level is None:
        return [drawing(seed) for drawing in DRAWINGS]
    if not 1 <= level <= len(DRAWINGS):
        raise ValueError("level must be between 1 and 10")
    return [DRAWINGS[level - 1](seed)]
