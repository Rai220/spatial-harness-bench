"""Time Sense — temporal intuition, deadlines, and feasibility benchmark family."""

from . import (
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

TASK_IDS = (
    "ts01_bottleneck",
    "ts02_drift",
    "ts03_cliff",
    "ts04_ponr",
    "ts05_dispatcher",
    "ts06_crisis",
    "ts07_tarpit_triage",
    "ts08_realism_audit",
    "ts09_spatial_tide",
    "ts10_horizon_triage",
)

CORE_TASK_IDS = (
    "ts03_cliff",
    "ts04_ponr",
    "ts06_crisis",
    "ts09_spatial_tide",
    "ts10_horizon_triage",
)

__all__ = [
    "TASK_IDS",
    "CORE_TASK_IDS",
    "ts01_bottleneck",
    "ts02_drift",
    "ts03_cliff",
    "ts04_ponr",
    "ts05_dispatcher",
    "ts06_crisis",
    "ts07_tarpit_triage",
    "ts08_realism_audit",
    "ts09_spatial_tide",
    "ts10_horizon_triage",
]
