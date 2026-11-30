"""Private, local coverage and diagnostic baseline reports (no LLM execution).

Run python -m spatial_harness_bench.paperfold.coverage to emit the versioned
report. The fixed offline range is for reproducibility, not a blind holdout.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from hashlib import sha256

from .baselines import STRATEGIES, answer, closed_requirements, open_witness
from .model import Instance, SCHEMA_VERSION, TASKS
from .reference import placement
from .svg import Rect, encode_answer
from .task import OFFLINE_SEEDS, ORIENTATIONS, PUBLIC_SEEDS, instance_json, make_instance, public_files
from .template import ENVELOPE_V1
from .verifier import verify


def baseline_matrix(examples: Mapping[str, Instance]) -> dict:
    """Measure strategy outcomes for supplied diagnostics, e.g. literal fixture tasks."""
    rows = {}
    for label, instance in examples.items():
        rows[label] = {}
        for strategy in STRATEGIES:
            if strategy == "pf02_closed_only" and instance.task != "pf02":
                continue
            try:
                candidate = answer(instance, strategy)
            except ValueError:
                rows[label][strategy] = {"passed": False, "codes": ["no_candidate"]}
                continue
            verdict = verify(instance, candidate)
            rows[label][strategy] = {"passed": verdict.passed, "codes": list(verdict.codes),
                                     "checks": verdict.checks}
    return rows


def _shift(instance: Instance, layer: dict[str, dict[str, Rect]], *, dx: float,
           role: str | None = None, marker: str | None = None) -> bytes:
    return encode_answer(instance.template, {
        name: {key: replace(tile, x=tile.x + dx) if role in (None, key) and marker in (None, name) else tile
               for key, tile in tiles.items()}
        for name, tiles in layer.items()
    })


def _probe(instance: Instance, group: frozenset[str],
           candidates: Iterable[tuple[str, bytes]]) -> tuple[str | None, int]:
    """Equivalent to suppressing named terminal checks, while still scoring all others."""
    attempts = 0
    for label, candidate in candidates:
        attempts += 1
        result = verify(instance, candidate)
        failed = {key for key, value in result.checks.items() if value is False}
        if failed and failed <= group and not result.passed:
            return label, attempts
    return None, attempts


def _sweep(task: str, seeds: Iterable[int]) -> dict:
    distributions = defaultdict(Counter)
    geometry_digests = set()
    rows = []
    witnesses = defaultdict(Counter)
    for seed in seeds:
        instance = make_instance(task, seed)
        files = public_files(instance)
        digests = {key: sha256(content).hexdigest() for key, content in files.items()}
        geometry_digests.add(digests["task.json"])
        layer = placement(instance)
        verdict = verify(instance, encode_answer(instance.template, layer))
        row = {"seed": seed, "analytical_passed": verdict.passed, "codes": list(verdict.codes),
               "public_sha256": digests, "private_sha256": sha256(instance_json(instance)).hexdigest()}
        for rule in instance.requirements:
            if rule.visible:
                rotation = ORIENTATIONS.index((rule.x_axis, rule.y_axis)) * 90
                distributions["target_orientation"][f"{rule.marker}:{rotation}"] += 1
        visibility = defaultdict(dict)
        for item in verdict.observations:
            label = f"{item.marker}:{item.state}"
            distributions["panel"][f"{label}:{item.panel}"] += 1
            distributions["print_side"][f"{label}:{'front' if item.print_visible else 'back'}"] += 1
            source = "+".join(item.occluders) or "none"
            distributions["occluders"][f"{label}:{source}"] += 1
            # For analytical examples any printed, masked tile lies in-frame;
            # absence of a printed side is tracked separately, not mask area.
            area = (sum(1 - v for v in item.visible_fractions.values())
                    if item.print_visible and item.occluders else 0.0)
            distributions["occluded_area_mm2"][f"{label}:{area:.3f}"] += 1
            fractions = item.visible_fractions.values()
            state = ("visible" if min(fractions) >= instance.tolerances.minimum_visible else
                     "hidden" if max(fractions) <= instance.tolerances.maximum_hidden else "partial")
            visibility[item.marker][item.state] = state
        for marker, states in visibility.items():
            path = "->".join(states[state] for state in ("closed", "open") if state in states)
            distributions["visibility_by_marker"][f"{marker}:{path}"] += 1

        translated = _shift(instance, layer, dx=.5)
        altered_axis = _shift(instance, layer, role="y-tip", dx=.3)
        try:
            ignoring_masks = [("ignore_occlusion", answer(instance, "ignore_occlusion"))]
        except ValueError:
            ignoring_masks = []
        probes = {
            "position": (frozenset({"position_correct"}), [("translate_all", translated)]),
            "orientation": (frozenset({"orientation_correct"}), [("shear_one_axis", altered_axis)]),
            "print_side_and_visibility": (
                frozenset({"print_side_correct", "visibility_closed_correct", "visibility_open_correct"}),
                [*ignoring_masks, ("ignore_print_side", answer(instance, "ignore_print_side"))],
            ),
            "visibility_closed": (frozenset({"visibility_closed_correct"}), ignoring_masks),
        }
        if task == "pf02":
            # Keep open requirements and therefore all marker groups; the
            # translation violates closed A and open B positions together, so
            # move only A for this check.
            shifted_a = _shift(instance, layer, marker="mark-a", dx=.5)
            only_open = replace(instance, requirements=tuple(r for r in instance.requirements if r.state == "open"))
            for group, constrained, candidate, marker, state in (
                ("closed_state", only_open, shifted_a, "mark-a", "closed"),
                ("open_state", closed_requirements(instance), open_witness(instance), "mark-b", "open"),
            ):
                full, partial = verify(instance, candidate), verify(constrained, candidate)
                found = partial.passed and not full.passed
                witnesses[group].update(attempted_cases=1, candidate_attempts=1,
                                        found_cases=int(found), witness_not_found=int(not found))
                observed = next((obs for obs in full.observations if (obs.marker, obs.state) == (marker, state)), None)
                row[group + "_witness"] = {"found": found, "remaining_states_passed": partial.passed,
                                           "full_codes": list(full.codes),
                                           "sha256": sha256(candidate).hexdigest(),
                                           "actual_anchor": observed.centers["origin"] if observed else None}
        for group, (checks, candidates) in probes.items():
            found, attempts = _probe(instance, checks, candidates)
            witnesses[group].update(attempted_cases=1, candidate_attempts=attempts,
                                    found_cases=int(found is not None), witness_not_found=int(found is None))
        rows.append(row)

    return {
        "cases": len(rows),
        "analytical_passed": sum(row["analytical_passed"] for row in rows),
        "duplicate_geometric_specs": len(rows) - len(geometry_digests),
        "duplicate_fraction": (len(rows) - len(geometry_digests)) / len(rows) if rows else None,
        "distributions": dict(distributions),
        "counterfactuals": {
            key: dict(value) | {"found_fraction": value["found_cases"] / value["attempted_cases"]}
            for key, value in witnesses.items()
        },
        "items": rows,
    }


def coverage_report(*, examples: Mapping[str, Instance] | None = None) -> dict:
    """Return deterministic public-demo and offline coverage, plus optional diagnostic rows."""
    report = {
        "schema_version": SCHEMA_VERSION,
        "template_version": ENVELOPE_V1.id,
        "protocol": {
            "offline_seeds": [OFFLINE_SEEDS.start, OFFLINE_SEEDS.stop - 1],
            "offline_seeds_are_a_reproducible_audit_not_a_blind_holdout": True,
            "fixed_layer_order_far_to_near": [p.panel for p in ENVELOPE_V1.states[0].poses],
            "note": "Safe interiors only; fractional thresholds are tested in hand-authored fixtures.",
            "counterfactual_notes": {
                "position": "Translate all markers by 0.5 mm in U.",
                "orientation": "Move only each y-tip by 0.3 mm along U x; retain chirality.",
                "print_side_and_visibility": "Try mask-blind and unfolded-base candidates; test as a group since backface alone implies zero visible area.",
                "visibility_closed": "Try a mask-blind candidate; count failed searches, not proof of redundancy.",
                "closed_state": "Remove all closed requirements in PF02; preserve both marker groups; use A displaced 0.5 mm in U.",
                "open_state": "Remove all open requirements in PF02; preserve both marker groups; use B displaced by -4 mm in U.",
                "chirality": "Not a separate candidate search: within 0.10 mm/component of the canonical 2 mm axes, determinant retains the target sign.",
                "format_and_geometry": "Prerequisites for pose/visibility; malformed SVG and invalid ownership are covered by hand-authored tests.",
                "not_found": "No witness among the listed candidates; no claim of impossibility.",
            },
        },
        "tasks": {task: {"public": _sweep(task, PUBLIC_SEEDS[task]), "offline": _sweep(task, OFFLINE_SEEDS)}
                  for task in TASKS},
    }
    if examples is not None:
        report["diagnostic_baselines"] = baseline_matrix(examples)
    return report


if __name__ == "__main__":
    print(json.dumps(coverage_report(), indent=2, sort_keys=True, allow_nan=False))
