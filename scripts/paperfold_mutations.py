#!/usr/bin/env python3
"""Prove that selected PaperFold tests reject deliberately broken implementations."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("spatial_harness_bench/paperfold")
UNIT = "test_paperfold_oracles.py"
WINDOW_UNIT = "test_paperfold_window.py"
BAND_UNIT = "test_paperfold_band.py"
PF03_UNIT = "test_paperfold_pf03_oracle.py"
PF04_UNIT = "test_paperfold_pf04_geometry.py"
PF05_LAYOUT_UNIT = "test_paperfold_pf05_layout.py"
DEPTH_UNIT = "test_paperfold_depth.py"
PF06_LAYOUT_UNIT = "test_paperfold_pf06_layout.py"
PF06_TASK_UNIT = "test_paperfold_pf06_task.py"
PF07_FLAT_UNIT = "test_paperfold_pf07_flat.py"
PF07_SPATIAL_UNIT = "test_paperfold_pf07_spatial.py"

MUTATIONS = {
    "camera_no_reflection": (
        "template.py", "projection = self.camera.compose(flattened)", "projection = flattened",
        "test_pf01_manual_fold",
    ),
    "swap_top_and_bottom": (
        "template.py", "        return tuple(surfaces)\n",
        "        if state_id == \"closed\":\n            surfaces[-2], surfaces[-1] = surfaces[-1], surfaces[-2]\n"
        "        return tuple(surfaces)\n",
        "test_pf02_manual_fold",
    ),
    "opaque_blank_face_becomes_transparent": (
        "verifier.py", "masks = tuple(surface.polygon for surface in upper)",
        "masks = tuple(surface.polygon for surface in upper if surface.print_visible)",
        "test_nonprinting_in_frame_panel_is_still_opaque",
    ),
    "sum_masks_instead_of_union": (
        "geometry.py",
        "    fragments = [initial]\n    for mask in masks:",
        "    return max(0.0, (area(initial) - fsum(area(intersection(initial, m)) for m in masks)) / original)\n"
        "    fragments = [initial]\n    for mask in masks:",
        "test_rectangular_mask_union",
    ),
    "half_turn_instead_of_hinge_reflection": (
        "template.py", "return Affine(a, b, b, d, x - a * x - b * y, y - b * x - d * y)",
        "return Affine(-1, 0, 0, -1, x + u, y + v)",
        "test_fixed_envelope_surface_projection_and_side",
    ),
    "no_print_side_flip": (
        "template.py", "projection.polygon(panel.polygon), pose.angle == 180)",
        "projection.polygon(panel.polygon), False)",
        "test_fixed_envelope_surface_projection_and_side",
    ),
    "widen_steep_area_tip": (
        "template.py", "polygon=((5, 0), (95, 0), (78, -left_depth), (22, -right_depth))",
        "polygon=((5, 0), (95, 0), (85, -left_depth), (15, -right_depth))",
        "test_area_template_retains_narrow_steep_tip",
    ),
    "widen_contrast_tip": (
        "template.py", "tips = ((78, -left_depth), (22, -right_depth))",
        "tips = ((85, -left_depth), (15, -right_depth))",
        "test_contrast_template_materials_and_projection",
    ),
    "flatten_slanted_edge": (
        "template.py", "polygon=((5, 0), (95, 0), (85, -left_depth), (15, -right_depth))",
        "polygon=((5, 0), (95, 0), (85, -(left_depth+right_depth)/2), (15, -(left_depth+right_depth)/2))",
        "test_edge_template_retains_both_unequal_tip_depths",
    ),
    "always_score_closed": (
        "verifier.py", "return instance.template.surfaces(state)",
        "return instance.template.surfaces('closed' if state == 'open' else state)",
        "test_pf02_closed_only_witness",
    ),
}


WINDOW_MUTATIONS = {
    "ignore_anchor_window": (
        "verifier.py", "position_error = max(0.0, xmin - x, x - xmax, ymin - y, y - ymax)",
        "position_error = 0.0",
        "test_region_boundary_is_inclusive_without_point_tolerance",
    ),
    "ignore_window_closed_b_visibility": (
        "verifier.py", '        if req.origin_visible_fraction_range is not None:\n',
        '        if instance.task == "pf02-window" and (req.marker, req.state) == ("mark-b", "closed"):\n'
        '            continue\n'
        '        if req.origin_visible_fraction_range is not None:\n',
        "test_literal_pair_rejects_only_closed_visibility_in_both_directions",
    ),
}


BAND_MUTATIONS = {
    "ignore_band_upper_bound": (
        "verifier.py", "lower - FRACTION_EPS <= fraction <= upper + FRACTION_EPS",
        "lower - FRACTION_EPS <= fraction",
        "test_partial_fraction_thresholds_accept_both_endpoints_and_reject_outside",
    ),
    "require_all_closed_band_tiles": (
        "verifier.py", "lower - FRACTION_EPS <= fraction <= upper + FRACTION_EPS",
        "all(lower - FRACTION_EPS <= tile <= upper + FRACTION_EPS for tile in seen.visible_fractions.values())",
        "test_closed_band_ignores_other_tiles_but_requires_full_open_visibility",
    ),
}


PF03_MUTATIONS = {
    "pf03_both_sides_show_print": (
        "views.py", "_dot(self.toward_camera, pose.z) > _VIEW_EPS",
        "abs(_dot(self.toward_camera, pose.z)) > _VIEW_EPS",
        "test_literal_dart_material_and_final_layers",
    ),
    "pf03_keep_top_stack_in_bottom_camera": (
        "pf03_layout.py", "(_BOTTOM, _TOP_ORDER[::-1])", "(_BOTTOM, _TOP_ORDER)",
        "test_literal_dart_material_and_final_layers",
    ),
    "pf03_frozen_world_axis": (
        "fold_program.py", "world[joint.parent].compose(local[joint.child])",
        "local[joint.child].compose(world[joint.parent])",
        "test_manual_points_normal_and_carried_hinge",
    ),
    "pf03_forget_parent_when_child_folds": (
        "fold_program.py", "world[joint.parent].compose(local[joint.child])",
        "local[joint.child]",
        "test_manual_points_normal_and_carried_hinge",
    ),
}


PF04_MUTATIONS = {
    "pf04_ignore_assembled_seam_gap": (
        "pf04_grade.py", "seam_position_correct=gap <= 0.10 + COMPARE_EPS", "seam_position_correct=True",
        "test_local_midpoints_are_not_sufficient_for_seam_position",
    ),
    "pf04_ignore_developed_tangent": (
        "pf04_grade.py", "seam_tangent_correct=angle <= 3 + COMPARE_EPS", "seam_tangent_correct=True",
        "test_matching_caps_with_opposite_drift_fail_only_tangent",
    ),
}


PF05_LAYOUT_MUTATIONS = {
    "pf05_reuse_first_aperture": (
        "pf05_layout.py", '"aperture-b": _aperture(True)', '"aperture-b": _aperture(False)',
        "test_front_material_switches_within_the_same_camera",
    ),
}
DEPTH_MUTATIONS = {
    "pf05_use_single_mean_depth": (
        "depth.py", "positive = _positive_polygon(overlap, values)",
        "positive = overlap if sum(values) > 0 else ()",
        "test_depth_order_can_change_within_projected_overlap",
    ),
}


PF07_FLAT_MUTATIONS = {
    "pf07_ignore_duplicate_cut": (
        "pf07_flat.py", "cut_count != int(shape_count == 1)", "bool(cut_count) != (shape_count == 1)",
        "test_duplicate_boundary_segment_does_not_count_as_area",
    ),
}
PF07_SPATIAL_MUTATIONS = {
    "pf07_ignore_folded_tab_overlap": (
        "pf07_spatial.py", "if any(area(intersection(patch, other)) > AREA_EPS for other in received[tab.recipient]):",
        "if False:",
        "test_tabs_can_be_flat_disjoint_but_overlap_after_assembly",
    ),
}


PF06_LAYOUT_MUTATIONS = {
    "pf06_ignore_latest_reverse_fold": (
        "pf06_layout.py", "atlas.poses[min(11, step) - 1]", "atlas.poses[min(10, step) - 1]",
        "test_opposite_wing_lifts_and_intermediate_material_witness",
    ),
    "pf06_swap_paint_material_identity_without_changing_silhouette": (
        "pf06_ink.py", "on_face = intersection(item.polygon, panels[surface.panel])",
        'on_face = intersection(item.polygon, panels[{"m053": "m068", "m068": "m053"}.get(surface.panel, surface.panel)])',
        "test_ink_follows_the_original_material_with_the_same_opaque_scene",
    ),
    "pf06_keep_front_stack_on_back": (
        "pf06_layout.py", "sign * layer", "layer",
        "test_complete_proof_patches_change_visibility_not_just_centers",
    ),
}


PF06_TASK_MUTATIONS = {
    "pf06_accept_leakage_in_intermediate": (
        "pf06_grade.py", "if m.leakage > LEAKAGE_MAX + 1e-9:", "if False:",
        "test_oversized_intermediate_patch_fails_leakage_without_harming_final_views",
    ),
}


def test(root: Path, unit: str, selector: str) -> subprocess.CompletedProcess:
    environment = {**os.environ, "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-P", "-m", "unittest", "discover",
                           "-s", "tests", "-p", unit, "-k", selector],
                          cwd=root, env=environment, capture_output=True, text=True, timeout=30)


def run() -> dict:
    rows = []
    groups = ((UNIT, MUTATIONS), (WINDOW_UNIT, WINDOW_MUTATIONS), (BAND_UNIT, BAND_MUTATIONS),
              (PF03_UNIT, PF03_MUTATIONS), (PF04_UNIT, PF04_MUTATIONS),
              (PF05_LAYOUT_UNIT, PF05_LAYOUT_MUTATIONS), (DEPTH_UNIT, DEPTH_MUTATIONS),
              (PF06_LAYOUT_UNIT, PF06_LAYOUT_MUTATIONS), (PF06_TASK_UNIT, PF06_TASK_MUTATIONS),
              (PF07_FLAT_UNIT, PF07_FLAT_MUTATIONS), (PF07_SPATIAL_UNIT, PF07_SPATIAL_MUTATIONS))
    targets = [(unit, name, mutation) for unit, group in groups for name, mutation in group.items()]
    for unit, name, (file, old, new, selector) in targets:
        baseline = test(ROOT, unit, selector)
        baseline_evaluated = bool(re.search(r"\bRan [1-9]\d* tests?", baseline.stderr))
        with TemporaryDirectory(prefix="paperfold-mutation-") as temporary:
            sandbox = Path(temporary)
            (sandbox / "tests").mkdir()
            shutil.copytree(ROOT / PACKAGE, sandbox / PACKAGE, ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy2(ROOT / PACKAGE.parent / "__init__.py", sandbox / PACKAGE.parent / "__init__.py")
            shutil.copy2(ROOT / "tests" / unit, sandbox / "tests" / unit)
            shutil.copytree(ROOT / "tests" / "fixtures" / "paperfold", sandbox / "tests" / "fixtures" / "paperfold")
            path = sandbox / PACKAGE / file
            source = path.read_text()
            if source.count(old) != 1:
                raise ValueError(f"Mutation target {name} must uniquely match {path.name}")
            path.write_text(source.replace(old, new))
            changed = test(sandbox, unit, selector)
        target_assertion_failed = bool(re.search(rf"^FAIL: {re.escape(selector)}\s", changed.stderr, re.MULTILINE))
        rows.append({"mutation": name, "test": selector,
                     "baseline_passed": baseline.returncode == 0 and baseline_evaluated,
                     "detected": changed.returncode == 1 and target_assertion_failed,
                     "mutated_result": changed.stderr})
    status = all(row["detected"] and row["baseline_passed"] for row in rows)
    return {"status": "passed" if status else "failed", "mutations": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    data = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        with args.output.open("x") as output:
            output.write(data)
    else:
        print(data, end="")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
