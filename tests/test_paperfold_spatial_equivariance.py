"""Coordinate-change controls for the PF03–PF06 verifiers."""

from dataclasses import dataclass, replace
import json
import unittest

from spatial_harness_bench.paperfold.depth import DepthPlane
from spatial_harness_bench.paperfold.model import Instance
from spatial_harness_bench.paperfold.pf03_audit import solve as solve_pf03
from spatial_harness_bench.paperfold.pf04_audit import _answer as solve_pf04
from spatial_harness_bench.paperfold.pf04_layout import BoxLayout
from spatial_harness_bench.paperfold.pf05_audit import solve as solve_pf05
from spatial_harness_bench.paperfold.pf06_audit import solve as solve_pf06
from spatial_harness_bench.paperfold.task import make_instance, public_files
from spatial_harness_bench.paperfold.template import Affine, Bounds, Panel, Point, PrintTemplate, Surface
from spatial_harness_bench.paperfold.verifier import Verdict, verify
from spatial_harness_bench.paperfold.views import DepthSurface

_VX, _VY = 78, -29
_DX, _DY, _DZ = 19, 83, -4


def _point(point: Point) -> Point:
    x, y = point
    return _VX - x, y + _VY


def _vector(vector: Point) -> Point:
    x, y = vector
    return -x, y


def _bounds(bounds: Bounds) -> Bounds:
    xmin, ymin, xmax, ymax = bounds
    return _VX - xmax, ymin + _VY, _VX - xmin, ymax + _VY


def _rename(panel: str) -> str:
    return f"material-{panel}"


@dataclass(frozen=True)
class _RechartedView:
    """Same physical scene under V'=(78−Vx,Vy−29) and new material IDs."""

    original: PrintTemplate

    @property
    def id(self) -> str:
        return self.original.id

    @property
    def panels(self) -> tuple[Panel, ...]:
        return tuple(replace(p, id=_rename(p.id)) for p in self.original.panels)

    @property
    def print_bounds(self) -> Bounds:
        return self.original.print_bounds

    @property
    def view_bounds(self) -> Bounds:
        return _bounds(self.original.view_bounds)

    def surfaces(self, state_id: str) -> tuple[Surface, ...]:
        surfaces = []
        for surface in self.original.surfaces(state_id):
            # Expand V'∘projection explicitly, independent of evaluator
            # affine composition. Do not flip the physical printed side.
            a = surface.projection
            changed = replace(surface, panel=_rename(surface.panel),
                              projection=Affine(-a.a, -a.b, a.c, a.d, _VX - a.tx, _VY + a.ty),
                              polygon=tuple(map(_point, surface.polygon)))
            if isinstance(changed, DepthSurface) and (d := changed.depth) is not None:
                # Substitute V=(78−V'x,V'y+29) into the old depth plane.
                changed = replace(changed, depth=DepthPlane(-d.x, d.y, d.constant + d.x*_VX - d.y*_VY))
            surfaces.append(changed)
        return tuple(surfaces)


def _rechart(instance: Instance) -> Instance:
    return replace(
        instance, template=_RechartedView(instance.template),
        requirements=tuple(replace(r, anchor=_point(r.anchor) if r.anchor is not None else None,
                                   x_axis=_vector(r.x_axis) if r.x_axis is not None else None,
                                   y_axis=_vector(r.y_axis) if r.y_axis is not None else None,
                                   anchor_window=_bounds(r.anchor_window) if r.anchor_window is not None else None)
                           for r in instance.requirements),
        color_targets=tuple(replace(t, polygon_V=tuple(map(_point, t.polygon_V))) for t in instance.color_targets),
    )


class _ShiftedBox(BoxLayout):
    @property
    def _root_translation(self) -> tuple[float, float, float]:
        return _DX, _DY, self.height + _DZ


class TestSpatialEquivariance(unittest.TestCase):
    def _compare(self, case: Instance, changed: Instance, layer: bytes,
                 expected: tuple[str, ...]) -> tuple[Verdict, Verdict]:
        before, after = (verify(c, layer) for c in (case, changed))
        self.assertEqual(before.codes, expected)
        self.assertEqual(before.passed, not expected)
        self.assertEqual((after.passed, after.codes, after.checks), (before.passed, before.codes, before.checks))
        return before, after

    def _compare_marker_views(self, before: Verdict, after: Verdict) -> None:
        for a, b in zip(before.observations, after.observations, strict=True):
            self.assertEqual(b.panel, _rename(a.panel))
            self.assertEqual(b.occluders, tuple(map(_rename, a.occluders)))
            self.assertEqual(b.print_visible, a.print_visible)
            for name, center in a.centers.items():
                for expected, actual in zip(_point(center), b.centers[name], strict=True):
                    self.assertAlmostEqual(expected, actual, places=9)
            for role, amount in a.visible_fractions.items():
                self.assertAlmostEqual(b.visible_fractions[role], amount, places=9)
            if a.position_error is not None:
                assert a.chirality is not None and a.target_chirality is not None and b.position_error is not None
                self.assertEqual(b.chirality, -a.chirality)
                self.assertEqual(b.target_chirality, -a.target_chirality)
                self.assertAlmostEqual(b.position_error, a.position_error, places=9)

    def test_pf03_reflected_camera_and_renamed_material(self):
        case = make_instance("pf03", 0)
        answer = solve_pf03(public_files(case)["task.json"])
        for offset in (0, 3):
            with self.subTest(offset=offset):
                req, *others = case.requirements
                assert req.anchor is not None
                shifted = replace(case, requirements=(replace(req, anchor=(req.anchor[0]+offset, req.anchor[1])), *others))
                self._compare_marker_views(*self._compare(shifted, _rechart(shifted), answer,
                                                         ("wrong_position",) if offset else ()))

    def test_pf04_assembled_origin_shift_preserves_seam_but_not_wrong_tangent(self):
        case = make_instance("pf04", 0)
        assert isinstance(case.template, BoxLayout) and case.seam is not None
        net = case.template
        a, b = case.seam.east_window
        c, d = case.seam.bottom_window
        moved = replace(case, template=_ShiftedBox(net.length, net.width, net.height),
                        seam=replace(case.seam, east_window=(a+_DY,b+_DY), bottom_window=(c+_DY,d+_DY)))
        spec = json.loads(public_files(case)["task.json"])
        for baseline, expected in ((None, ()), ("flip_bottom_drift", ("wrong_seam_tangent",)),
                                   ("independent_window_centers", ("wrong_seam_position",))):
            with self.subTest(baseline=baseline):
                before, after = self._compare(case, moved, solve_pf04(spec, baseline), expected)
                assert before.seam_measurements is not None and after.seam_measurements is not None
                for cap in ("east_cap_W", "bottom_cap_W"):
                    for prev, new, offset in zip(before.seam_measurements[cap], after.seam_measurements[cap],
                                                 (_DX, _DY, _DZ), strict=True):
                        self.assertAlmostEqual(prev + offset, new, places=9)

    def test_pf05_reflected_camera_preserves_depth_and_pair_distinction(self):
        case, other = (make_instance("pf05", n) for n in range(2))
        self._compare_marker_views(*self._compare(
            case, _rechart(case), solve_pf05(public_files(case)["task.json"]), ()))
        before = verify(case, solve_pf05(public_files(other)["task.json"]))
        self.assertFalse(before.passed)
        self.assertTrue(before.checks["visibility_aperture-a_correct"])
        self.assertFalse(before.checks["visibility_aperture-b_correct"])
        self._compare_marker_views(*self._compare(
            case, _rechart(case), solve_pf05(public_files(other)["task.json"]), before.codes))

    def test_pf06_reflected_camera_preserves_cover_leakage_and_intermediate_failure(self):
        case, other = (make_instance("pf06", n) for n in range(2))
        for source in (case, other):
            with self.subTest(swapped=source is other):
                expected = () if source is case else ("wrong_color_coverage", "color_leakage")
                control, moved = self._compare(case, _rechart(case),
                                               solve_pf06(public_files(source)["task.json"]), expected)
                assert control.color_measurements is not None and moved.color_measurements is not None
                if source is other:
                    self.assertEqual({k for k, v in moved.checks.items() if v is False}, {"color_petal-back_correct"})
                for state, rows in control.color_measurements.items():
                    for prev, new in zip(rows, moved.color_measurements[state], strict=True):
                        self.assertEqual((prev["color"], prev["part"]), (new["color"], new["part"]))
                        for key in ("visible_area", "target_area", "inside_area", "coverage", "leakage"):
                            if prev[key] is None:
                                self.assertIsNone(new[key])
                            else:
                                self.assertAlmostEqual(prev[key], new[key], places=8)
