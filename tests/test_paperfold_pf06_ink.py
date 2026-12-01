"""Literal coverage and leakage controls, without depending on crane generation."""

from dataclasses import dataclass
from unittest import TestCase

from spatial_harness_bench.paperfold.geometry import rectangle
from spatial_harness_bench.paperfold.pf06_ink import measure_color, parse_paint, projected_paint
from spatial_harness_bench.paperfold.rigid import Rigid
from spatial_harness_bench.paperfold.svg import SVGError
from spatial_harness_bench.paperfold.template import Panel
from spatial_harness_bench.paperfold.views import OrthographicView


@dataclass(frozen=True)
class _Sheet:
    id = "test"
    print_bounds = (0, 0, 4, 4)
    view_bounds = (0, 0, 4, 4)

    @property
    def panels(self):
        return (Panel("left", rectangle((0, 0, 2, 4))), Panel("right", rectangle((2, 0, 4, 4))))

    def surfaces(self, state_id):
        left, right = self.panels
        camera = OrthographicView((1, 0, 0), (0, 1, 0), (0, 0, 1))
        lift = Rigid(translation=(-1, 0, 1)) if state_id == "covered" else Rigid()
        return camera.depth_surface(left, Rigid(), 0), camera.depth_surface(right, lift, 1)


def _svg(*points):
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="4mm" height="4mm" viewBox="0 0 4 4">'
        + "".join(f'<polygon fill="#e53935" points="{p}"/>' for p in points)
        + "</svg>"
    ).encode()


class TestPF06Ink(TestCase):
    def test_marks_split_across_material_without_creating_a_gap(self):
        sheet = _Sheet()
        paint = parse_paint(_svg("1,1 3,1 3,3 1,3"), sheet)
        color = projected_paint(sheet, paint, "flat")["#e53935"]
        m = measure_color(color, rectangle((1, 1, 3, 3)))
        self.assertAlmostEqual(m.visible_area, 4)
        self.assertEqual((m.coverage, m.leakage), (1, 0))

    def test_blank_cover_affects_measurement_not_only_rendering(self):
        sheet = _Sheet()
        paint = parse_paint(_svg("0,1 2,1 2,3 0,3"), sheet)
        color = projected_paint(sheet, paint, "covered")["#e53935"]
        m = measure_color(color, rectangle((0, 1, 1, 3)))
        self.assertAlmostEqual(m.visible_area, 2)
        self.assertEqual((m.coverage, m.leakage), (1, 0))

    def test_coverage_and_leakage_have_different_denominators(self):
        color = (rectangle((0, 0, 2, 2)),)
        m = measure_color(color, rectangle((1, 0, 4, 2)))
        self.assertAlmostEqual(m.coverage, 1/3)
        self.assertAlmostEqual(m.leakage, 1/2)
        self.assertEqual(measure_color(color, None).leakage, 1)
        self.assertEqual(measure_color((), None).leakage, 0)
        empty = measure_color((), rectangle((1, 0, 4, 2)))
        self.assertEqual((empty.coverage, empty.leakage), (0, 0))

    def test_overlaps_and_crossed_or_concave_vertices_are_rejected(self):
        with self.assertRaisesRegex(SVGError, "overlap"):
            parse_paint(_svg("0,0 2,0 2,2 0,2", "1,1 3,1 3,3 1,3"), _Sheet())
        for shape in ("0,0 2,2 0,2 2,0", "0,0 3,0 1,1 3,3 0,3"):
            with self.subTest(shape=shape), self.assertRaisesRegex(SVGError, "strictly convex"):
                parse_paint(_svg(shape), _Sheet())
        self.assertEqual(len(parse_paint(_svg("0,0 2,0 2,2 0,2", "2,0 3,0 3,2 2,2"), _Sheet())), 2)
