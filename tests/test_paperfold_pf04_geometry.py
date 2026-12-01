"""Literal 40 × 30 × 12 mm box witnesses for PF04's independent seam checks."""

from unittest import TestCase
from xml.etree import ElementTree as ET

from spatial_harness_bench.paperfold.model import Instance, SeamRequirement
from spatial_harness_bench.paperfold.pf04_grade import preview_box, verify_box
from spatial_harness_bench.paperfold.pf04_layout import BoxLayout


def _east(t, drift=1):
    return ((48, t - drift - 0.5), (52, t - 0.5), (52, t + 0.5), (48, t - drift + 0.5))


def _bottom(t, drift=1):
    seam = 72 - t
    return ((36, seam - drift - 0.5), (40, seam - 0.5), (40, seam + 0.5), (36, seam - drift + 0.5))


def _polygon(name, points):
    serialized = " ".join(f"{x},{y}" for x, y in points)
    return f'<polygon id="{name}-ink" fill="#2166ac" points="{serialized}"/>'


def _svg(east, bottom):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="64mm" height="84mm" viewBox="-12 -12 64 84">'
            f'{_polygon("east", east)}{_polygon("bottom", bottom)}</svg>').encode()


class TestPF04Geometry(TestCase):
    def setUp(self):
        self.case = Instance("pf04", 0, (), BoxLayout(40, 30, 12),
                             seam=SeamRequirement(east_window=(2.0, 4.0), bottom_window=(3.0, 5.0)))

    def test_literal_caps_and_continuation_after_unfolding(self):
        result = verify_box(self.case, _svg(_east(3.5), _bottom(3.5)))
        self.assertTrue(result.passed)
        self.assertTrue(all(result.checks.values()))
        observations = result.as_dict()["seam_measurements"]
        self.assertEqual(observations["east_cap_W"], (40, 3.5, 0))
        self.assertEqual(observations["bottom_cap_W"], (40, 3.5, 0))
        self.assertEqual(observations["gap_mm"], 0)
        self.assertEqual(observations["unfolded_angle_degrees"], 0)

    def test_local_midpoints_are_not_sufficient_for_seam_position(self):
        result = verify_box(self.case, _svg(_east(3), _bottom(4)))
        self.assertFalse(result.passed)
        self.assertEqual(result.codes, ("wrong_seam_position",))
        self.assertTrue(result.checks["position_correct"])
        self.assertTrue(result.checks["seam_tangent_correct"])
        self.assertEqual(result.as_dict()["seam_measurements"]["gap_mm"], 1)

    def test_world_gap_limit_and_either_consistent_drift(self):
        self.assertTrue(verify_box(self.case, _svg(_east(3.5, -1), _bottom(3.5, -1))).passed)
        self.assertTrue(verify_box(self.case, _svg(_east(3.5), _bottom(3.6))).passed)
        self.assertEqual(verify_box(self.case, _svg(_east(3.5), _bottom(3.601))).codes,
                         ("wrong_seam_position",))

    def test_matching_caps_with_opposite_drift_fail_only_tangent(self):
        result = verify_box(self.case, _svg(_east(3.5), _bottom(3.5, drift=-1)))
        self.assertEqual(result.codes, ("wrong_seam_tangent",))
        self.assertTrue(result.checks["seam_position_correct"])
        self.assertTrue(result.checks["position_correct"])
        self.assertAlmostEqual(result.as_dict()["seam_measurements"]["unfolded_angle_degrees"], 28.0724869, places=6)

    def test_windows_are_inclusive_and_independent(self):
        self.assertTrue(verify_box(self.case, _svg(_east(3), _bottom(3))).passed)
        result = verify_box(self.case, _svg(_east(2.5), _bottom(2.5)))
        self.assertEqual(result.codes, ("wrong_local_window",))
        self.assertTrue(result.checks["seam_position_correct"])
        self.assertTrue(result.checks["seam_tangent_correct"])
        self.assertTrue(result.as_dict()["seam_measurements"]["east_t_in_window"])
        self.assertFalse(result.as_dict()["seam_measurements"]["bottom_t_in_window"])

    def test_alternate_winding_start_order_and_numeric_serialization(self):
        east = _east(3.5)
        shifted = east[1:] + east[:1]
        base = _svg(tuple(reversed(shifted)), _bottom(3.5)).decode()
        start = base.index("<polygon")
        east_end = base.index("/>", start) + 2
        bottom_end = base.index("</svg>")
        alternate = (base[:start] + base[east_end:bottom_end] + base[start:east_end] + base[bottom_end:])
        alternate = alternate.replace("64mm", "64.0mm").replace("52,3.0", "5.2e1 3.00")
        self.assertTrue(verify_box(self.case, alternate.encode()).passed)

    def test_wrong_face_and_invalid_caps(self):
        east = _east(3.5)
        shifted = tuple((x - 12, y) for x, y in east)
        bad = (
            (shifted, "strip_outside_face"),
            (((48, 2), (51, 3), (51, 4), (48, 3)), "wrong_strip_shape"),
            (((48, 2), (52, 3), (52, 4.3), (48, 3)), "wrong_strip_shape"),
            ((east[0], east[2], east[1], east[3]), "wrong_strip_shape"),
        )
        for polygon, code in bad:
            with self.subTest(code=code, polygon=polygon):
                result = verify_box(self.case, _svg(polygon, _bottom(3.5)))
                self.assertEqual(result.codes, (code,))
                self.assertTrue(result.checks["format_valid"])
                self.assertFalse(result.checks["geometry_valid"])
                self.assertIsNone(result.checks["seam_position_correct"])

    def test_formats_and_active_svg_are_rejected(self):
        saved = _svg(_east(3.5), _bottom(3.5))
        for artifact, code in (
            (None, "missing_answer"),
            (saved.replace(b"64mm", b"65mm"), "invalid_svg"),
            (saved.replace(b"<polygon ", b'<polygon transform="translate(1)" '), "unsupported_svg"),
            (saved.replace(b"bottom-ink", b"east-ink"), "unexpected_marker"),
            (b'<!DOCTYPE svg [<!ENTITY ink "abc">]>' + saved, "unsupported_svg"),
        ):
            with self.subTest(code=code):
                result = verify_box(self.case, artifact)
                self.assertEqual(result.codes, (code,))
                self.assertFalse(result.checks["format_valid"])
                self.assertIsNone(result.checks["seam_tangent_correct"])
                self.assertEqual(set(result.unassessed), {key for key in result.checks if key != "format_valid"})

    def test_preview_develops_both_faces_onto_same_seam(self):
        rendered = ET.fromstring(preview_box(self.case, _svg(_east(3.5), _bottom(3.5))))
        polygons = {node.attrib["id"]: [tuple(map(float, p.split(","))) for p in node.attrib["points"].split()]
                    for node in rendered if "id" in node.attrib}
        self.assertEqual(polygons, {"east-ink": [(-4, 2), (0, 3), (0, 4), (-4, 3)],
                                    "bottom-ink": [(4, 5), (0, 4), (0, 3), (4, 4)]})
