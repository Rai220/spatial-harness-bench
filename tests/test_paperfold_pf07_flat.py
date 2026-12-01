"""Independent negative and format-equivalence cases for the flat stock."""

from dataclasses import replace
from unittest import TestCase
from xml.etree import ElementTree as ET

from spatial_harness_bench.paperfold.pf07_audit import solve
from spatial_harness_bench.paperfold.task import make_instance, public_files
from spatial_harness_bench.paperfold.verifier import verify

_NS = "http://www.w3.org/2000/svg"


def _edit(answer: bytes):
    root = ET.fromstring(answer)
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    root.set("xmlns", _NS)
    return root, {g.attrib["id"]: g for g in root}


class TestPF07Flat(TestCase):
    def setUp(self):
        self.case = make_instance("pf07", 1)
        self.answer = solve(public_files(self.case)["task.json"])

    def test_duplicate_boundary_segment_does_not_count_as_area(self):
        root, groups = _edit(self.answer)
        cuts = groups["cuts"]
        cuts.append(ET.Element("line", cuts[0].attrib))
        self.assertEqual(verify(self.case, ET.tostring(root)).codes, ("cut_outline_mismatch",))

    def test_narrow_gap_in_exposed_boundary_is_rejected(self):
        root, groups = _edit(self.answer)
        cut = groups["cuts"][0]
        for a, b in (("x1", "x2"), ("y1", "y2")):
            x, y = float(cut.attrib[a]), float(cut.attrib[b])
            if x != y:
                cut.set(a, f"{x + (0.0001 if y>x else -0.0001):.7f}")
                break
        self.assertEqual(verify(self.case, ET.tostring(root)).codes, ("cut_outline_mismatch",))

    def test_area_is_computed_from_pieces_not_bbox_or_declaration(self):
        requirement = self.case.construction
        self.assertIsNotNone(requirement)
        assert requirement is not None
        box = replace(requirement, max_cut_area=requirement.max_cut_area - 5)
        too_small = replace(self.case, construction=box)
        self.assertEqual(verify(too_small, self.answer).codes, ("cut_area_exceeded",))

    def test_dense_glue_and_print_still_require_a_real_hinged_flat_layout(self):
        root, groups = _edit(self.answer)
        face = next(f for f in groups["faces"] if f.attrib["data-face"] == "top")
        face.set("y", f'{float(face.attrib["y"]) + 0.0001:.7f}')
        v = verify(self.case, ET.tostring(root))
        self.assertFalse(v.passed)
        self.assertFalse(v.checks["flat_geometry_valid"])
        self.assertIn(v.codes[0], ("wrong_flat_adjacency", "overlapping_pieces"))
        self.assertIsNone(v.checks["assembled_dimensions_correct"])
