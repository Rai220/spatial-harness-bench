from __future__ import annotations

import unittest

from spatial_harness_bench.paperfold.model import Tolerances
from spatial_harness_bench.paperfold.svg import MAX_SVG_BYTES, Rect, SVGError, encode_answer, parse_answer
from spatial_harness_bench.paperfold.template import ENVELOPE_V1

ROOT = b'<svg xmlns="http://www.w3.org/2000/svg" width="160mm" height="154mm" viewBox="-30 -42 160 154">'
A_ORIGIN = b'<rect x="57.5" y="-15.5" width="1" height="1" fill="#e53935"/>'
A = b'<g id="mark-a">' + A_ORIGIN + b"""
<rect x="55.5" y="-15.5" width="1" height="1" fill="#43a047"/>
<rect x="57.5" y="-17.5" width="1" height="1" fill="#1e88e5"/>
</g>
"""
B = b"""
<g id="mark-b">
<rect x="37.5" y="104.5" width="1" height="1" fill="#8e24aa"/>
<rect x="35.5" y="104.5" width="1" height="1" fill="#00acc1"/>
<rect x="37.5" y="102.5" width="1" height="1" fill="#fb8c00"/>
</g>
"""
ANSWER = ROOT + A + b"</svg>"


class PaperFoldSVGTests(unittest.TestCase):
    def parse(self, data=ANSWER, markers=("mark-a",)):
        return parse_answer(data, ENVELOPE_V1, markers, Tolerances())

    def assert_error(self, data, code, markers=("mark-a",)):
        with self.assertRaises(SVGError) as got:
            self.parse(data, markers)
        self.assertEqual(got.exception.code, code, str(got.exception))

    def test_hand_written_rectangles_and_geometry(self):
        layers = self.parse(ROOT + B + A + b"</svg>", ("mark-a", "mark-b"))
        self.assertEqual(list(layers), ["mark-a", "mark-b"])
        self.assertEqual(list(layers["mark-a"]), ["origin", "x-tip", "y-tip"])
        self.assertEqual(layers["mark-a"]["origin"], Rect(57.5, -15.5, 1, 1))
        self.assertEqual(layers["mark-a"]["origin"].polygon, ((57.5, -15.5), (58.5, -15.5), (58.5, -14.5), (57.5, -14.5)))
        self.assertEqual(layers["mark-a"]["origin"].center, (58, -15))
        self.assertEqual(layers["mark-b"]["y-tip"].center, (38, 103))

    def test_equivalent_serializations(self):
        data = b"""\xef\xbb\xbf<?xml version="1.0" encoding="utf-8"?>
        <s:svg viewBox=" -3e1, -42. 16E+1 , +154.0 " height=" 154.mm " width="16e1mm"
               xmlns:s="http://www.w3.org/2000/svg">
        <!-- A comment can name an escape such as &amp;; it is not interpreted. -->
        <s:g id="mark-a">
          <s:rect y="-175e-1" fill="#1E88E5" width="1." height="1E0" x="575e-1"></s:rect>
          <s:rect y="-15.50" fill=" #43a047 " width="1." height="1E0" x="  +55.5  " />
          <s:rect y="-15.50" fill="#E53935" width="1." height="1E0" x="+057.50" />
        </s:g>
        </s:svg>
        """
        self.assertEqual(self.parse(data), self.parse())

    def test_serialization_round_trip_is_deterministic(self):
        layers = self.parse(ROOT + A + B + b"</svg>", ("mark-a", "mark-b"))
        reversed_layers = {key: dict(reversed(list(layers[key].items()))) for key in reversed(layers)}
        data = encode_answer(ENVELOPE_V1, layers)
        self.assertEqual(data, encode_answer(ENVELOPE_V1, reversed_layers))
        self.assertEqual(self.parse(data, ("mark-a", "mark-b")), layers)

    def test_utf8_xml_and_input_size_limits(self):
        padding = b" " * (MAX_SVG_BYTES - len(ANSWER))
        self.assertEqual(self.parse(ANSWER + padding), self.parse())
        for data in (
            b"", b"\xff" + ANSWER, ANSWER[:-1], ANSWER + b"<svg/>", ANSWER + padding + b" ",
            ANSWER.decode().encode("utf-16le"), ANSWER.decode().encode("utf-16be"),
            ANSWER.decode().encode("utf-16"), ANSWER.replace(b'width="160mm"', b'width="160mm" width="160mm"'),
        ):
            with self.subTest(data=data[:100]):
                self.assert_error(data, "invalid_svg")

    def test_active_xml_and_references_are_rejected(self):
        for data in (
            b'<!DOCTYPE svg SYSTEM "file:///must-not-be-opened">' + ANSWER,
            b'<!DOCTYPE svg [<!ENTITY x "57.5">]>' + ANSWER.replace(b"57.5", b"&x;"),
            b'<?xml-stylesheet href="file:///must-not-be-opened"?>' + ANSWER,
            ANSWER.replace(b"57.5", b"57.&#53;"),
            ANSWER.replace(b'fill="#e53935"', b'fill="&amp;"'),
            ANSWER.replace(A_ORIGIN, b"<![CDATA[ ]]>" + A_ORIGIN),
            b'<?xml version="1.0" encoding="ISO-8859-1"?>' + ANSWER,
        ):
            with self.subTest(data=data[:100]):
                self.assert_error(data, "unsupported_svg")

    def test_tree_and_attributes_are_explicit_allowlists(self):
        for data in (
            ANSWER.replace(b' xmlns="http://www.w3.org/2000/svg"', b""),
            ANSWER.replace(b' xmlns=', b' xmlns:other="https://example.invalid" xmlns='),
            ANSWER.replace(b"<g id=", b"<g style='opacity: 0' id="),
            ANSWER.replace(b'<rect x=', b'<rect opacity="0.1" x='),
            ANSWER.replace(b'<rect x=', b'<rect rx="0.5" x='),
            ANSWER.replace(b'<rect x=', b'<rect xml:base="file:///must-not-be-opened" x='),
            ROOT + b'<use href="file:///must-not-be-opened"/>' + A + b"</svg>",
            ROOT + b"<style>rect{display:none}</style>" + A + b"</svg>",
            ROOT + b"<script/>" + A + b"</svg>",
            ROOT + b"unexpected text" + A + b"</svg>",
            ANSWER.replace(A_ORIGIN, A_ORIGIN[:-2] + b"><g/></rect>"),
            ROOT + b"<g>" * 12 + b"</g>" * 12 + b"</svg>",
            ROOT + b"<g/>" * 33 + b"</svg>",
        ):
            with self.subTest(data=data[:100]):
                self.assert_error(data, "unsupported_svg")

    def test_transforms_rejected_but_explicit_coordinates_accepted(self):
        self.assertEqual(self.parse()["mark-a"]["origin"].center, (58, -15))
        transformed = A.replace(b'x="57.5"', b'x="47.5"').replace(b'x="55.5"', b'x="45.5"')
        matrix = transformed.replace(b'<g id="mark-a">', b'<g id="mark-a" transform="matrix(1 0 0 1 10 0)">')
        nested = transformed.replace(b'<g id="mark-a">', b'<g id="mark-a" transform="translate(5 0)"><g transform="translate(5 0)">') + b"</g>"
        for layer in (matrix, nested):
            self.assert_error(ROOT + layer + b"</svg>", "unsupported_svg")

    def test_marker_groups_and_colors_must_be_complete_and_unique(self):
        for data, markers in (
            (ROOT + A + b"</svg>", ("mark-a", "mark-b")),
            (ROOT + A + B + b"</svg>", ("mark-a",)),
            (ROOT + A + B + A + b"</svg>", ("mark-a", "mark-b")),
            (ANSWER.replace(b'id="mark-a"', b'id=" mark-a "'), ("mark-a",)),
            (ANSWER.replace(b'id="mark-a"', b'id="mark-c"'), ("mark-a",)),
            (ANSWER.replace(b' id="mark-a"', b''), ("mark-a",)),
            (ANSWER.replace(A_ORIGIN, b""), ("mark-a",)),
            (ANSWER.replace(A_ORIGIN, A_ORIGIN * 2), ("mark-a",)),
            (ANSWER.replace(b'#e53935', b'red'), ("mark-a",)),
            (ANSWER.replace(b'#e53935', b'#8e24aa'), ("mark-a",)),
        ):
            with self.subTest(data=data[:100], markers=markers):
                self.assert_error(data, "unexpected_marker", markers)

    def test_fixed_viewport_and_bounded_number_grammar(self):
        for bad_viewbox in (b"-30 -42 160 155", b"-30 -42px 160 154", b"-30,-42,160,154,", b"-30,, -42 160 154"):
            with self.subTest(viewbox=bad_viewbox):
                self.assert_error(ANSWER.replace(b"-30 -42 160 154", bad_viewbox), "invalid_svg")
        self.assert_error(ANSWER.replace(b"160mm", b"160 mm"), "invalid_svg")
        self.assert_error(ANSWER.replace(b"160mm", b"160"), "invalid_svg")
        for token in (b"NaN", b"INF", b"1e309", b"1e-309", b"0" * 65, b"57.5mm", b"5_7.5", b"57.5%", b"57.5e", b"+.", "５７".encode()):
            with self.subTest(number=token):
                self.assert_error(ANSWER.replace(b'57.5', token), "invalid_svg")

    def test_tile_size_tolerance_is_inclusive(self):
        self.parse(ANSWER.replace(b'width="1" height="1"', b'width=".98" height="1.02"'))
        for size in (b"0", b"-1", b".97999999999999999999", b"1.02000000000000000001"):
            with self.subTest(size=size):
                self.assert_error(ANSWER.replace(b'width="1" height=', b'width="' + size + b'" height='), "invalid_svg")

    def test_panel_and_overlap_checks_are_left_to_the_verifier(self):
        data = ANSWER.replace(b'x="55.5"', b'x="57.5"')
        data = data.replace(b'y="-15.5"', b'y="-.5"')  # straddles the top hinge in U
        marker = self.parse(data)["mark-a"]
        self.assertEqual(marker["origin"], marker["x-tip"])
        self.assertEqual(marker["origin"].center, (58, 0))

    def test_rect_extents_not_only_anchor_are_in_the_viewport(self):
        on_boundary = ANSWER.replace(b'x="57.5" y="-15.5"', b'x="129" y="111"')
        self.assertEqual(self.parse(on_boundary)["mark-a"]["origin"].polygon[2], (130, 112))
        for x, y in (
            (b"129.00000000000000000001", b"111"),
            (b"-30.00000000000000000001", b"111"),
            (b"129", b"-42.00000000000000000001"),
            (b"129", b"111.00000000000000000001"),
        ):
            with self.subTest(x=x, y=y):
                self.assert_error(ANSWER.replace(b'x="57.5" y="-15.5"', b'x="' + x + b'" y="' + y + b'"'), "invalid_svg")


if __name__ == "__main__":
    unittest.main()
