"""The PF07 parser validates passive syntax, not the shape of a box."""

from unittest import TestCase
from xml.etree import ElementTree as ET

from spatial_harness_bench.paperfold.pf07_svg import HingeLine, MAX_CUTS, Tab, parse_net
from spatial_harness_bench.paperfold.svg import MAX_SVG_BYTES, SVG_NS, Rect, SVGError

_LABELS = ("top", "bottom", "north", "south", "east", "west")


def _answer():
    root = ET.Element("svg", xmlns=SVG_NS, width="210mm", height="64mm", viewBox="0 0 210 64")
    groups = {name: ET.SubElement(root, "g", id=name) for name in ("faces", "hinges", "tabs", "cuts", "ink")}
    # Syntactically valid, intentionally impossible net: overlapping faces,
    # an out-of-stock coordinate and diagonal cuts must reach geometric grading.
    box = {"x": "-1", "y": "0", "width": "4", "height": "3"}
    for index, label in enumerate(_LABELS):
        ET.SubElement(groups["faces"], "rect", {"id": f"face-{index}", "data-face": label, **box})
    for step in range(1, 6):
        ET.SubElement(groups["hinges"], "line", {
            "data-parent": f"face-{step - 1}", "data-child": f"face-{step}",
            "data-angle": "-90", "data-step": str(step), "x1": "3", "y1": "2", "x2": "0", "y2": "0",
        })
    for step in range(6, 13):
        ET.SubElement(groups["tabs"], "rect", {
            "id": f"tab-{step}", "data-owner": "face-0", "data-recipient": "face-1",
            "data-angle": "90", "data-step": str(step), **box,
        })
    ET.SubElement(groups["cuts"], "line", x1="2", y1="5", x2="1", y2="4")
    for role, color in (("origin", "#e53935"), ("x-tip", "#43a047"), ("y-tip", "#1e88e5")):
        ET.SubElement(groups["ink"], "rect", {"data-role": role, "fill": color, **box})
    return root, groups


def _parse(root):
    return parse_net(ET.tostring(root), 210, 64)


class TestPF07SVG(TestCase):
    def test_preserves_directed_lines_and_leaves_geometry_to_verifier(self):
        root, _ = _answer()
        net = _parse(root)
        self.assertEqual({f.label for f in net.faces}, set(_LABELS))
        self.assertTrue(all(f.rect == Rect(-1, 0, 4, 3) for f in net.faces))
        self.assertEqual(net.hinges[0], HingeLine("face-0", "face-1", -90, 1, (3, 2), (0, 0)))
        self.assertEqual(net.tabs[-1], Tab("tab-12", "face-0", "face-1", 90, 12, Rect(-1, 0, 4, 3)))
        self.assertEqual(net.cuts, (((2, 5), (1, 4)),))
        self.assertEqual(net.ink, {role: Rect(-1, 0, 4, 3) for role in ("origin", "x-tip", "y-tip")})

    def test_group_and_instruction_order_and_numeric_spelling(self):
        root, groups = _answer()
        baseline = _parse(root)
        root[:] = list(reversed(root[:]))
        for group in groups.values():
            group[:] = list(reversed(group[:]))
        root.set("viewBox", "0,0 +2.10e2,64.0")
        root.set("height", " +.64e2mm ")
        root.set("width", "210.0mm")
        groups["ink"][0].set("fill", " #1E88E5 ")
        groups["faces"][0].set("x", "-1.000e+0")
        self.assertEqual(_parse(root), baseline)

    def test_rejects_bad_groups_counts_metadata_and_references(self):
        edits = (
            ("duplicate group", lambda r, g: g["cuts"].set("id", "faces")),
            ("wrong element count", lambda r, g: g["faces"].remove(g["faces"][0])),
            ("missing cuts", lambda r, g: g["cuts"].remove(g["cuts"][0])),
            ("duplicate label", lambda r, g: g["faces"][0].set("data-face", "bottom")),
            ("duplicate ID", lambda r, g: g["tabs"][0].set("id", "face-0")),
            ("reserved ID", lambda r, g: g["faces"][0].set("id", "faces")),
            ("bad ID", lambda r, g: g["faces"][0].set("id", "0x")),
            ("unresolved reference", lambda r, g: g["hinges"][0].set("data-parent", "unknown")),
            ("tab points to a tab", lambda r, g: g["tabs"][0].set("data-recipient", "tab-6")),
            ("duplicate step", lambda r, g: g["hinges"][0].set("data-step", "2")),
            ("angle", lambda r, g: g["tabs"][0].set("data-angle", "0")),
            ("tab step", lambda r, g: g["tabs"][0].set("data-step", "5")),
            ("ink role", lambda r, g: g["ink"][0].set("data-role", "x-tip")),
            ("ink color", lambda r, g: g["ink"][0].set("fill", "blue")),
        )
        for name, edit in edits:
            with self.subTest(name=name):
                root, groups = _answer()
                edit(root, groups)
                with self.assertRaises(SVGError):
                    _parse(root)

    def test_bounds_and_syntax_without_quantizing_geometry(self):
        root, groups = _answer()
        groups["faces"][0].set("x", "0.000019")
        self.assertEqual(next(f.rect.x for f in _parse(root).faces if f.label == "top"), 0.000019)
        for place, attr, value in (
            ("root", "viewBox", "0 0 200 64"), ("root", "width", "210px"), ("root", "height", "64"),
            ("faces", "x", "1000.00001"), ("tabs", "height", "-1"), ("faces", "width", "0"),
            ("faces", "width", "0." + "0" * 50 + "1e-308"),
            ("ink", "x", "NaN"), ("hinges", "y2", "1e309"),
        ):
            with self.subTest(attr=attr, value=value):
                root, groups = _answer()
                (root if place == "root" else groups[place][0]).set(attr, value)
                with self.assertRaises(SVGError):
                    _parse(root)

    def test_passive_input_only(self):
        for mutate in (
            lambda r, g: g["faces"][0].set("transform", "translate(2 2)"),
            lambda r, g: g["ink"][0].set("style", "fill: red"),
            lambda r, g: g["ink"][0].set("onload", "ignored"),
            lambda r, g: ET.SubElement(g["faces"][0], "g"),
            lambda r, g: setattr(g["tabs"], "text", "not whitespace"),
            lambda r, g: setattr(g["cuts"][0], "tag", "path"),
        ):
            root, groups = _answer()
            mutate(root, groups)
            with self.assertRaises(SVGError):
                _parse(root)

        root, _ = _answer()
        valid = ET.tostring(root)
        for data in (
            b"<!DOCTYPE svg []>" + valid,
            b"<?paperfold inert?>" + valid,
            valid.replace(b"face-0", b"face-&#48;"),
            valid.replace(b"<g id=\"cuts\">", b"<g id=\"cuts\"><![CDATA[ ]]>", 1),
            valid.replace(b"-1", b"\xff", 1),
            valid + b" " * MAX_SVG_BYTES,
        ):
            with self.assertRaises(SVGError):
                parse_net(data, 210, 64)

    def test_cut_segment_limit_is_not_legacy_xml_node_limit(self):
        root, groups = _answer()
        for index in range(1, MAX_CUTS):
            ET.SubElement(groups["cuts"], "line", x1="0", y1="0", x2=str(index), y2="0")
        self.assertEqual(len(_parse(root).cuts), MAX_CUTS)
        ET.SubElement(groups["cuts"], "line", x1="0", y1="0", x2="1", y2="0")
        with self.assertRaises(SVGError):
            _parse(root)
