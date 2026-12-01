"""Check the independent PF07 constructions and their integration with scoring."""

from collections import Counter
from itertools import product
import json
import unittest
from xml.etree import ElementTree as ET

from spatial_harness_bench.paperfold.pf07_audit import audit_report, enumerate_trees, solve

_NS = "{http://www.w3.org/2000/svg}"


def _task(length: int, width: int, height: int, stock_height: int) -> bytes:
    area = 2 * (length * width + length * height + width * height) + 84
    return json.dumps({
        "task": "pf07", "box": {"outside_mm": [length, width, height]},
        "stock": {"width_mm": 210, "height_mm": stock_height, "max_cut_area_mm2": area},
        "print": {"tile_centers": {"origin": [20, 4], "x-tip": [22, 4], "y-tip": [20, 6]}},
    }).encode()


def _groups(svg: bytes) -> dict[str, ET.Element]:
    return {group.attrib["id"]: group for group in ET.fromstring(svg).findall(_NS + "g")}


def _length(node: ET.Element) -> float:
    return sum(abs(float(node.attrib[k + "2"]) - float(node.attrib[k + "1"])) for k in ("x", "y"))


def _degrees(edges: list[tuple[str, str]]) -> tuple[int, ...]:
    return tuple(sorted(Counter(endpoint for edge in edges for endpoint in edge).values(), reverse=True))


class TestPF07IndependentWitness(unittest.TestCase):
    def test_literal_incidence_gives_384_trees_and_distinct_witness_graphs(self):
        trees = enumerate_trees()
        self.assertEqual(len(trees), 384)
        self.assertEqual(len(set(trees)), 384)
        for topology, degree in (("belt", (3, 2, 2, 1, 1, 1)), ("cross", (4, 2, 1, 1, 1, 1))):
            folds = _groups(solve(_task(80, 12, 28, 110), topology))["hinges"]
            self.assertEqual(_degrees([(e.attrib["data-parent"], e.attrib["data-child"]) for e in folds]), degree)

    def test_cut_outline_excludes_attached_edges_for_every_constructed_dimension(self):
        for length, width, height in product((76, 80, 84), (10, 12, 14), (26, 28, 30)):
            for topology in ("belt", "cross"):
                with self.subTest(side=(length, width, height), topology=topology):
                    parts = _groups(solve(_task(length, width, height, 110), topology))
                    material = [*parts["faces"], *parts["tabs"]]
                    area = sum(int(p.attrib["width"]) * int(p.attrib["height"]) for p in material)
                    self.assertEqual(area, 2 * (length * width + length * height + width * height) + 84)
                    self.assertEqual(len(parts["faces"]), 6)
                    self.assertEqual(len(parts["hinges"]), 5)
                    self.assertEqual(len(parts["tabs"]), 7)
                    self.assertEqual(len(parts["ink"]), 3)
                    self.assertLessEqual(len(parts["cuts"]), 128)
                    perimeter = sum(2 * (int(p.attrib["width"]) + int(p.attrib["height"])) for p in material)
                    self.assertEqual(sum(map(_length, parts["cuts"])),
                                     perimeter - 2 * (sum(map(_length, parts["hinges"])) + 42))
                    for item in material:
                        self.assertGreaterEqual(min(int(item.attrib[k]) for k in ("x", "y")), 1)
                        self.assertLessEqual(int(item.attrib["x"]) + int(item.attrib["width"]), 210)
                        self.assertLessEqual(int(item.attrib["y"]) + int(item.attrib["height"]), 64 if topology == "belt" else 110)

    def test_clearance_bound_rejects_cross_even_if_rotated(self):
        for length, width, height in product((76, 80, 84), (10, 12, 14), (26, 28, 30)):
            parts = _groups(solve(_task(length, width, height, 64), "cross"))
            faces = [face for face in parts["faces"] if face.attrib["data-face"] not in ("east", "west")]
            self.assertEqual({int(f.attrib["width"]) for f in faces}, {length})
            self.assertEqual(len({f.attrib["x"] for f in faces}), 1)
            intervals = [(int(f.attrib["y"]), int(f.attrib["height"])) for f in faces]
            low, high = min(y for y, _ in intervals), max(y + h for y, h in intervals)
            covered = {y for start, size in intervals for y in range(start, start + size)}
            self.assertEqual(covered, set(range(low, high)))
            self.assertEqual(high - low, 2 * (width + height))
            self.assertGreater(min(length, high - low), 64)

    def test_audit_allows_both_topologies_and_rejects_fixed_cross_only_on_tight_stock(self):
        report = audit_report()
        self.assertTrue(report["passed"], report)
        for name, total in (("public", 5), ("offline", 100)):
            section = report[name]
            self.assertEqual(section["cases"], total)
            self.assertEqual(section["belt_passed"], total)
            self.assertGreater(section["tight_stock"], 0)
            self.assertGreater(section["cross_passed"], 0)
            self.assertEqual(section["tight_stock"], section["cross_rejected_as_expected"])
            self.assertEqual(section["cross_passed"] + section["cross_rejected_as_expected"], total)

    def test_renaming_and_legal_sheet_translation_keep_belt_valid(self):
        from spatial_harness_bench.paperfold.task import make_instance, public_files
        from spatial_harness_bench.paperfold.verifier import verify

        case = make_instance("pf07", 0)
        source = solve(public_files(case)["task.json"])
        root = ET.fromstring(source.replace(b"face-", b"panel-").replace(b"tab-", b"flap-"))
        for node in root.iter():
            node.tag = node.tag.removeprefix(_NS)
            for attr in ("x", "y", "x1", "x2", "y1", "y2"):
                if attr in node.attrib:
                    node.set(attr, f"{float(node.attrib[attr]) + 1:g}")
        root.set("xmlns", "http://www.w3.org/2000/svg")
        altered = ET.tostring(root)
        self.assertNotEqual(altered, source)
        self.assertTrue(verify(case, altered).passed)

    def test_half_turn_and_split_cut_keep_belt_valid(self):
        from spatial_harness_bench.paperfold.task import make_instance, public_files
        from spatial_harness_bench.paperfold.verifier import verify

        case = make_instance("pf07", 0)
        source = solve(public_files(case)["task.json"])
        root = ET.fromstring(source)
        _, _, stock_width, stock_height = map(float, root.attrib["viewBox"].split())
        for node in root.iter():
            node.tag = node.tag.removeprefix(_NS)
            if node.tag == "rect":
                node.set("x", f'{stock_width - float(node.attrib["x"]) - float(node.attrib["width"]):g}')
                node.set("y", f'{stock_height - float(node.attrib["y"]) - float(node.attrib["height"]):g}')
            if node.tag == "line":
                # Reverse directed endpoints too so hinges still point +x/+y.
                for coordinate, size in (("x", stock_width), ("y", stock_height)):
                    start, end = (float(node.attrib[coordinate + k]) for k in ("1", "2"))
                    node.set(coordinate + "1", f"{size - end:g}")
                    node.set(coordinate + "2", f"{size - start:g}")
            if "data-angle" in node.attrib:
                node.set("data-angle", str(-int(node.attrib["data-angle"])))

        cuts = next(group for group in root if group.attrib["id"] == "cuts")
        line = cuts[0]
        other = ET.SubElement(cuts, "line", attrib=line.attrib.copy())
        for coordinate in ("x", "y"):
            midpoint = sum(float(line.attrib[coordinate + k]) for k in ("1", "2")) / 2
            line.set(coordinate + "2", f"{midpoint:g}")
            other.set(coordinate + "1", f"{midpoint:g}")
        root.set("xmlns", "http://www.w3.org/2000/svg")
        self.assertTrue(verify(case, ET.tostring(root)).passed)
