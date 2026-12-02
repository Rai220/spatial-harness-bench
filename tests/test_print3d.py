from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from spatial_harness_bench.print3d.tasks import cases as suite
from spatial_harness_bench.print3d.case import Case


class Drawings(unittest.TestCase):
    def test_seed_and_public_inputs(self):
        cases = suite(17)
        self.assertEqual(cases, suite(17))
        self.assertEqual([case.level for case in cases], list(range(1, 11)))
        for case, other in zip(cases, suite(39)):
            with self.subTest(level=case.level):
                self.assertNotEqual(case.instructions(), other.instructions())
                self.assertNotEqual(case.reference, other.reference)
                self.assertNotEqual(case.mutant, case.reference)
                self.assertNotIn(case.reference, case.instructions())
                self.assertIn("model.scad", case.instructions())

    def test_fabrication_tooling_seed_and_numbering(self):
        first = suite(17, tooling=True)
        second = suite(39, tooling=True)
        self.assertEqual([case.level for case in first], list(range(1, 11)))
        self.assertEqual(len({case.name for case in first}), 10)
        for case, different in zip(first, second, strict=True):
            with self.subTest(level=case.level):
                self.assertEqual([case], suite(17, case.level, tooling=True))
                self.assertNotEqual(case.instructions(), different.instructions())
                self.assertNotEqual(case.reference, case.mutant)

    def test_bayonet_matches_frozen_contact_survey(self):
        from spatial_harness_bench.print3d.fabrication.bayonet_contact import other_mutant

        seed = 787872996
        part, = suite(seed, 10, tooling=True)
        for text, digest in (
            (part.instructions(), "e10e1705fd7d4e04d9eb1f2740a2cb9114b021166844c1199b6bfd4909b6384b"),
            (part.reference, "b4636630e4ed5f12a6008e1ff3e685e2411193b115e57b85a2c6d78c788482dd"),
            (part.mutant, "6f877044da0e37ef3ce759f2d5bf12a3c27a665cbf9a70bd17a5303e5d1ed3ea"),
            (other_mutant(seed), "8d03afa9d13d85d3950319927dbda35f009fae13a4498289e97bb640a4f408af"),
        ):
            self.assertEqual(sha256(text.encode()).hexdigest(), digest)

    def test_third_view_resolves_a_depth_reflection(self):
        # Recover only from the supplied manufacturing drawing and its catalogue.
        # All projected creases must be covered by ink; these necessary conditions
        # alone suffice to leave one height field.
        for seed in (17, 39):
            with self.subTest(seed=seed):
                prompt = suite(seed, 1)[0].prompt
                levels = tuple(map(int, re.search(r"высот Z = ([\d, ]+) мм", prompt)[1].split(", ")))
                sheet = ET.fromstring(prompt[prompt.index("<svg"):])
                paths = sheet.findall("{*}path")
                bars = sorted((float(x), float(width) / 10) for path in paths
                              for x, width in re.findall(r"^M([\d.]+),[\d.]+h([\d.]+)m", path.get("d", "")))
                self.assertEqual(len(bars), 3)
                views = []
                for i, (left, scale) in enumerate(bars):
                    right = bars[i + 1][0] if i + 1 < len(bars) else float("inf")
                    segments = []
                    for path in paths:
                        if path.get("stroke") != "black" or (i == 0 and "stroke-dasharray" in path.attrib):
                            continue
                        for raw in re.findall(r"M([\d.]+),([\d.]+)L([\d.]+),([\d.]+)", path.get("d")):
                            x, y, X, Y = map(float, raw)
                            if left <= min(x, X) and max(x, X) < right:
                                segments.append(((x, y), (X, Y)))
                    bottom = max(y for line in segments for _, y in line)
                    views.append([tuple(((x - left) / scale, (bottom - y) / scale) for x, y in line)
                                  for line in segments])
                plan, front, side = views
                width, depth = (max(p[k] for line in plan for p in line) for k in (0, 1))
                rim = max(z for line in front for _, z in line)
                xy = [(i * width / 4, j * depth / 4) for j in range(5) for i in range(5)]

                def covered(lines, a, b):
                    if a == b:
                        return True
                    for (x, y), (X, Y) in lines:
                        if all(abs((X - x) * (v - y) - (Y - y) * (u - x)) < 1e-6
                               and min(x, X) <= u <= max(x, X) and min(y, Y) <= v <= max(y, Y)
                               for u, v in (a, b)):
                            return True
                    return False

                edges = [(a, b) for a, b in combinations(range(25), 2)
                         if max(abs(a % 5 - b % 5), abs(a // 5 - b // 5)) == 1 and covered(plan, xy[a], xy[b])]
                domains = [(rim,) if i % 5 in (0, 4) or i // 5 in (0, 4) else levels for i in range(25)]
                allowed = defaultdict(list)
                for a, b in edges:
                    pairs = {(u, v) for u, v in product(domains[a], domains[b])
                             if all(covered(lines, (xy[a][k], u), (xy[b][k], v))
                                    for k, lines in enumerate((front, side)))}
                    allowed[b].append((a, pairs))
                partial = [()]
                for i, domain in enumerate(domains):
                    partial = [row + (z,) for row in partial for z in domain
                               if all((row[j], z) in pairs for j, pairs in allowed[i])]
                self.assertEqual(len(partial), 1)
                roof, = partial
                reflect = [5 * (4 - i // 5) + i % 5 for i in range(25)]
                twin = tuple(roof[j] for j in reflect)
                self.assertNotEqual(roof, twin)
                self.assertEqual(set(edges), {tuple(sorted((reflect[a], reflect[b]))) for a, b in edges})

                def projected(heights, k):
                    return {tuple(sorted(((xy[a][k], heights[a]), (xy[b][k], heights[b])))) for a, b in edges}

                self.assertEqual(projected(roof, 0), projected(twin, 0))
                self.assertNotEqual(projected(roof, 1), projected(twin, 1))

    def test_lamp_panels_agree_on_a_closed_measured_shell(self):
        for seed in (17, 39):
            with self.subTest(seed=seed):
                prompt = suite(seed, 2)[0].prompt
                panels = re.search(r"Наружные панели \(три вершины каждой\): ([A-Z ]+)\.", prompt)[1].split()
                incidence = Counter("".join(sorted(edge)) for panel in panels for edge in combinations(panel, 2))
                measured = dict(re.findall(r"\b([A-Z]{2})=(\d+)\b", prompt))
                self.assertEqual(set(incidence), set(measured))
                self.assertEqual(set(incidence.values()), {2})
                for panel in panels:
                    a, b, c = (int(measured["".join(sorted(edge))]) for edge in combinations(panel, 2))
                    self.assertGreater(4 * a * b, (a + b - c) ** 2, f"degenerate panel {panel}")
                vertices = set("".join(panels))
                self.assertEqual(len(vertices) - len(incidence) + len(panels), 2)

    def test_sculpture_seed_that_exhausts_random_partitions(self):
        from spatial_harness_bench.print3d.parts import puzzle

        case = suite(13625038094923460470, 8)[0]
        # Decode the submitted orientations and all three views from the public
        # instructions. They must determine the exact piece sent to the grader.
        labels = {}
        rows = re.findall(r"^[.A-F]{4,5}$", case.prompt, re.M)
        self.assertEqual(len(rows), 12)
        for i, row in enumerate(rows):
            for col, label in enumerate(row):
                if label != ".":
                    xyz = ((col, 0, 3 - i) if i < 4 else
                           (4, col, 7 - i) if i < 8 else (col, 11 - i, 3))
                    self.assertEqual(labels.setdefault(xyz, label), label)
        placements = []
        for tag, record in re.findall(r"^([A-E]) = ([0-9 ]+)$", case.prompt, re.M):
            shape = [tuple(map(int, voxel)) for voxel in record.split()]
            wanted = puzzle.mask(p for p, label in labels.items() if label == tag)
            placements.append(puzzle.place(puzzle.orientations(shape), wanted, puzzle.mask(labels) ^ wanted))
        self.assertEqual(len(placements), 5)
        solutions, visits = puzzle.solve(placements)
        self.assertLess(visits, 20000)
        pitch = int(re.search(r"шаг (\d+) мм", case.prompt)[1])
        starts = re.findall(r"translate\(\[(\d+),(\d+),(\d+)\]\)", case.reference)
        ref = {tuple(int(n) // pitch for n in point) for point in starts}
        self.assertTrue(ref)
        self.assertEqual(solutions, {puzzle.mask(ref)})
        self.assertNotEqual(case.mutant, case.reference)


@unittest.skipUnless(all(shutil.which(tool) for tool in ("openscad", "bwrap", "prlimit"))
                     and all(importlib.util.find_spec(mod) for mod in ("manifold3d", "numpy")),
                     "requires the Linux print3d renderer and Python extra")
class MeshGrading(unittest.TestCase):
    def test_file_harness_and_offline_regrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmd = [sys.executable, "-m", "spatial_harness_bench.print3d",
                   "--level", "1", "--seed", "17"]
            source = suite(17)[0].reference
            adapter = ("import sys; from pathlib import Path; "
                       "assert 'model.scad' in sys.stdin.read(); "
                       f"Path('model.scad').write_text({source!r})")
            run = root / "run"
            regrade = root / "regrade"
            subprocess.run([*cmd, "--output", str(run), "--", sys.executable, "-c", adapter],
                           check=True, capture_output=True)
            subprocess.run([*cmd, "--grade", str(run / "01/room/model.scad"),
                            "--output", str(regrade)], check=True, capture_output=True)
            first = json.loads((run / "01/result.json").read_text())
            second = json.loads((regrade / "01/result.json").read_text())
            self.assertEqual(first, second)
            self.assertEqual(second["score"], 1)

    def test_tooling_cli_grades_the_selected_workshop_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            part = suite(787872996, 10, tooling=True)[0]
            submission = directory / "model.scad"
            submission.write_text(part.reference)
            cmd = [sys.executable, "-m", "spatial_harness_bench.print3d", "--seed", "787872996", "--level", "10",
                   "--tooling", "--grade", str(submission), "--output", str(directory / "result")]
            result = json.loads(subprocess.check_output(cmd))
            self.assertEqual(result["mode"], "tooling")
            self.assertEqual(result["version"], 5)
            self.assertEqual(result["levels"], {"10": 1})
            level = json.loads((directory / "result" / "10" / "result.json").read_text())
            self.assertEqual((level["mode"], level["version"]), ("tooling", 5))

    def test_fabrication_tooling_controls(self):
        from spatial_harness_bench.print3d.grade import grade

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / "model.scad"
            for case in suite(3510498495, tooling=True):
                for program, expected in ((case.reference, 1), (case.mutant, 0)):
                    with self.subTest(level=case.level, expected=expected):
                        source.write_text(program)
                        result = grade(case, source, directory)
                        self.assertIn("extra_mm3", result)
                        self.assertEqual(result["score"], expected)

    def test_workshop_drawings_and_spatial_errors(self):
        from spatial_harness_bench.print3d.grade import grade

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in (17, 39):
                for case in suite(seed):
                    for source, expected in [(case.reference, 1), (case.mutant, 0)]:
                        with self.subTest(level=case.level, seed=seed, expected=expected):
                            part = root / "submission.scad"
                            part.write_text(source)
                            result = grade(case, part, root)
                            self.assertIn("extra_mm3", result, result)
                            self.assertEqual(result["score"], expected, result)

    def test_exact_slabs_at_inclusive_volume_limit(self):
        from spatial_harness_bench.print3d.grade import grade

        # All coordinates, including one binary32 step at the far face, survive STL export exactly.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = out / "model.scad"
            for origin, delta, expected in (
                (0, 0.125 - 2**-21, 1), (0, 0.125, 1), (0, 0.125 + 2**-21, 0), (65, 0.125, 1),
            ):
                with self.subTest(origin=origin, delta=delta):
                    reference = f"translate([{origin},{origin},{origin}]) cube(4);"
                    source.write_text(f"translate([{origin + delta},{origin},{origin}]) cube(4);")
                    result = grade(Case(1, "slabs", "", reference, "", tolerance=2), source, out)
                    self.assertEqual(result["score"], expected)
                    for key in ("missing_mm3", "extra_mm3"):
                        self.assertAlmostEqual(result[key], 16 * delta, delta=1e-12)

    def test_accepts_alternative_construction_and_measures_small_volume(self):
        from spatial_harness_bench.print3d.grade import grade

        case = Case(1, "box", "", "cube([2,2,2]);", "")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            part = out / "model.scad"
            part.write_text("union(){cube([1,2,2]); translate([1,0,0]) cube([1,2,2]);}")
            self.assertEqual(grade(case, part, out)["score"], 1)
            part.write_text("cube([1,2,2]);")
            self.assertAlmostEqual(grade(case, part, out)["missing_mm3"], 4)
            part.write_text("translate([0.1,0,0]) cube([2,2,2]);")
            shifted = grade(Case(1, "box", "", case.reference, "", tolerance=0.41), part, out)
            self.assertEqual(shifted["score"], 1)
            self.assertAlmostEqual(shifted["extra_mm3"], 0.4, places=5)
            part.write_text("cube(2); translate([3,0,0]) cube(1);")
            self.assertEqual(grade(case, part, out)["score"], 0)
            part.write_text("invalid output")
            self.assertEqual(grade(case, part, out)["score"], 0)
            part.unlink()
            part.symlink_to("/etc/passwd")
            self.assertEqual(grade(case, part, out)["score"], 0)
