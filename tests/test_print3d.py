import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from spatial_harness_bench.print3d.advanced import advanced_cases
from spatial_harness_bench.print3d.basic import basic_cases
from spatial_harness_bench.print3d.case import Case


def suite(seed):
    return basic_cases(seed) + advanced_cases(seed)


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
