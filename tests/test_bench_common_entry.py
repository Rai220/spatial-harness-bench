"""The common CLI delegates to native family entry points without changing inputs."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from spatial_harness_bench import __main__ as entry

_ROOT = Path(__file__).resolve().parents[1]


def _cli(module: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


class TestCommonEntry(TestCase):
    def test_suite_and_engineering_geometry_share_the_package_entry_point(self):
        plan = _cli("spatial_harness_bench", "run", "--select", "maze", "--agent", "pi",
                    "--model", "fixture/id", "--dry-run")
        self.assertEqual(plan.returncode, 0, plan.stderr)
        self.assertIn("maze", plan.stdout)
        self.assertEqual(_cli("spatial_harness_bench", "engineering_geometry", "--help").returncode, 0)

    def test_common_help_lists_only_registered_families(self):
        result = _cli("spatial_harness_bench", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("paperfold", result.stdout)
        self.assertIn("building", result.stdout)
        self.assertNotIn("stats", result.stdout)
        self.assertEqual(_cli("spatial_harness_bench", "stats").returncode, 2)
        self.assertEqual(_cli("spatial_harness_bench", "unregistered").returncode, 2)

    def test_existing_family_help_and_error_status_match_native_entry(self):
        for tail in (("--help",), ("--not-an-option",)):
            with self.subTest(tail=tail):
                wrapped = _cli("spatial_harness_bench", "building", *tail)
                native = _cli("spatial_harness_bench.building", *tail)
                self.assertEqual(wrapped.returncode, native.returncode)
                self.assertEqual(wrapped.stdout, native.stdout)
                self.assertEqual(wrapped.stderr, native.stderr)

    def test_paperfold_generate_preserves_public_files_and_private_instance(self):
        with TemporaryDirectory(prefix="bench common ") as tmp:
            root = Path(tmp)
            for path, modules in (
                ("direct", ("spatial_harness_bench.paperfold",)),
                ("common", ("spatial_harness_bench", "paperfold")),
            ):
                result = _cli(*modules, "generate", "--task", "pf03", "--seed", "3",
                              "--public-dir", str(root / path / "public"),
                              "--private-dir", str(root / path / "private"))
                self.assertEqual(result.returncode, 0, result.stderr)
            public = tuple((root / "direct" / "public").iterdir())
            self.assertEqual(len(public), 3)
            files = tuple(p.relative_to(root / "direct") for p in public) + (Path("private/instance.json"),)
            for name in files:
                self.assertEqual((root / "common" / name).read_bytes(), (root / "direct" / name).read_bytes())

    def test_forwarding_keeps_literal_runner_tail_and_restores_argv(self):
        original = sys.argv
        tail = ["run", "--image", "local", "--", "worker with spaces", "--help", ""]
        seen = []

        def run_module(module, **kwargs):
            seen.append(sys.argv[:])
            self.assertEqual(module, "spatial_harness_bench.paperfold")
            self.assertEqual(kwargs, {"run_name": "__main__", "alter_sys": True})
            raise SystemExit(17)

        with patch.object(entry, "run_module", side_effect=run_module):
            with self.assertRaises(SystemExit) as error:
                entry.main(["paperfold", *tail])
        self.assertEqual(error.exception.code, 17)
        self.assertEqual(seen, [["spatial_harness_bench.paperfold", *tail]])
        self.assertIs(sys.argv, original)
