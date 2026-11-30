"""Standalone CLI tests, including the evaluator's public/private boundary."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from spatial_harness_bench.paperfold import __main__ as cli
from spatial_harness_bench.paperfold.reference import solve
from spatial_harness_bench.paperfold.sandbox import SandboxResult
from spatial_harness_bench.paperfold.task import make_instance

PUBLIC = {"template.svg", "task.json", "prompt.txt"}


class PaperFoldCLITests(TestCase):
    def test_generate_verify_and_no_overwrite(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            public, private = d / "input", d / "private"
            self.assertEqual(cli.main(["generate", "--task", "pf02", "--seed", "17",
                                       "--public-dir", str(public), "--private-dir", str(private)]), 0)
            self.assertEqual({p.name for p in public.iterdir()}, PUBLIC)
            self.assertEqual({p.name for p in private.iterdir()}, {"instance.json"})
            self.assertEqual((private / "instance.json").stat().st_mode & 0o777, 0o600)
            (public / "answer.svg").write_bytes(solve(make_instance("pf02", 17)))
            args = ["verify", "--instance", str(private / "instance.json"), "--answer", str(public / "answer.svg")]
            self.assertEqual(cli.main([*args, "--output", str(d / "verdict.json")]), 0)
            stored = json.loads((d / "verdict.json").read_text())
            self.assertEqual((stored["status"], stored["score"]), ("passed", 1))
            self.assertEqual(cli.main(["preview", *args[1:], "--state", "open",
                                       "--output", str(d / "open.svg")]), 0)
            rendered = (d / "open.svg").read_bytes()
            self.assertIn(b'fill="#8e24aa"', rendered)
            self.assertNotIn(b'fill="#e53935"', rendered)
            with self.assertRaises(SystemExit) as duplicate:
                cli.main([*args, "--output", str(d / "verdict.json")])
            self.assertEqual(duplicate.exception.code, 2)
            (public / "answer.svg").unlink()
            self.assertEqual(cli.main([*args, "--output", str(d / "missing.json")]), 1)
            self.assertEqual(json.loads((d / "missing.json").read_text())["code"], "missing_answer")

    def test_verify_does_not_follow_links_or_wait_on_untrusted_nonregular_files(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            public, private = root / "public", root / "private"
            cli.generate("pf01", 0, public, private)
            valid = root / "otherwise-valid.svg"
            valid.write_bytes(solve(make_instance("pf01", 0)))
            link, hardlink, fifo = (public / name for name in ("symlink", "hardlink", "pipe"))
            link.symlink_to(valid)
            hardlink.hardlink_to(valid)
            os.mkfifo(fifo)
            for path in (link, hardlink, fifo, public):
                with self.subTest(path=path):
                    output = root / f"{path.name}-result.json"
                    command = [sys.executable, "-m", "spatial_harness_bench.paperfold", "verify",
                               "--instance", str(private / "instance.json"), "--answer", str(path),
                               "--output", str(output)]
                    self.assertEqual(subprocess.run(command, timeout=4, check=False).returncode, 1)
                    row = json.loads(output.read_bytes())
                    self.assertEqual((row["status"], row["score"], row["code"]),
                                     ("agent_error", 0, "invalid_artifact"))

    def test_nested_directories_rejected_before_creation(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            public, private = d / "public", d / "public" / "private"
            with self.assertRaises(ValueError):
                cli.generate("pf01", 0, public, private)
            self.assertFalse(public.exists())

    def test_run_keeps_errors_separate_and_never_passes_private_data(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            good = solve(make_instance("pf01", 10))
            incomplete = solve(make_instance("pf01", 12))
            outcomes = [
                SandboxResult(answer=good, stdout=b"done", returncode=0, worker_seconds=0.25,
                              native_metrics={"reported_tokens": {"output_tokens": 8}}),
                SandboxResult(answer=b"<svg/>", returncode=0),
                SandboxResult(answer=incomplete, stdout=b"partial", technical_error="deadline", error_code="timeout"),
                SandboxResult(agent_error="not submitted", error_code="missing_artifact"),
            ]
            with patch.object(cli, "execute", side_effect=outcomes) as sandbox:
                report = cli.run(["fixture"], root / "run", image="local", task="pf01", seed=10, count=4)
            self.assertEqual((report["passed"], report["agent_errors"], report["technical_errors"]), (1, 2, 1))
            self.assertEqual((report["score"], report["max_score"]), (1, 3))
            self.assertEqual([row["status"] for row in report["items"]],
                             ["passed", "agent_error", "technical_error", "agent_error"])
            accepted = report["items"][0]
            self.assertEqual(accepted["schema_version"], 1)
            self.assertEqual(accepted["worker_seconds"], 0.25)
            self.assertEqual(accepted["native_metrics"], {"reported_tokens": {"output_tokens": 8}})
            timed = report["items"][2]
            self.assertIsNone(timed["native_metrics"])
            self.assertIsNone(timed["score"])
            self.assertIsNone(timed["checks"]["geometry_valid"])
            self.assertEqual(timed["unassessed"]["geometry_valid"], "timeout")
            self.assertFalse(report["items"][3]["checks"]["format_valid"])
            self.assertTrue(timed["offline_artifact_diagnostic"]["verdict"]["passed"])
            self.assertEqual((root / "run/0003/answer.svg").read_bytes(), incomplete)
            for call in sandbox.call_args_list:
                self.assertEqual(set(call.kwargs["files"]), PUBLIC)
                self.assertEqual(call.kwargs["network"], "none")
                self.assertNotIn(b"instance.json", call.kwargs["files"]["prompt.txt"])
