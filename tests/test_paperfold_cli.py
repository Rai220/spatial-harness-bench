"""Standalone CLI tests, including the evaluator's public/private boundary."""

from __future__ import annotations

from hashlib import sha256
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
                SandboxResult(answer=incomplete, stdout=b"partial", technical_error="daemon unavailable", error_code="docker"),
                SandboxResult(agent_error="not submitted", error_code="missing_artifact"),
            ]
            with patch.object(cli, "execute", side_effect=outcomes) as sandbox:
                report = cli.run(["fixture"], root / "run", image="local", task="pf01", seed=10, count=4)
            self.assertEqual((report["passed"], report["agent_errors"], report["technical_errors"]), (1, 2, 1))
            self.assertEqual((report["score"], report["max_score"]), (1, 3))
            self.assertEqual([row["status"] for row in report["items"]],
                             ["passed", "agent_error", "technical_error", "agent_error"])
            accepted = report["items"][0]
            self.assertEqual(accepted["schema_version"], 2)
            self.assertEqual(accepted["worker_seconds"], 0.25)
            self.assertEqual(accepted["native_metrics"], {"reported_tokens": {"output_tokens": 8}})
            timed = report["items"][2]
            self.assertIsNone(timed["native_metrics"])
            self.assertIsNone(timed["score"])
            self.assertIsNone(timed["checks"]["geometry_valid"])
            self.assertEqual(timed["unassessed"]["geometry_valid"], "docker")
            self.assertFalse(report["items"][3]["checks"]["format_valid"])
            self.assertTrue(timed["offline_artifact_diagnostic"]["verdict"]["passed"])
            self.assertEqual((root / "run/0003/answer.svg").read_bytes(), incomplete)
            for call in sandbox.call_args_list:
                self.assertEqual(set(call.kwargs["files"]), PUBLIC)
                self.assertEqual(call.kwargs["network"], "none")
                self.assertNotIn(b"instance.json", call.kwargs["files"]["prompt.txt"])

    def test_budget_stops_are_graded_and_never_credit_a_partial_artifact(self):
        reasons = ["timeout", "oom", "output_limit", "turn_limit", "request_limit", "cost_limit",
                   "timeout", "timeout", "timeout"]
        with TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            good = solve(make_instance("pf01", 0))
            image = "sha256:" + 64 * "a"
            written = solve(make_instance("pf01", 1))
            terminal = {"event_type": "turn.failed", "normalized_reason": "output_limit",
                        "reported_error_code": "max_tokens"}
            outcomes = [SandboxResult(answer=good, image_id=image, returncode=0)]
            for reason in reasons:
                outcomes.append(SandboxResult(budget_reason=reason, answer=written if reason == "timeout" else None,
                                              native_terminal=terminal if reason == "output_limit" else None))
            with patch.object(cli, "execute", side_effect=outcomes):
                report = cli.run(["fixture", "--ordinary-flag"], root, image="image:tag", task="pf01", seed=0,
                                 count=10, timeout=12, model_id="example-model", native_agent="codex",
                                 harness_version="1.2", provider_label="OpenRouter",
                                 request_limit=24, request_limit_exit_code=79)
            self.assertEqual((report["total"], report["passed"], report["score"], report["max_score"]), (10, 1, 1, 10))
            self.assertEqual((report["pass_rate_planned"], report["pass_rate_graded"]), (0.1, 0.1))
            self.assertEqual((report["budget_exhausted"], report["agent_errors"], report["technical_errors"]), (9, 0, 0))
            self.assertEqual([row["budget_reason"] for row in report["items"][1:]], reasons)
            timed = report["items"][1]
            self.assertEqual(timed["score"], 0)
            self.assertTrue(all(value is None for value in timed["checks"].values()))
            self.assertTrue(timed["offline_artifact_diagnostic"]["verdict"]["passed"])
            self.assertEqual(timed["answer_sha256"], sha256(written).hexdigest())
            self.assertEqual(json.loads((root / "0004/native_terminal.json").read_bytes()), terminal)

            manifest = json.loads((root / "manifest.json").read_bytes())
            self.assertEqual(manifest["argv"], ["fixture", "--ordinary-flag"])
            self.assertEqual(manifest["model_id"], "example-model")
            self.assertEqual(manifest["harness_version"], "1.2")
            self.assertEqual(manifest["provider_label"], "OpenRouter")
            self.assertEqual(manifest["budget_policy"], "strict_stop_no_artifact_credit")
            self.assertRegex(manifest["verifier_sha256"], "^[0-9a-f]{64}$")
            self.assertEqual(manifest["limits"]["sandbox"]["worker_seconds"], 12)
            self.assertEqual(manifest["limits"]["declared_harness"]["requests"], 24)
            self.assertEqual(manifest["items"][0]["image_id"], image)
            self.assertEqual(manifest["items"][0]["input_sha256"]["task.json"],
                             sha256((root / "0001/task.json").read_bytes()).hexdigest())
            self.assertEqual(manifest["items"][0]["answer_sha256"], sha256(good).hexdigest())

    def test_all_stays_v0_when_window_variant_is_available(self):
        with TemporaryDirectory() as temp, patch.object(
            cli, "execute", return_value=SandboxResult(agent_error="not submitted", error_code="missing_artifact")
        ):
            root = Path(temp)
            v0 = cli.run(["fixture"], root / "v0", image="local", task="all", seed=0, count=1)
            split = cli.run(["fixture"], root / "window", image="local", task="pf02-window", seed=0, count=2)
            self.assertEqual([(row["case"], row["seed"]) for row in v0["items"]], [("pf01", 0), ("pf02", 0)])
            self.assertEqual([(row["case"], row["seed"]) for row in split["items"]],
                             [("pf02-window", 0), ("pf02-window", 1)])
            spec = json.loads((root / "window" / "0001" / "task.json").read_bytes())
            self.assertEqual(spec["schema_version"], 2)
            self.assertEqual(spec["requirements"][-1]["state"], "open")
            self.assertIn("anchor_window", spec["requirements"][-1])
