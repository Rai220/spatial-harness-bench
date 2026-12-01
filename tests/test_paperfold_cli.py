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
from spatial_harness_bench.paperfold.pf03_audit import solve as solve_dart
from spatial_harness_bench.paperfold.pf04_audit import solve as solve_box
from spatial_harness_bench.paperfold.pf05_audit import solve as solve_gadget
from spatial_harness_bench.paperfold.pf06_audit import solve as solve_crane
from spatial_harness_bench.paperfold.pf07_audit import solve as solve_construction
from spatial_harness_bench.paperfold.reference import solve
from spatial_harness_bench.paperfold.sandbox import SandboxResult
from spatial_harness_bench.paperfold.task import make_instance

PUBLIC = {"template.svg", "task.json", "prompt.txt"}


class PaperFoldCLITests(TestCase):
    def test_gateway_retry_reuses_inputs_and_keeps_only_final_answer(self):
        failed = SandboxResult(answer=b"unfinished", technical_error="provider unavailable",
                               error_code="provider_error")
        success = SandboxResult(answer=solve(make_instance("pf01", 10)), returncode=0)
        with TemporaryDirectory() as tmp, patch.object(cli, "execute", side_effect=[failed, success]) as launch, \
                patch.dict(os.environ, SPATIAL_GATEWAY_RETRIES="1"), patch("spatial_harness_bench.gateway.sleep"):
            out = Path(tmp) / "results"
            report = cli.run(["fixture"], out, image="local", task="pf01", seed=10)
            self.assertEqual(launch.call_args_list[0], launch.call_args_list[1])
            self.assertEqual((report["items"][0]["attempts"], report["score"]), (2, 1))
            self.assertEqual((out / "0001/answer.svg").read_bytes(), success.answer)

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

    def test_pf03_public_files_and_distinct_views_through_cli(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            public, private = root / "public", root / "private"
            self.assertEqual(cli.main(["generate", "--task", "pf03", "--seed", "0",
                                       "--public-dir", str(public), "--private-dir", str(private)]), 0)
            self.assertEqual(set(p.name for p in public.iterdir()), PUBLIC)
            answer = solve_dart((public / "task.json").read_bytes())
            path = root / "answer.svg"
            path.write_bytes(answer)
            files = ["--instance", str(private / "instance.json"), "--answer", str(path)]
            self.assertEqual(cli.main(["verify", *files, "--output", str(root / "verdict.json")]), 0)
            checks = json.loads((root / "verdict.json").read_bytes())["checks"]
            self.assertTrue(checks["visibility_top_correct"] and checks["visibility_bottom_correct"])
            self.assertNotIn("visibility_closed_correct", checks)
            for view, expected, hidden in (("top", b"#e53935", b"#8e24aa"), ("bottom", b"#8e24aa", b"#e53935")):
                out = root / f"{view}.svg"
                self.assertEqual(cli.main(["preview", *files, "--state", view, "--output", str(out)]), 0)
                self.assertIn(expected, out.read_bytes())
                self.assertNotIn(hidden, out.read_bytes())
            with patch.object(cli, "execute", return_value=SandboxResult(answer=answer, returncode=0)) as worker:
                report = cli.run(["fixture"], root / "run", image="local", task="pf03", seed=0)
                self.assertEqual(report["passed"], 1)
                self.assertEqual(set(worker.call_args.kwargs["files"]), PUBLIC)
                manifest = json.loads((root / "run/manifest.json").read_bytes())
                self.assertNotEqual(manifest["verifier_sha256"], cli._verifier_fingerprint("pf02"))

    def test_pf04_seam_grade_and_preview_through_cli(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            public, private = root / "public", root / "private"
            self.assertEqual(cli.main(["generate", "--task", "pf04", "--seed", "2",
                                       "--public-dir", str(public), "--private-dir", str(private)]), 0)
            self.assertEqual(set(f.name for f in public.iterdir()), PUBLIC)
            answer = solve_box((public / "task.json").read_bytes())
            path = root / "answer.svg"
            path.write_bytes(answer)
            files = ["--instance", str(private / "instance.json"), "--answer", str(path)]
            self.assertEqual(cli.main(["verify", *files, "--output", str(root / "verdict.json")]), 0)
            verdict = json.loads((root / "verdict.json").read_bytes())
            self.assertTrue(verdict["checks"]["seam_position_correct"])
            self.assertTrue(verdict["checks"]["seam_tangent_correct"])
            self.assertAlmostEqual(verdict["seam_measurements"]["gap_mm"], 0)
            preview = root / "seam.svg"
            self.assertEqual(cli.main(["preview", *files, "--state", "seam", "--output", str(preview)]), 0)
            self.assertIn(b'id="east-ink"', preview.read_bytes())
            self.assertIn(b'id="bottom-ink"', preview.read_bytes())

    def test_pf05_complete_pair_and_three_preview_views(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            def solve_worker(**kwargs):
                files = kwargs["files"]
                self.assertEqual(set(files), PUBLIC)
                return SandboxResult(answer=solve_gadget(files["task.json"]), returncode=0)

            with patch.object(cli, "execute", side_effect=solve_worker):
                report = cli.run(["fixture"], root / "run", image="local", task="pf05", seed=0, pairs=1)
            self.assertEqual(report["passed"], 2)
            for i, hidden in enumerate((True, False), 1):
                folder = root / f"run/{i:04d}"
                for view in ("aperture-a", "aperture-b", "reveal"):
                    dest = folder / f"{view}.svg"
                    self.assertEqual(cli.main(["preview", "--instance", str(folder / "instance.json"),
                                               "--answer", str(folder / "answer.svg"), "--state", view,
                                               "--output", str(dest)]), 0)
                    text = dest.read_bytes()
                    self.assertEqual(b"#e53935" not in text, hidden and view == "aperture-b")

    def test_pf07_net_preview_and_narrow_stock_grade_through_cli(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            public, private = root / "public", root / "private"
            self.assertEqual(cli.main(["generate", "--task", "pf07", "--seed", "0",
                                       "--public-dir", str(public), "--private-dir", str(private)]), 0)
            self.assertEqual(set(p.name for p in public.iterdir()), PUBLIC)
            spec = (public / "task.json").read_bytes()
            for topology, expected in (("belt", 0), ("cross", 1)):
                path = root / f"{topology}.svg"
                path.write_bytes(solve_construction(spec, topology))
                argv = ["--instance", str(private / "instance.json"), "--answer", str(path)]
                result = root / f"{topology}.json"
                self.assertEqual(cli.main(["verify", *argv, "--output", str(result)]), expected)
                if topology == "cross":
                    self.assertEqual(json.loads(result.read_bytes())["codes"], ["outside_stock"])
                else:
                    preview = root / "net.svg"
                    self.assertEqual(cli.main(["preview", *argv, "--state", "net", "--output", str(preview)]), 0)
                    self.assertIn(b'viewBox="0 0 210 64"', preview.read_bytes())

    def test_group_selection_keeps_v0_and_separates_fingerprints(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(cli, "execute", return_value=SandboxResult(answer=b"<bad/>")):
                for label, expected in (("all", ("pf01", "pf02")), ("pf07,pf03", ("pf07", "pf03")),
                                        ("spatial", ("pf03", "pf04", "pf05", "pf06", "pf07"))):
                    with self.subTest(label=label):
                        folder = root / label
                        report = cli.run(["fixture"], folder, image="unused", task=label, seed=0, count=1)
                        self.assertEqual(tuple(row["case"] for row in report["items"]), expected)
                        manifest = json.loads((folder / "manifest.json").read_bytes())
                        if label == "all":
                            self.assertNotIn("verifier_sha256_by_task", manifest)
                        else:
                            self.assertEqual(set(manifest["verifier_sha256_by_task"]), set(expected))
            self.assertEqual(set(cli._task_selection("suite")), set(cli.SUPPORTED_TASKS))
            with self.assertRaises(ValueError):
                cli.run(["fixture"], root / "dupe", image="unused", task="pf05,pf05", seed=0)
            with self.assertRaises(ValueError):
                cli.run(["fixture"], root / "bad-pairs", image="unused", task="pf05,pf06", seed=0, pairs=1)
            self.assertFalse((root / "dupe").exists())
            self.assertFalse((root / "bad-pairs").exists())

    def test_pf06_private_format_and_color_preview(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            public, private = root / "public", root / "private"
            self.assertEqual(cli.main(["generate", "--task", "pf06", "--seed", "0",
                                       "--public-dir", str(public), "--private-dir", str(private)]), 0)
            self.assertEqual(set(p.name for p in public.iterdir()), PUBLIC)
            paint = root / "answer.svg"
            paint.write_bytes(solve_crane((public / "task.json").read_bytes()))
            args = ["--instance", str(private / "instance.json"), "--answer", str(paint)]
            self.assertEqual(cli.main(["verify", *args, "--output", str(root / "verdict.json")]), 0)
            verdict = json.loads((root / "verdict.json").read_bytes())
            self.assertEqual(set(verdict["color_measurements"]), {"petal-back", "final-front", "final-rear"})
            self.assertEqual(cli.main(["preview", *args, "--state", "closed-base", "--output", str(root / "view.svg")]), 0)
            self.assertTrue((root / "view.svg").is_file())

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

    def test_interruption_between_attempts_preserves_manifest_and_completed_result(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            good = solve(make_instance("pf01", 0))
            image = "sha256:" + 64 * "a"
            initial = []
            manifest_path = root / "manifest.json"

            def execute(**_kwargs):
                if initial:
                    raise KeyboardInterrupt
                initial.append(json.loads(manifest_path.read_bytes()) if manifest_path.exists() else None)
                return SandboxResult(answer=good, image_id=image, returncode=0)

            with patch.object(cli, "execute", side_effect=execute), self.assertRaises(KeyboardInterrupt):
                cli.run(["fixture"], root, image="local", task="pf01", seed=0, count=2, timeout=123,
                        model_id="model-v1", harness_version="fixture-1", request_limit=24)
            first = json.loads((root / "0001/result.json").read_bytes())
            self.assertEqual(first["status"], "passed")
            self.assertEqual((root / "0001/answer.svg").read_bytes(), good)
            self.assertFalse((root / "0002/result.json").exists())
            self.assertFalse((root / "result.json").exists())
            self.assertIsNotNone(initial[0], "configuration must be readable before the first execute()")
            manifest = json.loads(manifest_path.read_bytes())
            self.assertEqual((manifest["planned"], manifest["completed"]), (2, 1))
            self.assertEqual(manifest["argv"], ["fixture"])
            self.assertEqual(manifest["limits"]["sandbox"]["worker_seconds"], 123)
            self.assertEqual(manifest["limits"]["declared_harness"]["requests"], 24)
            self.assertEqual(manifest["model_id"], "model-v1")
            self.assertEqual(manifest["harness_version"], "fixture-1")
            self.assertRegex(manifest["runner_sha256"], "^[0-9a-f]{64}$")
            self.assertRegex(manifest["verifier_sha256"], "^[0-9a-f]{64}$")
            self.assertEqual(manifest["items"][0]["input_sha256"], first["input_sha256"])
            self.assertEqual(manifest["items"][0]["answer_sha256"], sha256(good).hexdigest())
            self.assertEqual(manifest["items"][0]["image_id"], image)
            self.assertEqual(manifest_path.stat().st_mode & 0o777, 0o600)
            initial_manifest = initial[0]
            self.assertEqual(initial_manifest["items"], [])
            self.assertEqual(initial_manifest["completed"], 0)
            self.assertEqual({k: v for k, v in manifest.items() if k not in ("items", "completed")},
                             {k: v for k, v in initial_manifest.items() if k not in ("items", "completed")})

    def test_interruption_during_index_update_keeps_last_good_snapshot(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            manifest_path = root / "manifest.json"
            good = solve(make_instance("pf01", 0))
            replace = os.replace

            def interrupted(src, dest):
                if dest == manifest_path and manifest_path.exists():
                    raise KeyboardInterrupt
                replace(src, dest)

            with (patch.object(cli, "execute", return_value=SandboxResult(answer=good)),
                  patch.object(cli.os, "replace", side_effect=interrupted), self.assertRaises(KeyboardInterrupt)):
                cli.run(["fixture"], root, image="local", task="pf01", seed=0)
            manifest = json.loads(manifest_path.read_bytes())
            self.assertEqual((manifest["planned"], manifest["completed"], manifest["items"]), (1, 0, []))
            # The committed per-attempt result is authoritative even if the next index update was interrupted.
            item = json.loads((root / "0001/result.json").read_bytes())
            self.assertEqual((item["status"], item["answer_sha256"]), ("passed", sha256(good).hexdigest()))
            self.assertFalse((root / "result.json").exists())
            self.assertEqual(list(root.glob(".manifest.json.*")), [])

    def test_pairs_cli_uses_even_seed_and_completes_both_arms(self):
        with (TemporaryDirectory() as temp,
              patch.object(cli, "execute", return_value=SandboxResult(answer=b"<svg/>")),
              patch.object(cli, "randbits", return_value=11)):
            root = Path(temp)
            for name, seed_args, expected_start in (("explicit", ["--seed", "8"], 8), ("automatic", [], 22)):
                with self.subTest(name=name):
                    folder = root / name
                    self.assertEqual(cli.main(["run", "--task", "pf02-window", "--pairs", "2", *seed_args,
                                               "--image", "local", "--output", str(folder), "--", "fixture"]), 1)
                    manifest = json.loads((folder / "manifest.json").read_bytes())
                    summary = json.loads((folder / "result.json").read_bytes())
                    self.assertEqual(manifest["pair_count"], 2)
                    self.assertEqual(summary["pair_count"], 2)
                    self.assertEqual((manifest["planned"], manifest["completed"]), (4, 4))
                    self.assertEqual([r["seed"] for r in summary["items"]], list(range(expected_start, expected_start + 4)))

    def test_invalid_pairs_rejected_before_staging_or_execution(self):
        with TemporaryDirectory() as temp, patch.object(cli, "execute") as execute:
            root = Path(temp) / "run"
            options = (
                {"task": "pf02-window", "seed": 1, "pairs": 1},
                {"task": "pf02-window", "seed": 0, "pairs": 0},
                {"task": "pf02-window", "seed": 0, "pairs": 51},
                {"task": "pf02", "seed": 0, "pairs": 1},
                {"task": "pf02-window", "seed": 0, "pairs": 1, "count": 2},
                {"task": "pf02-window", "seed": cli.MAX_SEED - 1, "pairs": 2},
            )
            for kwargs in options:
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    cli.run(["fixture"], root, image="local", **kwargs)
                self.assertFalse(root.exists())
            execute.assert_not_called()

    def test_edge_pairs_can_start_on_random_aligned_block(self):
        with TemporaryDirectory() as temp, patch.object(cli, "randbits", return_value=127):
            root = Path(temp) / "edge"
            expected_depths = []
            closed_b = []

            def execute(**payload):
                self.assertEqual(set(payload["files"]), PUBLIC)
                task = json.loads(payload["files"]["task.json"])
                self.assertEqual((task["task"], task["schema_version"]), ("pf02-edge", 3))
                self.assertNotIn("top_tip_depths", task)
                closed_b.append(task["requirements"][2]["visible"])
                top = next(panel for panel in task["panels"] if panel["id"] == "top")
                expected_depths.append(tuple(-y for _, y in top["polygon_U"][2:]))
                return SandboxResult(agent_error="fixture has no submission", error_code="missing_artifact")

            with patch.object(cli, "execute", side_effect=execute):
                self.assertEqual(cli.main(["run", "--task", "pf02-edge", "--pairs", "4", "--image", "fixture",
                                           "--output", str(root), "--", "fixture"]), 1)
            m = json.loads((root / "manifest.json").read_bytes())
            self.assertEqual((m["seed"], m["pair_count"], m["completed"]), (1016, 4, 8))
            self.assertEqual(closed_b, [False, True] * 4)
            self.assertEqual(len(set(expected_depths)), 4)
            for left, right in zip(expected_depths[::2], expected_depths[1::2], strict=True):
                self.assertEqual(left, right)

    def test_band_pairs_share_fraction_goal_and_shift_the_surveyed_edge(self):
        with TemporaryDirectory() as temp, patch.object(cli, "randbits", return_value=615):
            root = Path(temp) / "band"
            specs = []

            def execute(**payload):
                specs.append(json.loads(payload["files"]["task.json"]))
                return SandboxResult(agent_error="fixture has no submission", error_code="missing_artifact")

            with patch.object(cli, "execute", side_effect=execute):
                self.assertEqual(cli.main(["run", "--task", "pf02-band", "--pairs", "1", "--image", "fixture",
                                           "--output", str(root), "--", "fixture"]), 1)
            manifest = json.loads((root / "manifest.json").read_bytes())
            self.assertEqual((manifest["seed"], manifest["pair_count"], manifest["completed"]), (1230, 1, 2))
            self.assertEqual(specs[0]["requirements"], specs[1]["requirements"])
            self.assertEqual(specs[0]["requirements"][2]["origin_visible_fraction_range"], [0.45, 0.55])
            tips = []
            for spec in specs:
                self.assertEqual((spec["task"], spec["schema_version"]), ("pf02-band", 4))
                self.assertNotIn("top_tip_depths", spec)
                top = next(p for p in spec["panels"] if p["id"] == "top")
                tips.append([(-y) for _, y in top["polygon_U"][2:]])
            self.assertEqual(tips[1], [d + 1 for d in tips[0]])

    def test_area_pairs_share_template_but_change_the_closed_target(self):
        with TemporaryDirectory() as temp, patch.object(cli, "randbits", return_value=615):
            root = Path(temp) / "area"
            inputs = []

            def execute(**payload):
                inputs.append(payload["files"])
                return SandboxResult(agent_error="fixture has no submission", error_code="missing_artifact")

            with patch.object(cli, "execute", side_effect=execute):
                self.assertEqual(cli.main(["run", "--task", "pf02-area", "--pairs", "1", "--image", "fixture",
                                           "--output", str(root), "--", "fixture"]), 1)
            manifest = json.loads((root / "manifest.json").read_bytes())
            self.assertEqual((manifest["seed"], manifest["pair_count"], manifest["completed"]), (1230, 1, 2))
            self.assertEqual(inputs[0]["template.svg"], inputs[1]["template.svg"])
            specs = [json.loads(bundle["task.json"]) for bundle in inputs]
            self.assertEqual([s["schema_version"] for s in specs], [5, 5])
            self.assertEqual(specs[0]["panels"], specs[1]["panels"])
            self.assertEqual([s["requirements"][2]["origin_visible_fraction_range"] for s in specs],
                             [[0.18, 0.22], [0.78, 0.82]])

    def test_contrast_uses_complete_pairs_with_a_shared_prompt(self):
        with TemporaryDirectory() as temp, patch.object(cli, "randbits", return_value=615):
            root = Path(temp) / "contrast"
            inputs = []

            def execute(**payload):
                self.assertEqual(set(payload["files"]), PUBLIC)
                inputs.append(payload["files"])
                return SandboxResult(agent_error="fixture has no submission", error_code="missing_artifact")

            with patch.object(cli, "execute", side_effect=execute):
                self.assertEqual(cli.main(["run", "--task", "pf02-contrast", "--pairs", "1", "--image", "fixture",
                                           "--output", str(root), "--", "fixture"]), 1)
            manifest = json.loads((root / "manifest.json").read_bytes())
            self.assertEqual((manifest["seed"], manifest["pair_count"], manifest["completed"]), (1230, 1, 2))
            self.assertEqual(inputs[0]["prompt.txt"], inputs[1]["prompt.txt"])
            self.assertNotEqual(inputs[0]["template.svg"], inputs[1]["template.svg"])
            for index, bundle in enumerate(inputs):
                spec = json.loads(bundle["task.json"])
                self.assertEqual((spec["task"], spec["schema_version"]), ("pf02-contrast", 6))
                self.assertNotIn("seed", spec)
                self.assertNotIn("top_tip_depths", spec)
                top = spec["panels"][-1]
                span = abs(top["polygon_U"][2][1] - top["polygon_U"][3][1])
                self.assertIn(span, (4, 6, 8, 10) if index == 0 else (56, 58))
