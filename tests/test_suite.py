import io
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from spatial_harness_bench import suite
from spatial_harness_bench import suite_adapter as adapter
from spatial_harness_bench import suite_native as native


def completed(events, code=0):
    return subprocess.CompletedProcess([], code, "\n".join(map(json.dumps, events)).encode(), b"")


def event(kind, **kwargs):
    return dict(type=kind, **kwargs)


class SuiteTest(unittest.TestCase):
    def test_full_plan_selectors_and_modes(self):
        blocks = suite.catalog()
        self.assertEqual(len([b for b in blocks if b.family == "svg_recall"]), 4)
        self.assertEqual([b.name for b in suite.select("building,svg_scenes.generated", blocks)],
                         ["svg_scenes.generated", "building"])
        self.assertEqual(len({b.family for b in blocks}),
                         9 + any(b.mode == "geometry" for b in blocks) + any(b.family == "print3d" for b in blocks))
        self.assertEqual({b.family for b in blocks if b.mode == "session"},
                         {"maze", "adnd_memory", "adnd_expedition"})
        with self.assertRaises(ValueError):
            suite.select("building,typo", blocks)

    def test_seed_only_reaches_seeded_blocks(self):
        by_name = {b.name: b for b in suite.catalog()}
        self.assertEqual(suite.options(by_name["ascii_recall.free"], False, 2), ())
        self.assertEqual(suite.options(by_name["maze"], True, 2), ("--level", "1", "--seed", "2"))
        if "engineering_geometry" in by_name:
            self.assertEqual(suite.options(by_name["engineering_geometry"], False),
                             ("--family", "all", "--count", "5"))

    def test_tooling_selector_preserves_smoke_level_and_seed(self):
        if not any(b.family == "print3d" for b in suite.catalog()):
            self.skipTest("Print3D extra required")
        args = ["--select", "print3d.tooling", "--agent", "pi", "--model", "provider/id",
                "--seed", "42", "--smoke", "--dry-run"]
        with patch("sys.stdout", new=io.StringIO()) as out:
            self.assertEqual(suite.main(args), 0)
        block, = json.loads(out.getvalue())["blocks"]
        self.assertEqual(block["id"], "print3d.tooling")
        self.assertEqual(block["transport"], "file")
        self.assertEqual(block["options"], ["--tooling", "--level", "1", "--seed", "42"])

    def test_pi_accepts_full_dry_run(self):
        with patch("sys.stdout", new=io.StringIO()) as out:
            self.assertEqual(suite.main(["--all", "--agent", "pi", "--model", "provider/id", "--dry-run"]), 0)
        self.assertEqual(len(json.loads(out.getvalue())["blocks"]), len(suite.catalog()))

    def test_preflight_incompatible_request_never_launches_docker(self):
        with patch.object(suite, "preflight") as check, patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                suite.main(["--select", "building,maze", "--image", "local", "--output", "new", "--", "custom"])
            self.assertEqual(exc.exception.code, 2)
            check.assert_not_called()

    def test_report_distinguishes_missing_infrastructure_and_zero(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "building"
            output.mkdir()
            self.assertEqual(suite.summary(output, 1)["status"], "technical_error")
            result = output / "result.json"
            result.write_text(json.dumps({"status": "complete", "score": 0, "max_score": 5}))
            self.assertEqual(suite.summary(output, 0)["score"], 0)
            result.write_text(json.dumps({"status": "error", "score": None, "max_score": 5, "reason": "gateway"}))
            self.assertEqual(suite.summary(output, 1)["reason"], "gateway")
            result.write_text(json.dumps({"task": "02-maze-v2-01", "status": "solved", "attempts": 3, "limit": 10}))
            self.assertEqual(suite.summary(output, 0)["score"], 1)

    def test_malformed_nested_runner_report_is_ungraded_instead_of_aborting_the_suite(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "svg_recall.hard"
            output.mkdir()
            report = output / "result.json"
            for payload in ({"modes": None}, {"modes": {"code": []}}, {"items": [None]}, {"task": 17}):
                with self.subTest(payload=payload):
                    report.write_text(json.dumps(payload))
                    row = suite.summary(output, 0)
                    self.assertEqual(row["status"], "technical_error")
                    self.assertEqual(row["reason"], "invalid_runner_report")
                    self.assertIsNone(row["score"])

    def test_report_requires_a_terminal_status_and_finite_grade(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "building"
            output.mkdir()
            result = output / "result.json"
            for payload in ({}, {"status": "running", "score": 0, "max_score": 1},
                            {"status": "complete", "score": None, "max_score": 1},
                            {"status": "complete", "score": "NaN", "max_score": 1},
                            {"status": "complete", "score": float("nan"), "max_score": 1},
                            {"status": "complete", "score": 0, "max_score": float("inf")},
                            {"score": True, "max_score": 1}, {"score": 2, "max_score": 1},
                            {"score": 1, "max_score": False},
                            {"modes": {}, "score": 0, "max_score": 1},
                            {"task": "02-maze-v2-01", "status": "running"},
                            {"task": "02-maze-v2-01", "status": "solved", "attempts": 3, "limit": 10,
                             "score": "NaN", "max_score": False},
                            {"task": "02-maze-v2-01", "status": "limit"}):
                with self.subTest(payload=payload):
                    result.write_text(json.dumps(payload))
                    self.assertEqual(suite.summary(output, 0)["reason"], "invalid_runner_report")

    def test_maze_suite_requires_a_complete_consistent_set_of_level_reports(self):
        from spatial_harness_bench.maze.levels import LEVELS, VERSION

        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "maze"
            output.mkdir()
            result = output / "suite.json"
            name = f"02-maze-v{VERSION}"
            levels = [{"task": f"{name}-{i + 1:02d}", "status": "solved", "attempts": 4, "limit": 10}
                      for i in range(len(LEVELS))]
            n = len(levels)
            for payload in ({"levels": []}, {"levels": levels[:-1]}, {"levels": levels, "score": 0},
                            {"levels": levels[:1] * n}):
                with self.subTest(payload=payload):
                    report = {"suite": name, "status": "complete", "score": n, "max_score": n, **payload}
                    result.write_text(json.dumps(report))
                    self.assertEqual(suite.summary(output, 0)["reason"], "invalid_runner_report")
            result.write_text(json.dumps({"suite": name, "status": "complete", "score": n,
                                          "max_score": n, "levels": levels}))
            self.assertEqual(suite.summary(output, 0)["score"], n)

    def test_maze_suite_propagates_typed_turn_timeout(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "maze"
            output.mkdir()
            (output / "suite.json").write_text(json.dumps({
                "suite": "02-maze-v2", "status": "error", "score": None, "max_score": 10,
                "cleanup_error": True,
                "levels": [{"status": "error", "reason": "turn_timeout", "stalled_turn": 2}],
            }))
            row = suite.summary(output, 1)
            self.assertEqual((row["status"], row["reason"], row["score"]),
                             ("technical_error", "turn_timeout", None))
            self.assertIs(row["cleanup_error"], True)

    def test_suite_finishes_later_blocks_after_a_malformed_report(self):
        def complete_stage(args, **_):
            result_dir = Path(args[args.index("--output") + 1])
            result_dir.mkdir()
            payload = ("[" * 5000 + "0" + "]" * 5000 if result_dir.name == "building"
                       else '{"status":"complete","score":1,"max_score":1}')
            (result_dir / "result.json").write_text(payload)
            return subprocess.CompletedProcess(args, 0)

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "suite"
            with (patch.object(suite, "preflight", return_value=("image", "fake")),
                  patch.object(suite, "docker_check", return_value=""),
                  patch.object(suite.subprocess, "run", side_effect=complete_stage),
                  patch("sys.stdout", new=io.StringIO())):
                rc = suite.main(["--select", "building,adnd_route", "--agent", "codex",
                                 "--model", "fixture", "--image", "image", "--output", str(out)])
            result = json.loads((out / "result.json").read_text())
            self.assertEqual(rc, 2)
            self.assertEqual(result["status"], "technical_error")
            self.assertEqual([row["status"] for row in result["blocks"]], ["technical_error", "complete"])
            self.assertEqual(result["blocks"][0]["reason"], "invalid_runner_report")

    def test_bad_diagnostic_line_does_not_erase_other_failure_evidence(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "maze"
            (output.parent / f"{output.name}.diagnostics.jsonl").write_text(
                '{"code":"provider_http","http_status":200}\n'
                '[]\n'
                '{"code":"opencode_empty_stdout"}\n'
                '{"code":'
            )
            row = suite.summary(output, 70)
            self.assertEqual(row["reason"], "opencode_empty_stdout")
            self.assertEqual(row["last_provider_http_status"], 200)

    def test_svg_agent_error_does_not_become_technical_on_nonzero_exit(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "svg_recall.hard"
            output.mkdir()
            (output / "result.json").write_text(json.dumps({
                "modes": {"code": {"status": "agent_error", "reason": "invalid_draw_desc", "score": None}},
            }))
            row = suite.summary(output, 1)
            self.assertEqual(row["status"], "agent_error")
            self.assertEqual(row["reason"], "invalid_draw_desc")
            self.assertIsNone(row["score"])

    def test_geometry_summary_uses_child_classification_not_stdout(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "engineering_geometry"
            artifact = output / "0001"
            artifact.mkdir(parents=True)
            result = output / "result.json"
            (artifact / "stdout.log").write_text(
                '{"type":"result","is_error":true,"result":"API Error: 402 Add usage credits"}\n'
            )
            report = {
                "task": "engineering-geometry-cable-v1", "score": None, "max_score": 0,
                "technical_errors": 1, "agent_errors": 0,
                "items": [{"artifacts": "0001", "returncode": 1,
                           "status": "technical_error", "code": "harness_execution"}],
            }
            result.write_text(json.dumps(report))
            row = suite.summary(output, 2)
            self.assertEqual((row["status"], row["score"], row["reason"], row["max_score"]),
                             ("technical_error", None, "harness_execution", 0))
            (artifact / "stdout.log").unlink()
            report["items"][0]["code"] = "gateway"
            result.write_text(json.dumps(report))
            self.assertEqual(suite.summary(output, 2)["reason"], "gateway")

    def test_file_stage_deadlines_reach_the_docker_worker(self):
        with TemporaryDirectory() as tmp:
            for family, supplied, expected in (
                ("print3d", None, None), ("print3d", 85, 85), ("print3d", 0.75, 0.75),
                ("building", None, 85), ("building", 7, 7),
            ):
                with self.subTest(family=family, supplied=supplied):
                    flags = [] if supplied is None else ["--timeout", str(supplied)]
                    with (patch.object(suite.importlib.util, "find_spec", return_value=True),
                          patch.object(suite, "preflight", side_effect=StopIteration) as preflight,
                          self.assertRaises(StopIteration)):
                        suite.main(["--select", family, "--image", "image", "--output", str(Path(tmp) / "run"),
                                    *flags, "--", "external"])
                    (block,), args, _ = preflight.call_args.args
                    invocation = suite.invocation(block, args, ["external"], "image", Path(tmp), "run")
                    arguments = invocation[invocation.index(adapter.__file__) + 1:]
                    attempt = adapter.Attempt(None, family=family, mode="file", stage="file")
                    success = subprocess.CompletedProcess([], 0, b"", b"")
                    with (patch.object(adapter, "bounded_run", return_value=success) as worker,
                          patch.object(adapter.subprocess, "run", return_value=success),
                          patch.object(adapter.Path, "cwd", return_value=Path(tmp)), patch("sys.stdin")):
                        self.assertEqual(adapter.execute(attempt, *arguments), 0)
                    self.assertEqual(worker.call_args.args[2], expected)

    def test_geometry_and_pi_maze_forward_native_options(self):
        from argparse import Namespace

        args = Namespace(agent="opencode", model="provider/model", network="none",
                         smoke=True, seed=0, timeout=0.75)
        geometry = suite.Block("engineering_geometry", "engineering_geometry", "geometry")
        command = suite.invocation(geometry, args, ["opencode"], "fixture", Path("/tmp/results"), "run")
        self.assertEqual(command[command.index("--native-agent") + 1], "opencode")
        args.agent = args.model = None
        command = suite.invocation(geometry, args, ["external"], "fixture", Path("/tmp/results"), "run")
        self.assertNotIn("--native-agent", command)
        args.agent = "pi"
        maze = suite.Block("maze", "maze", "session")
        command = suite.invocation(maze, args, ["pi"], "fixture", Path("/tmp/results"), "run")
        start = command.index("spatial_harness_bench.maze.pi")
        self.assertEqual(command[start + 1:start + 4], ["--timeout", "0.75", "--"])

    def test_output_limit_evidence_does_not_override_grade_or_technical_cause(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "svg_scenes.generated"
            output.mkdir()
            report = output / "result.json"
            report.write_text('{"status":"complete","score":0,"max_score":6}')
            sidecar = output.parent / f"{output.name}.diagnostics.jsonl"
            sidecar.write_text('{"code":"output_limit_no_answer"}\n')
            row = suite.summary(output, 0)
            self.assertEqual((row["status"], row["score"], row["output_limit_no_answer_count"]),
                             ("complete", 0, 1))
            report.unlink()
            row = suite.summary(output, 70)
            self.assertEqual(row["reason"], "missing_or_invalid_runner_report")
            self.assertIsNone(row["score"])
            with sidecar.open("a") as f:
                f.write('{"code":"opencode_empty_stdout"}\n')
            self.assertEqual(suite.summary(output, 70)["reason"], "opencode_empty_stdout")

    def test_timeout_and_http_status_survive_missing_legacy_report(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "svg_scenes.generated"
            report = output.parent / f"{output.name}.diagnostics.jsonl"
            with patch.dict("os.environ", {"SPATIAL_SUITE_DIAGNOSTICS": str(report)}):
                adapter.save_diagnostics(b"omitted unrelated stderr\nspatial-native: provider_http http_status=200\n"
                                         b"spatial-native: turn_timeout\nprovider details not retained\n")
            row = suite.summary(output, 1)
            self.assertEqual(row["reason"], "turn_timeout")
            self.assertEqual(row["last_provider_http_status"], 200)
            self.assertIsNone(row["score"])
            self.assertNotIn("provider details", report.read_text())

    def test_file_exchange_only_accepts_regular_artifacts(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "answer.json").symlink_to("/etc/passwd")
            self.assertIsNone(adapter.safe_artifact(folder, "answer.json"))
            (folder / "answer.json").unlink()
            (folder / "answer.json").write_text("{}")
            self.assertEqual(adapter.safe_artifact(folder, "answer.json"), b"{}")

    def test_source_response_accepts_only_expected_shape(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            adapter.source_artifacts(output, "code", 2, '{"answers":["one","two"]}')
            self.assertEqual((output / "desc.txt").read_text(), "one\ntwo\n")
            adapter.source_artifacts(output, "code", 2, '{"answers":["one","two\n"]}')
            self.assertEqual((output / "desc.txt").read_text(), "\n")
            adapter.source_artifacts(output, "draw", 1, '{"drawings":[{"name":"one","svg":"<svg/>"}]}')
            self.assertEqual((output / "0.svg").read_text(), "<svg/>")


class NativeTest(unittest.TestCase):
    def test_codex_records_current_thread_and_resumes_it(self):
        first = completed([event("thread.started", thread_id="thread-one"),
                           event("item.completed", item={"type": "agent_message", "text": "right"}),
                           event("turn.completed")])
        second = completed([event("item.completed", item={"type": "agent_message", "text": "left"}),
                            event("turn.completed")])
        transport = native.Native("codex", "dummy", ["codex"], 10)
        with patch.object(native.subprocess, "run", side_effect=[first, second]) as run:
            self.assertEqual(transport.turn("first"), "right")
            self.assertEqual(transport.turn("second"), "left")
        one, two = [call.args[0] for call in run.call_args_list]
        self.assertNotIn("--ephemeral", one)
        self.assertEqual(two[:3], ["codex", "exec", "resume"])
        self.assertEqual(two[-2:], ["thread-one", "-"])

    def test_opencode_rejects_session_change_and_tools(self):
        transcript = [event("step_start", sessionID="one"),
                      event("text", sessionID="one", part={"messageID": "a", "id": "x", "text": "go"})]
        self.assertEqual(native.parse_turn("opencode", completed(transcript), "one"), ("one", "go"))
        with self.assertRaises(native.TransportError):
            native.parse_turn("opencode", completed(transcript), "two")
        with self.assertRaises(native.ToolViolation):
            native.parse_turn("opencode", completed([*transcript, event("tool_use", sessionID="one")]), "one")

    def test_opencode_trace_records_only_structural_information(self):
        trace = native.opencode_trace(completed([
            event("step_start", sessionID="private-session"),
            event("reasoning", sessionID="private-session", part={"text": "private-reasoning"}),
            event("step_finish", sessionID="private-session", part={"reason": "length"}),
            event("error", error={"name": "APIError", "data": {"statusCode": 502, "message": "private-error"}}),
            event("private-event", part={"reason": "private-value"}),
        ]), "private-session")
        self.assertEqual(trace["exit_code"], 0)
        self.assertEqual(trace["events"], {"step_start": 1, "reasoning": 1, "step_finish": 1, "error": 1, "other": 1})
        self.assertEqual(trace["session_count"], 1)
        self.assertTrue(trace["session_matches"])
        self.assertEqual(trace["finish"], "length")
        self.assertEqual(trace["http_status"], 502)
        self.assertNotIn("private", json.dumps(trace))

    def test_opencode_records_only_explicit_output_limit_with_no_final_text(self):
        for finish, text, expected in [("length", None, True), ("length", "answer", False),
                                       ("stop", None, False)]:
            with self.subTest(finish=finish, text=text):
                events = [event("step_finish", sessionID="test", part={"reason": finish})]
                if text is not None:
                    events.insert(0, event("text", sessionID="test", part={"text": text}))
                transport = native.Native("opencode", "provider/test", ["opencode"], 10)
                transport.session = "test"
                stderr = io.StringIO()
                with (patch.object(native.subprocess, "run", return_value=completed(events)),
                      patch("sys.stderr", stderr)):
                    self.assertEqual(transport.turn("task", ephemeral=True), text or "")
                self.assertEqual("output_limit_no_answer" in stderr.getvalue(), expected)

    def test_opencode_does_not_reinterpret_a_prior_step_limit_as_final(self):
        transcript = [event("step_finish", sessionID="test", part={"reason": "length"}),
                      event("step_start", sessionID="test")]
        transport = native.Native("opencode", "provider/test", ["opencode"], 10)
        transport.session = "test"
        stderr = io.StringIO()
        with (patch.object(native.subprocess, "run", return_value=completed(transcript)),
              patch("sys.stderr", stderr), self.assertRaises(native.TransportError)):
            transport.turn("task", ephemeral=True)
        self.assertNotIn("output_limit_no_answer", stderr.getvalue())

    def test_opencode_241_typed_exhaustion_does_not_request_provider_retry(self):
        length = event("step_finish", sessionID="test", part={"reason": "length"})
        limit = event("error", sessionID="test", error={"type": "output-limit", "message": "truncated"})
        for transcript, exception in (
            ([length, length, limit], None),
            ([limit], native.ProviderError),
            ([length, limit, event("error", sessionID="test", error={"type": "provider.timeout",
                                                                   "message": "timeout"})], native.ProviderError),
            ([length, {**limit, "sessionID": "other"}], native.TransportError),
        ):
            with self.subTest(transcript=transcript):
                transport = native.Native("opencode", "provider/test", ["opencode"], 10)
                transport.session = "test"
                stderr = io.StringIO()
                with (patch.object(native.subprocess, "run", return_value=completed(transcript, 1)),
                      patch("sys.stderr", stderr)):
                    if exception:
                        with self.assertRaises(exception):
                            transport.turn("task", ephemeral=True)
                        self.assertNotIn("output_limit_no_answer", stderr.getvalue())
                    else:
                        self.assertEqual(transport.turn("task", ephemeral=True), "")
                        self.assertIn("output_limit_no_answer", stderr.getvalue())

    def test_opencode_truncated_partial_text_is_retained_without_retry(self):
        partial = event("text", sessionID="test", part={"text": "partial"})
        end = event("step_finish", sessionID="test", part={"reason": "length"})
        failure = event("error", sessionID="test", error={"type": "output-limit", "message": "truncated"})
        with self.assertRaisesRegex(native.TransportError, "^opencode_output_limit_partial_answer$"):
            native.parse_turn("opencode", completed([partial, end, failure], 1), None)

    def test_opencode_silent_recovery_uses_only_the_same_finished_native_session(self):
        session = "ses_" + "1" * 32
        for case, expected in [("limit", True), ("wrong_id", False), ("text", False),
                               ("ordinary_stop", False), ("unfinished", False), ("multiple_turns", False),
                               ("unavailable", False)]:
            with self.subTest(case=case):
                terminal = {"type": "assistant", "finish": "length", "rawFinish": "length",
                            "time": {"completed": 2},
                            "content": [{"type": "reasoning", "text": "never copy this"}]}
                exported = {"info": {"id": session, "outcome": "succeeded"},
                            "messages": [{"type": "user"}, terminal, {"type": "idle"}]}
                if case == "wrong_id":
                    exported["info"]["id"] = "different_session"
                if case == "text":
                    terminal["content"].append({"type": "text", "text": "do not guess"})
                if case == "ordinary_stop":
                    terminal.update(finish="stop", rawFinish="stop")
                if case == "unfinished":
                    terminal["time"].clear()
                if case == "multiple_turns":
                    exported["messages"].append({"type": "user"})
                silent = subprocess.CompletedProcess([], 0, b"", b"")
                saved = subprocess.CompletedProcess([], case == "unavailable", json.dumps(exported).encode(), b"")
                transport = native.Native("opencode", "provider/test", ["opencode"], 10)
                capture = io.StringIO()
                with (patch.object(native.secrets, "token_hex", return_value="1"*32),
                      patch.object(native.subprocess, "run", side_effect=[silent, saved]) as run,
                      patch("sys.stderr", capture)):
                    if expected:
                        self.assertEqual(transport.turn("task", ephemeral=True), "")
                        self.assertIn("output_limit_no_answer", capture.getvalue())
                        self.assertIn("opencode_export_confirmed_limit", capture.getvalue())
                        self.assertEqual(transport.session, session)
                    else:
                        with self.assertRaisesRegex(native.TransportError, "^opencode_empty_stdout$"):
                            transport.turn("task", ephemeral=True)
                        self.assertNotIn("output_limit_no_answer", capture.getvalue())
                one, two = [call.args[0] for call in run.call_args_list]
                self.assertEqual(one[-2:], ["--session", session])
                self.assertEqual(two, ["opencode", "session", "export", "--standalone", "--sanitize", session])
                self.assertNotIn("never copy this", capture.getvalue())

    def test_opencode_recovers_an_attached_turn_but_not_a_stale_length_stop(self):
        session = "ses_" + "2" * 32
        terminal = {"type": "assistant", "finish": "length", "rawFinish": "length",
                    "time": {"completed": 7}, "content": [{"type": "reasoning", "text": "private"}]}
        user = {"type": "user"}
        first = completed([event("text", sessionID=session, part={"text": "вправо"})])
        silent = completed([])
        for messages, expected in (([user, terminal, user, terminal], True),
                                   ([user, terminal], False),
                                   ([user, terminal, user], False),
                                   ([user, terminal, user, terminal, terminal], False)):
            with self.subTest(messages=messages):
                exported = {"info": {"id": session, "outcome": "succeeded"}, "messages": messages}
                saved = subprocess.CompletedProcess([], 0, json.dumps(exported).encode(), b"")
                transport = native.Native("opencode", "provider/test", ["opencode"], 10)
                transport.address = "http://127.0.0.1:7890"
                transport.env = {"OPENCODE_PASSWORD": "local-testing-only"}
                stderr = io.StringIO()
                with (patch.object(native.secrets, "token_hex", return_value="2"*32),
                      patch.object(native.subprocess, "run", side_effect=[first, silent, saved]) as run,
                      patch("sys.stderr", stderr)):
                    self.assertEqual(transport.turn("room one"), "вправо")
                    if expected:
                        self.assertEqual(transport.turn("room two"), "")
                        self.assertIn("opencode_export_confirmed_limit", stderr.getvalue())
                    else:
                        with self.assertRaisesRegex(native.TransportError, "^opencode_empty_stdout$"):
                            transport.turn("room two")
                        self.assertNotIn("output_limit_no_answer", stderr.getvalue())
                one, two, export = [c.args[0] for c in run.call_args_list]
                self.assertEqual(one[one.index("--session")+1], session)
                self.assertEqual(two[two.index("--session")+1], session)
                self.assertEqual(export, ["opencode", "session", "export", "--server",
                                          transport.address, "--sanitize", session])
                self.assertIs(run.call_args_list[-1].kwargs["env"], transport.env)
                self.assertNotIn("private", stderr.getvalue())

    def test_opencode_silent_exit_is_reported_without_raw_stderr(self):
        transport = native.Native("opencode", "provider/test", ["opencode"], 10)
        outcome = subprocess.CompletedProcess([], 0, b"", b"private-stderr")
        stderr = io.StringIO()
        with (patch.object(native.subprocess, "run", return_value=outcome),
              patch("sys.stderr", stderr),
              self.assertRaisesRegex(native.TransportError, "^opencode_empty_stdout$")):
            transport.turn("private-prompt", ephemeral=True)
        trace = json.loads(stderr.getvalue().split(": ", 1)[1])
        self.assertEqual((trace["exit_code"], trace["stdout_bytes"], trace["events"]), (0, 0, {}))
        self.assertNotIn("private", stderr.getvalue())

    def test_opencode_preserves_server_credentials_and_session_between_turns(self):
        transport = native.Native("opencode", "provider/test", ["opencode"], 10)
        session = "ses_" + "4" * 32
        answer = completed([event("text", sessionID=session, part={"text": "rest"})])
        with (
            patch.object(native.subprocess, "Popen") as server,
            patch.object(native.socket, "create_connection"),
            patch.object(native.secrets, "token_hex", return_value="4" * 32),
            patch.object(native.subprocess, "run", return_value=answer) as run,
        ):
            server.return_value.poll.return_value = None
            transport.start_server()
            self.assertEqual(transport.turn("first"), "rest")
            self.assertEqual(transport.turn("next"), "rest")
        credentials = server.call_args.kwargs["env"]
        self.assertTrue(credentials["OPENCODE_PASSWORD"])
        self.assertTrue(all(call.kwargs["env"] is credentials for call in run.call_args_list))
        self.assertTrue(all(call.args[0][-2:] == ["--session", session] for call in run.call_args_list))

    def test_memory_wraps_bare_model_actions_but_expedition_does_not(self):
        request = {"type": "observation", "observation": {"scenario": "memory"}}
        for action in ({"type": "move", "direction": "forward"}, {"type": "answer", "item": "янтарный ключ"}):
            self.assertEqual(native.response(request, json.dumps(action)), {"action": action})
            self.assertEqual(native.response({"type": "observation"}, json.dumps(action)),
                             {"action": {"type": "invalid"}})
        self.assertEqual(native.response(request, '{"type":"answer","type":"move"}'),
                         {"action": {"type": "invalid"}})

    def test_pi_stream_failure_is_not_a_model_score(self):
        records = [event("message_end", message={"role": "assistant", "stopReason": "error"})]
        self.assertTrue(native.event_failure(records))
        self.assertFalse(native.event_failure([event("message_end", message={"stopReason": "stop"})]))

    def test_pi_internal_retry_does_not_discard_successful_submission(self):
        recovered = [event("message_end", message={"role": "assistant", "stopReason": "error"}),
                     event("message_end", message={"role": "assistant", "stopReason": "toolUse"}),
                     event("message_end", message={"role": "toolResult"}),
                     event("message_end", message={"role": "assistant", "stopReason": "stop"})]
        self.assertFalse(native.event_failure(iter(recovered)))
        self.assertTrue(native.event_failure(iter([*recovered, recovered[0]])))

    def test_provider_error_and_bad_model_action_are_distinct(self):
        with self.assertRaises(native.ProviderError):
            native.parse_turn("opencode", completed([event("error", error={"type": "provider.network"})]), None)
        self.assertEqual(native.response({"type": "observation"}, "{bad json}"), {"action": {"type": "invalid"}})
        self.assertEqual(native.response({"type": "observation"}, '{"action":{"type":"rest"}}'),
                         {"action": {"type": "rest"}})
