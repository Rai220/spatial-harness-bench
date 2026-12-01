import io
import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from spatial_harness_bench.paperfold import sandbox

FILES = {"template.svg": b"<svg/>", "task.json": b'{"id": "fixture"}', "prompt.txt": b"submit answer.svg"}
ANSWER = b"<svg>draft</svg>"
IMAGE_ID = b"sha256:" + 64 * b"a"
RUN = dict(image="fixture:local", command=["/bin/sh", "-c", "fixture"], files=FILES, timeout=2)


def _archive(name="answer.svg", data=ANSWER, entry_type=tarfile.REGTYPE, extra=False):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        entry = tarfile.TarInfo(name)
        entry.type = entry_type
        if entry_type in (tarfile.REGTYPE, tarfile.AREGTYPE):
            entry.size = len(data)
        if entry_type in (tarfile.SYMTYPE, tarfile.LNKTYPE):
            entry.linkname = "task.json"
        archive.addfile(entry, io.BytesIO(data))
        if extra:
            archive.addfile(tarfile.TarInfo("extra.svg"))
    return buffer.getvalue()


class _DockerFixture:
    def __init__(self, *, output=None, attached_code=0, network=b"bridge true", mounts=b"[]",
                 status="exited", exit_code=0, oom=False):
        self.output = output if output is not None else sandbox._DockerResult(0, _archive())
        self.attached_code = attached_code
        self.network = network
        self.mounts = mounts
        self.state = dict(Status=status, Error="", ExitCode=exit_code, OOMKilled=oom)
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        verb = args[0]
        if verb == "create":
            self.name = args[args.index("--name") + 1]
        elif verb == "network":
            return sandbox._DockerResult(0, self.network)
        elif verb == "inspect":
            data = {"{{json .Mounts}}": self.mounts, "{{.Image}}": IMAGE_ID,
                    "{{json .State}}": json.dumps(self.state).encode()}[args[2]]
            return sandbox._DockerResult(0, data)
        elif verb == "cp" and args[1] != "-":
            return self.output
        elif verb == "start":
            return sandbox._DockerResult(self.attached_code, b"live stdout", b"live stderr")
        return sandbox._DockerResult(0)

    def run(self, **kwargs):
        with patch.object(sandbox, "_docker", self):
            return sandbox.execute(**(RUN | kwargs))


class SandboxTest(unittest.TestCase):
    def test_only_public_inputs_and_allowlisted_output_cross_the_boundary(self):
        fixture = _DockerFixture()
        result = fixture.run()
        self.assertEqual(result.answer, ANSWER)  # The transport does not parse/grade the SVG.
        self.assertIsNone(result.technical_error)
        self.assertIsNone(result.agent_error)
        self.assertEqual((result.stdout, result.stderr), (b"live stdout", b"live stderr"))
        self.assertEqual(result.returncode, 0)
        self.assertEqual([args[0] for args, _ in fixture.calls], ["create", "inspect", "inspect", "cp", "start", "inspect", "cp", "rm"])
        create = fixture.calls[0][0]
        for forbidden in ("--privileged", "--volume", "-v", "--mount"):
            self.assertNotIn(forbidden, create)
        for option, value in (("--network", "none"), ("--user", "65532:65532"),
                              ("--cap-drop", "ALL"), ("--log-driver", "none")):
            self.assertEqual(create[create.index(option) + 1], value)
        self.assertEqual(result.image_id, IMAGE_ID.decode())
        staged, options = fixture.calls[3]
        self.assertEqual(staged[1:], ("-", f"{fixture.name}:/"))
        with tarfile.open(fileobj=io.BytesIO(options["stdin"]), mode="r:") as archive:
            self.assertEqual(set(archive.getnames()), {"task", *(f"task/{name}" for name in FILES)})
            self.assertEqual(archive.getmember("task").mode, 0o1777)
            for name, data in FILES.items():
                member = archive.getmember(f"task/{name}")
                self.assertEqual((member.mode, member.uid), (0o444, 0))
                self.assertEqual(archive.extractfile(member).read(), data)
        self.assertEqual(fixture.calls[4][1]["stdin"], FILES["prompt.txt"])
        self.assertEqual(fixture.calls[6][0], ("cp", f"{fixture.name}:/task/answer.svg", "-"))

    def test_extra_private_input_is_rejected_before_any_docker_operation(self):
        fixture = _DockerFixture()
        with self.assertRaises(ValueError):
            fixture.run(files=FILES | {"solutions.json": b"private"})
        self.assertEqual(fixture.calls, [])

    def test_only_an_internal_bridge_can_be_used(self):
        for profile in (b"bridge false", b"overlay true"):
            with self.subTest(profile=profile):
                fixture = _DockerFixture(network=profile)
                self.assertEqual(fixture.run(network="agent-bridge").error_code, "docker")
                self.assertEqual([args[0] for args, _ in fixture.calls], ["network"])
        fixture = _DockerFixture()
        self.assertEqual(fixture.run(network="agent-bridge").answer, ANSWER)
        create = fixture.calls[1][0]
        self.assertEqual(create[create.index("--network") + 1], "agent-bridge")
        fixture = _DockerFixture()
        for forbidden in ("host", "container:other", "-foo"):
            with self.assertRaises(ValueError):
                fixture.run(network=forbidden)
        self.assertFalse(fixture.calls)

    def test_declared_volumes_prevent_start_and_container_is_cleaned_up(self):
        fixture = _DockerFixture(mounts=b'[{"Type":"volume"}]')
        self.assertEqual(fixture.run().error_code, "docker")
        self.assertEqual([args[0] for args, _ in fixture.calls], ["create", "inspect", "rm"])

    def test_missing_empty_and_invalid_artifacts_are_distinct(self):
        missing = sandbox._DockerResult(1, stderr=b"Could not find the file /task/answer.svg in container demo")
        self.assertEqual(_DockerFixture(output=missing).run().error_code, "missing_artifact")
        empty = _DockerFixture(output=sandbox._DockerResult(0, _archive(data=b""))).run()
        self.assertEqual(empty.answer, b"")
        self.assertIsNone(empty.agent_error)
        largest = b"x" * sandbox.MAX_ANSWER_BYTES
        exact_limit = _DockerFixture(output=sandbox._DockerResult(0, _archive(data=largest))).run()
        self.assertEqual(exact_limit.answer, largest)
        for archive in (_archive(entry_type=tarfile.SYMTYPE), _archive(entry_type=tarfile.LNKTYPE),
                        _archive(entry_type=tarfile.DIRTYPE), _archive(entry_type=tarfile.FIFOTYPE),
                        _archive(name="../answer.svg"), _archive(extra=True),
                        _archive(data=b"x" * (sandbox.MAX_ANSWER_BYTES + 1)), b"not even a tar"):
            with self.subTest(archive=archive[:16]):
                result = _DockerFixture(output=sandbox._DockerResult(0, archive)).run()
                self.assertEqual(result.error_code, "invalid_artifact")
                self.assertIsNone(result.answer)
                self.assertIsNone(result.technical_error)

    def test_timeout_preserves_partial_answer_only_after_exit(self):
        for status in ("exited", "running"):
            with self.subTest(status=status):
                fixture = _DockerFixture(attached_code=None, status=status)
                result = fixture.run()
                self.assertEqual(result.budget_reason, "timeout" if status == "exited" else None)
                self.assertEqual(result.error_code, None if status == "exited" else "docker")
                self.assertIsNone(result.returncode)
                self.assertEqual(result.answer, ANSWER if status == "exited" else None)
                verbs = [args[0] for args, _ in fixture.calls]
                self.assertEqual(verbs[5:], ["kill", "inspect"] + (["cp"] if status == "exited" else []) + ["rm"])

    def test_attach_io_error_still_collects_from_stopped_container(self):
        fake = _DockerFixture()

        def fail_attach(*args, **kwargs):
            result = fake(*args, **kwargs)
            if args[0] == "start":
                raise OSError("attach failed")
            return result

        with patch.object(sandbox, "_docker", fail_attach):
            result = sandbox.execute(**RUN)
        self.assertEqual((result.error_code, result.answer), ("docker", ANSWER))
        self.assertIn("attach failed", result.technical_error)

    def test_oom_and_nonzero_exit_retain_answer_without_agent_error(self):
        for oom, expected in ((False, "harness_execution"), (True, "oom")):
            with self.subTest(oom=oom):
                result = _DockerFixture(oom=oom, attached_code=1, exit_code=1).run()
                reason = result.budget_reason if oom else result.error_code
                self.assertEqual(reason, expected)
                self.assertIs(oom, result.technical_error is None)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.answer, ANSWER)
                self.assertIsNone(result.agent_error)

    def test_streamed_native_errors_are_independent_of_the_log_limit(self):
        # Simulate the Docker client, leaving actual pipe draining, timeout and
        # native-event code active. The terminal events do not fit retained logs.
        claude = {"type": "result", "is_error": True, "subtype": "error_during_execution",
                  "errors": ["API Error: 401"], "duration_ms": 400, "num_turns": 3,
                  "usage": {"input_tokens": 123, "output_tokens": 0, "unrelated": 987}}
        codex = {"type": "turn.failed", "error": {"message": "unexpected status 503 Service Unavailable"}}
        with tempfile.TemporaryDirectory() as tmp:
            client = Path(tmp, "docker")
            for agent, event in (("claude-code", claude), ("codex", codex)):
                with self.subTest(agent=agent):
                    terminal = json.dumps(event)
                    client.write_text("#!/bin/sh\n"
                                      "head -c 100000 /dev/zero | tr '\\000' x\n"
                                      "head -c 100000 /dev/zero | tr '\\000' y >&2\n"
                                      f"printf '\\n%s' '{terminal}'\n")
                    client.chmod(0o755)
                    with patch.dict(os.environ, PATH=f"{tmp}{os.pathsep}{os.environ['PATH']}"):
                        attached = sandbox._docker("start", native_agent=agent)
                    self.assertEqual(attached.returncode, 0)
                    self.assertEqual(attached.native_code, "provider_error")
                    self.assertTrue(attached.truncated)
                    self.assertEqual(attached.stdout, b"x" * sandbox._LOG_LIMIT)
                    self.assertEqual(attached.stderr, b"y" * sandbox._LOG_LIMIT)
                    metrics = {"reported_tokens": {"input_tokens": 123, "output_tokens": 0},
                               "duration_ms": 400, "num_turns": 3} if agent == "claude-code" else None
                    self.assertEqual(attached.native_metrics, metrics)
                    fake = _DockerFixture()

                    def fixture_with_attach(*args, **kwargs):
                        fallback = fake(*args, **kwargs)
                        return attached if args[0] == "start" else fallback

                    with patch.object(sandbox, "_docker", fixture_with_attach):
                        result = sandbox.execute(**RUN, native_agent=agent)
                    self.assertEqual(result.error_code, "provider_error")
                    self.assertIsNotNone(result.technical_error)
                    self.assertEqual(result.answer, ANSWER)
                    self.assertEqual(result.native_metrics, metrics)
                    self.assertEqual(result.native_terminal, attached.native_terminal)
                    terminal_summary = result.native_terminal or {}
                    self.assertEqual(terminal_summary["event_type"], event["type"])
                    self.assertEqual(terminal_summary["normalized_reason"], "provider_error")
                    self.assertNotIn("errors", terminal_summary)
                    self.assertNotIn("error", terminal_summary)

    def test_native_budget_reasons_are_kept_separate_from_provider_errors(self):
        cases = (
            ("claude-code", [{"type": "result", "subtype": "error_max_turns", "is_error": True}], "turn_limit"),
            ("claude-code", [{"type": "result", "subtype": "error_max_budget_usd"}], "cost_limit"),
            ("claude-code", [{"type": "assistant", "message": {"stop_reason": "max_tokens"}},
                             {"type": "result", "subtype": "error_during_execution",
                              "is_error": True}], "output_limit"),
            ("codex", [{"type": "turn.failed", "error": {"code": "output_limit"}}], "output_limit"),
        )
        for native, events, reason in cases:
            with self.subTest(native=native, reason=reason):
                stream = sandbox._NativeEvents(native)
                stream.feed(b"".join(json.dumps(event).encode() + b"\n" for event in events))
                self.assertEqual(stream.error, reason)
                assert stream.terminal is not None
                self.assertEqual(stream.terminal["normalized_reason"], reason)
                fake = _DockerFixture(attached_code=1, exit_code=1)

                def docker(*args, **kwargs):
                    if args[0] == "start":
                        return sandbox._DockerResult(1, native_code=stream.error, native_terminal=stream.terminal)
                    return fake(*args, **kwargs)

                with patch.object(sandbox, "_docker", docker):
                    result = sandbox.execute(**RUN, native_agent=native)
                self.assertEqual(result.budget_reason, reason)
                self.assertEqual(result.answer, ANSWER)
                self.assertIsNone(result.technical_error)

    def test_request_cap_requires_explicit_matching_harness_exit(self):
        matches = _DockerFixture(attached_code=79, exit_code=79)
        result = matches.run(request_limit_exit_code=79)
        self.assertEqual(result.budget_reason, "request_limit")
        self.assertIsNone(result.technical_error)
        self.assertEqual(_DockerFixture(attached_code=79, exit_code=79).run().error_code, "harness_execution")
        result = _DockerFixture(attached_code=1, exit_code=79).run(request_limit_exit_code=79)
        self.assertIsNone(result.budget_reason)
        self.assertEqual(result.error_code, "harness_execution")

    def test_native_metrics_count_only_explicit_events_and_reported_totals(self):
        codex = sandbox._NativeEvents("codex")
        self.assertEqual(codex.metrics(), {})
        events = (
            {"type": "item.completed", "item": {"type": "command_execution"}},
            {"type": "item.completed", "item": {"type": "file_change", "changes": [
                {"path": "/task/answer.svg", "kind": "update"}, {"path": "/task/scratch.py", "kind": "add"}]}},
            {"type": "turn.completed", "usage": {"input_tokens": 17, "output_tokens": 8,
                                                "cached_input_tokens": False, "reasoning_output_tokens": -1}},
        )
        codex.feed(b"".join(json.dumps(item).encode() + b"\n" for item in events))
        self.assertEqual(codex.metrics(), {"reported_tokens": {"input_tokens": 17, "output_tokens": 8},
                                          "observed_tool_events": 1, "observed_answer_revision_events": 1})
        claude = sandbox._NativeEvents("claude-code")
        claude.feed(b'{"type":"assistant","message":{"content":[{"type":"tool_use","name":"Write",'
                    b'"input":{"file_path":"/task/answer.svg"}}]}}\n')
        self.assertEqual(claude.metrics(), {"observed_tool_events": 1, "observed_answer_revision_events": 1})

    def test_normal_event_text_does_not_signal_provider_failure(self):
        stream = sandbox._NativeEvents("codex")
        for event in ({"type": "error", "message": "reconnecting after unexpected status 503"},
                      {"type": "item.completed", "item": {"text": '{"type":"turn.failed"}'}},
                      {"type": "turn.completed"}):
            stream.feed(json.dumps(event).encode() + b"\n")
        self.assertTrue(stream.completed)
        self.assertIsNone(stream.error)


@unittest.skipUnless(os.getenv("PAPERFOLD_DOCKER_TEST_IMAGE"), "set PAPERFOLD_DOCKER_TEST_IMAGE to a local shell image")
class SandboxDockerTest(unittest.TestCase):
    def run_shell(self, script, timeout=4):
        return sandbox.execute(image=os.environ["PAPERFOLD_DOCKER_TEST_IMAGE"],
                               command=["/bin/sh", "-ec", script], files=FILES, timeout=timeout)

    def test_real_isolation_input_and_allowlisted_copy(self):
        scripts = (
            'test "$(id -u)" = "65532"; test "$PWD" = /task; test ! -w task.json; '
            'test "$(ls -A | tr "\\n" " ")" = "prompt.txt task.json template.svg "; '
            'cat task.json >answer.svg; printf private >unrequested.txt',
            'ln -s task.json answer.svg',
            'mkdir answer.svg',
            'true',
        )
        for script, (answer, code) in zip(scripts, ((FILES["task.json"], None), (None, "invalid_artifact"),
                                                   (None, "invalid_artifact"), (None, "missing_artifact")), strict=True):
            with self.subTest(script=script):
                result = self.run_shell(script)
                self.assertIsNone(result.technical_error)
                self.assertEqual((result.answer, result.error_code), (answer, code))

    def test_real_deadline_preserves_stopped_container_answer(self):
        result = self.run_shell("printf partial >answer.svg; sleep 60", timeout=2)
        self.assertEqual((result.answer, result.budget_reason), (b"partial", "timeout"))
        self.assertIsNone(result.technical_error)
