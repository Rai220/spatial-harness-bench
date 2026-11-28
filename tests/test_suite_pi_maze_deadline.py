import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = [sys.executable, "-m", "spatial_harness_bench.maze.pi"]
FAKE_PI = """\
import json
import sys
import time

for line in sys.stdin:
    time.sleep(0.30)
    print(json.dumps({"type": "message_end", "message": {"role": "assistant",
                      "content": [{"type": "text", "text": "invalid"}]}}), flush=True)
    print(json.dumps({"type": "agent_end"}), flush=True)
"""


def run(*args, env=None):
    return subprocess.run(
        [sys.executable, "-m", *args], cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT), **(env or {})},
        check=False, text=True, capture_output=True, timeout=20,
    )


def install_docker(folder):
    docker = folder / "docker"
    docker.write_text(f"#!{sys.executable}\n" + """\
import json
import os
import sys
import time

verb = sys.argv[1]
if verb == "image":
    print("fake-image")
    sys.exit(0)
if verb == "ps":
    sys.exit(0)
name = sys.argv[sys.argv.index("--name") + 1] if verb == "run" else sys.argv[-1]
if name.startswith("spatial-probe-"):
    print("fake-pi")
    sys.exit(0)
with open(os.environ["FAKE_DOCKER_LOG"], "a") as log:
    print(verb, name, file=log)
if verb == "rm" and os.environ.get("FAKE_DOCKER_RM_FAIL"):
    print("cannot remove fixture container", file=sys.stderr)
    sys.exit(1)
if verb == "run" and "rpc" in sys.argv:
    if not os.environ.get("FAKE_DOCKER_STALL"):
        for line in sys.stdin:
            print(json.dumps({"type": "message_end", "message": {"role": "assistant",
                              "content": [{"type": "text", "text": "invalid"}]}}), flush=True)
            print(json.dumps({"type": "agent_end"}), flush=True)
        sys.exit(0)
    sys.stdin.readline()
    # A readable pipe is not the same as a complete line or a completed turn.
    print('{"type": "agent_end"', end="", flush=True)
    print("HTTP error: 503", file=sys.stderr, flush=True)
    time.sleep(4)
""")
    docker.chmod(0o755)


class PiMazeDeadlineTest(unittest.TestCase):
    def test_stalled_docker_stream_is_removed_and_the_suite_continues(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            install_docker(folder)
            log = folder / "docker.log"
            output = folder / "suite"
            result = run("spatial_harness_bench", "run", "--select", "maze,building",
                         "--agent", "pi", "--image", "fixture", "--timeout", "2",
                         "--seed", "1", "--output", str(output), env={
                "PATH": f"{folder}{os.pathsep}{os.environ['PATH']}",
                "FAKE_DOCKER_LOG": str(log),
                "FAKE_DOCKER_STALL": "1",
                "SPATIAL_GATEWAY_RETRIES": "1",
            })
            self.assertEqual(result.returncode, 2, result.stderr)
            report = json.loads((output / "result.json").read_text())
            maze, building = report["blocks"]
            self.assertEqual((maze["status"], maze["reason"], maze["score"]),
                             ("technical_error", "turn_timeout", None))
            self.assertEqual((building["status"], building["score"]), ("complete", 0))
            maze_output = output / "maze"
            summary = json.loads((maze_output / "suite.json").read_text())
            self.assertEqual((summary["status"], summary["reason"], summary["score"]),
                             ("error", "turn_timeout", None))
            self.assertEqual(len(summary["levels"]), 1)
            level = summary["levels"][0]
            self.assertEqual((level["status"], level["reason"], level["score"],
                              level["attempts"], level["stalled_turn"]),
                             ("error", "turn_timeout", None, 0, 1))
            self.assertNotIn("gateway_attempts", level)
            self.assertEqual((maze_output / "level-01/steps.jsonl").read_text(), "")
            rows = [line.split() for line in log.read_text().splitlines()]
            self.assertEqual([row[0] for row in rows], ["run", "rm"] * 6)
            self.assertEqual([row[1] for row in rows[::2]], [row[1] for row in rows[1::2]])
            attempt, = (output / "attempts" / "maze").iterdir()
            self.assertIn('{"type": "agent_end"', (attempt / "stdout.log").read_text())
            self.assertIn("HTTP error: 503", (attempt / "stderr.log").read_text())

    def test_cleanup_failure_is_ungraded_without_hiding_a_turn_timeout(self):
        adapter = ROOT / "spatial_harness_bench" / "suite_adapter.py"
        for stall, reason in (("", "cleanup_error"), ("1", "turn_timeout")):
            with self.subTest(reason=reason), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                install_docker(folder)
                output = folder / "maze"
                result = run("spatial_harness_bench.maze", "--level", "1", "--seed", "1", "--limit", "1",
                             "--output", str(output), "--", *BRIDGE, "--timeout", "2",
                             "--", sys.executable, str(adapter), "fixture", "none", "2",
                             "run-id", "maze", "stream", "pi", "", "pi", env={
                                 "PATH": f"{folder}{os.pathsep}{os.environ['PATH']}",
                                 "FAKE_DOCKER_LOG": str(folder / "docker.log"),
                                 "FAKE_DOCKER_STALL": stall,
                                 "FAKE_DOCKER_RM_FAIL": "1",
                                 "SPATIAL_GATEWAY_RETRIES": "1",
                             })
                self.assertEqual(result.returncode, 1, result.stderr)
                report = json.loads((output / "result.json").read_text())
                self.assertEqual((report["status"], report.get("reason"), report.get("score"),
                                  report.get("cleanup_error"), report["attempts"]),
                                 ("error", reason, None, True, 0 if stall else 1))
                self.assertNotIn("gateway_attempts", report)

    def test_several_prompt_turns_can_exceed_one_turn_timeout_in_total(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "maze"
            result = run("spatial_harness_bench.maze", "--level", "1", "--seed", "1", "--limit", "4",
                         "--output", str(output), "--", *BRIDGE, "--timeout", "0.85",
                         "--", sys.executable, "-c", FAKE_PI)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((output / "result.json").read_text())
            self.assertEqual((report["status"], report["attempts"]), ("limit", 4))
            self.assertEqual(len((output / "steps.jsonl").read_text().splitlines()), 4)

    def test_exhausted_shutdown_grace_is_ungraded(self):
        short_grace_bridge = """\
from spatial_harness_bench.maze import pi
stop = pi._stop
pi._stop = lambda process, grace: stop(process, 0.1)
raise SystemExit(pi.main())
"""
        unresponsive_pi = "import signal\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n" + FAKE_PI
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "maze"
            result = run("spatial_harness_bench.maze", "--level", "1", "--seed", "1", "--limit", "1",
                         "--output", str(output), "--", sys.executable, "-c", short_grace_bridge, "--",
                         sys.executable, "-c", unresponsive_pi)
            self.assertEqual(result.returncode, 1, result.stderr)
            report = json.loads((output / "result.json").read_text())
            self.assertEqual((report["status"], report["reason"], report["cleanup_error"], report["attempts"]),
                             ("error", "cleanup_error", True, 1))
