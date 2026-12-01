import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from spatial_harness_bench import suite_native
from spatial_harness_bench.maze.__main__ import run
from spatial_harness_bench.maze.game import Maze, OPEN, WALL


class SuiteGatewayRetryTest(unittest.TestCase):
    def test_maze_owns_the_retry_budget_for_native_provider_failures(self):
        # A fake Codex executable emits the same NDJSON as the real CLI. Two
        # adjacent rooms isolate provider recovery from the model's navigation.
        maze = Maze(2, [[WALL, OPEN, WALL, WALL], [WALL, WALL, WALL, OPEN],
                        [WALL] * 4, [WALL] * 4], 0, 1)
        script = """
import json, sys
from pathlib import Path
counter = Path(sys.argv[1])
calls = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(calls))
if calls <= int(sys.argv[2]):
    print(json.dumps({"type": "turn.failed", "error": {"message": "Gateway Timeout (504)"}}))
    sys.exit(1)
print(json.dumps({"type": "thread.started", "thread_id": "maze-test"}))
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "вправо"}}))
print(json.dumps({"type": "turn.completed"}))
"""
        for failures, status in ((1, "solved"), (2, "error")):
            with self.subTest(failures=failures), TemporaryDirectory() as tmp:
                work = Path(tmp)
                counter = work / "calls"
                command = [sys.executable, suite_native.__file__, "session", "codex", "test", "5",
                           sys.executable, "-c", script, str(counter), str(failures)]
                with patch.dict(os.environ, {"SPATIAL_GATEWAY_RETRIES": "1"}), patch("spatial_harness_bench.gateway.sleep"):
                    result = run(maze, 25, 1, command, work / "result")
                self.assertEqual(result["status"], status)
                self.assertEqual(int(counter.read_text()), 2)
                if status == "error":
                    self.assertEqual(result["reason"], "gateway")
                    self.assertEqual(result["gateway_attempts"], 2)
                    self.assertIsNone(result["score"])
