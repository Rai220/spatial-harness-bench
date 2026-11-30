"""Source-only SVG contracts and native Claude Code transport; no network."""

import io
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from spatial_harness_bench import suite, suite_adapter, suite_native, svg_protocol


class SvgProtocolTests(TestCase):
    def test_stock_hard_prompt_and_schema_are_unchanged(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "board.svg").write_text("<svg/>")
            prompt, field, size, schema = svg_protocol.request(folder, "code", "hard", 10, "Задание.")
        self.assertEqual(prompt, "Задание.\nАдаптер запишет desc.txt за тебя. Верни десять строк "
                         "«строка,столбец | название» в массиве answers по порядку вопросов 1…10."
                         "\n\n--- board.svg ---\n<svg/>\nВесь материал уже в сообщении. Выполни задачу без инструментов.")
        self.assertEqual((field, size), ("answers", 10))
        self.assertEqual(schema, {"type": "object", "properties": {
            "answers": {"type": "array", "items": {"type": "string"}, "minItems": 10, "maxItems": 10}},
            "required": ["answers"], "additionalProperties": False})

    def test_basic_prompt_json_uses_stock_names_field(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "0.svg").write_text("<svg/>")
            prompt, field, size, _ = svg_protocol.request(folder, "code", "basic", 1, "Задание.")
            self.assertEqual(field, "names")
            self.assertTrue(svg_protocol.prompt_json(prompt, field, size).startswith(prompt))
            result = suite_adapter.source_artifacts(folder, "code", size, '{"names":["дом"]}', field)
            self.assertEqual(result["status"], "accepted")
            self.assertEqual((folder / "desc.txt").read_text(), "дом\n")

    def test_codex_uses_schema_and_returns_original_bytes_before_parser(self):
        def fake_run(command, **kwargs):
            self.assertIn("--ignore-user-config", command)
            self.assertEqual(kwargs["input"], "stock prompt")
            self.assertEqual(json.loads(Path(command[command.index("--output-schema") + 1]).read_text()),
                             {"original": True})
            answer = Path(command[command.index("-o") + 1])
            answer.write_text(' { "names" : ["дом"] }\n')
            return subprocess.CompletedProcess(command, 0, "", "")

        envelope = json.dumps({"prompt": "stock prompt", "schema": {"original": True}})
        with patch.object(sys, "argv", ["native", "source", "codex", "mock", "25", "codex"]), patch(
                "sys.stdin", new=io.StringIO(envelope)), patch("sys.stdout", new=io.StringIO()) as out, patch.object(
                svg_protocol.subprocess, "run", side_effect=fake_run):
            self.assertEqual(suite_native.main(), 0)
        self.assertEqual(out.getvalue(), ' { "names" : ["дом"] }\n')

    def test_stock_file_contract_does_not_hide_invalid_schema_output(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(ValueError):
                svg_protocol.write_codex_artifacts(folder, "code", "names", 10, '{"names":[]}')
            self.assertFalse((folder / "desc.txt").exists())

    def test_claude_tool_free_json_events_and_no_game_session_fallback(self):
        transport = suite_native.Claude("fixture", ["claude"], 3)
        ok = b'{"type":"result","is_error":false,"result":"ok"}\n'
        with patch.object(suite_native.subprocess, "run",
                          return_value=subprocess.CompletedProcess([], 0, ok, b"")) as run:
            self.assertEqual(transport.turn("test"), "ok")
        argv = run.call_args.args[0]
        self.assertEqual(argv[argv.index("--tools") + 1], "")
        self.assertIn("--strict-mcp-config", argv)
        tool = b'{"type":"assistant","message":{"content":[{"type":"tool_use","name":"Bash"}]}}\n'
        fake_tool = subprocess.CompletedProcess([], 0, tool + ok, b"")
        with patch.object(suite_native.subprocess, "run", return_value=fake_tool), self.assertRaises(
                suite_native.ToolViolation):
            transport.turn("test")
        with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit) as exc:
            suite.main(["--select", "maze", "--agent", "claude-code", "--model", "mock", "--dry-run"])
        self.assertEqual(exc.exception.code, 2)
