import io
import json
import subprocess
import unittest
from unittest.mock import patch

from spatial_harness_bench import suite_native as native

SESSION = "ses_" + "3" * 32


def event(kind, message_id=None, **part):
    if message_id is not None:
        part["messageID"] = message_id
    return {"type": kind, "sessionID": SESSION, "part": part}


def completed(*transcript):
    return subprocess.CompletedProcess([], 0, b"\n".join(json.dumps(e).encode() for e in transcript), b"")


class OpenCodeTurnTest(unittest.TestCase):
    def test_first_turn_rejects_a_different_session(self):
        result = completed({**event("text", text="wrong session"), "sessionID": "other-session"})
        transport = native.Native("opencode", "provider/test", ["opencode"], 10)
        stderr = io.StringIO()
        with (patch.object(native.secrets, "token_hex", return_value="3" * 32),
              patch.object(native.subprocess, "run", return_value=result) as run,
              patch("sys.stderr", stderr),
              self.assertRaises(native.TransportError)):
            transport.turn("task", ephemeral=True)
        self.assertEqual(run.call_args.args[0][-2:], ["--session", SESSION])
        self.assertIsNone(transport.session)
        self.assertEqual(transport.partial, "wrong session")
        trace = json.loads(stderr.getvalue().split(": ", 1)[1])
        self.assertIs(trace["session_matches"], False)

    def test_previous_text_cannot_complete_an_unfinished_step(self):
        # Retries may restart the same assistant message, so the event order matters too.
        result = completed(event("step_start", "assistant"),
                           event("text", "assistant", text="partial"),
                           event("step_start", "assistant"))
        transport = native.Native("opencode", "provider/test", ["opencode"], 10)
        with (patch.object(native.secrets, "token_hex", return_value="3" * 32),
              patch.object(native.subprocess, "run", return_value=result),
              patch("sys.stderr", io.StringIO()),
              self.assertRaises(native.TransportError)):
            transport.turn("task", ephemeral=True)
        self.assertEqual(transport.partial, "partial")

    def test_late_reconciliation_does_not_replace_the_current_steps_text(self):
        result = completed(event("step_start", "previous"),
                           event("step_finish", "previous", reason="tool-calls"),
                           event("step_start", "current"),
                           event("step_finish", "current", reason="stop"),
                           event("text", "current", text="current answer"),
                           event("text", "previous", text="stale answer"))
        self.assertEqual(native.parse_turn("opencode", result, SESSION), (SESSION, "current answer"))

    def test_unfinished_step_rejects_late_reconciled_text_from_another_step(self):
        result = completed(event("step_start", "previous"),
                           event("step_finish", "previous", reason="stop"),
                           event("step_start", "current"),
                           event("text", "previous", text="late partial"))
        with self.assertRaises(native.TransportError):
            native.parse_turn("opencode", result, SESSION)

    def test_idless_start_does_not_allow_a_known_earlier_message_to_complete_turn(self):
        prefix = (event("step_start", "previous"),
                  event("step_finish", "previous", reason="stop"),
                  event("step_start"))
        for stale in (event("text", "previous", text="late partial"),
                      event("step_finish", "previous", reason="stop")):
            with self.subTest(stale=stale), self.assertRaises(native.TransportError):
                native.parse_turn("opencode", completed(*prefix, stale), SESSION)

    def test_idless_start_allows_text_not_known_to_be_from_an_earlier_step(self):
        prefix = (event("step_start", "previous"),
                  event("step_finish", "previous", reason="stop"),
                  event("step_start"))
        stale = event("text", "previous", text="late partial")
        for message_id in (None, "current"):
            answer = event("text", message_id, text="current answer")
            with self.subTest(message_id=message_id):
                self.assertEqual(native.parse_turn("opencode", completed(*prefix, answer, stale), SESSION),
                                 (SESSION, "current answer"))

    def test_stock_timestamped_reconciliation_cannot_replay_an_older_step_as_final(self):
        result = completed(
            {**event("step_start", "current"), "timestamp": 20},
            {**event("text", "current", text="current answer"), "timestamp": 21},
            {**event("step_finish", "current", reason="stop"), "timestamp": 22},
            {**event("step_start", "previous"), "timestamp": 10},
            {**event("text", "previous", text="old answer"), "timestamp": 11},
            {**event("step_finish", "previous", reason="stop"), "timestamp": 12},
        )
        self.assertEqual(native.parse_turn("opencode", result, SESSION), (SESSION, "current answer"))

    def test_incomplete_timestamp_information_preserves_wire_order(self):
        result = completed(
            {**event("step_start", "previous"), "timestamp": 20},
            {**event("step_finish", "previous", reason="stop"), "timestamp": 21},
            {**event("step_start", "current"), "timestamp": 10},
            event("text", "current", text="legacy answer"),
        )
        self.assertEqual(native.parse_turn("opencode", result, SESSION), (SESSION, "legacy answer"))

    def test_stock_retry_marks_a_new_attempt_even_without_another_start(self):
        start = {**event("step_start", "current"), "timestamp": 20}
        partial = {**event("text", "current", text="old partial"), "timestamp": 21}
        retry = {"type": "retry", "sessionID": SESSION, "timestamp": 22,
                 "messageID": "current", "attempt": 1, "nextRetryAt": 23}
        answer = {**event("text", "current", text="current answer"), "timestamp": 25}
        finish = {**event("step_finish", "current", reason="stop"), "timestamp": 26}
        with self.assertRaises(native.TransportError):
            native.parse_turn("opencode", completed(start, partial, retry, finish), SESSION)
        self.assertEqual(native.parse_turn("opencode", completed(start, partial, retry, answer, finish), SESSION),
                         (SESSION, "current answer"))

    def test_empty_final_step_does_not_hide_earlier_partial_output(self):
        result = completed(event("step_start", "previous"),
                           event("text", "previous", text="partial"),
                           event("step_finish", "previous", reason="stop"),
                           event("step_start", "current"),
                           event("step_finish", "current", reason="length"))
        transport = native.Native("opencode", "provider/test", ["opencode"], 10)
        stderr = io.StringIO()
        with (patch.object(native.secrets, "token_hex", return_value="3" * 32),
              patch.object(native.subprocess, "run", return_value=result),
              patch("sys.stderr", stderr),
              self.assertRaises(native.TransportError)):
            transport.turn("task", ephemeral=True)
        self.assertEqual(transport.partial, "partial")
        self.assertNotIn(native.OUTPUT_LIMIT_NO_ANSWER, stderr.getvalue())

    def test_another_steps_finish_does_not_complete_an_empty_turn(self):
        result = completed(event("step_start", "previous"),
                           event("step_start", "current"),
                           event("step_finish", "previous", reason="stop"))
        with self.assertRaises(native.TransportError):
            native.parse_turn("opencode", result, SESSION)

    def test_tool_use_in_previous_step_is_still_rejected(self):
        result = completed(event("step_start", "previous"),
                           event("tool_use", "previous"),
                           event("step_finish", "previous", reason="tool-calls"),
                           event("step_start", "current"),
                           event("text", "current", text="current answer"))
        with self.assertRaises(native.ToolViolation):
            native.parse_turn("opencode", result, SESSION)

    def test_stock_opencode_text_only_turns_need_no_finish(self):
        answer = event("text", "current", text="current answer")
        for result in (completed(answer), completed(event("step_start", "current"), answer)):
            with self.subTest(result=result):
                self.assertEqual(native.parse_turn("opencode", result, SESSION), (SESSION, "current answer"))
