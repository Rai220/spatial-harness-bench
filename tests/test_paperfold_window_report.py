"""Offline report regression tests for PF02-window calibration."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.paperfold_window_report import main, render_report


def _summary() -> dict:
    return {
        "tasks": ["pf02-window"],
        "source_commit": "1234abce",
        "state": "interrupted",
        "planned": 4,
        "completed": 3,
        "matched_input_hashes": 0,
        "matched_cross_harness_cases": 0,
        "timeout_seconds": 420,
        "request_cap_per_session": 24,
        "output_budgets_normalized": False,
        "output_profile": {"runner": {"declared_max_tokens_per_request": 16384}},
        "harnesses": {
            "runner": {
                "version": "Runner 1",
                "model_id": "some/model",
                "provider_label": "Provider",
            }
        },
        "by_agent": {
            "runner": {
                "planned": 4,
                "completed": 3,
                "passed": 1,
                "budget_exhausted": 1,
                "technical_errors": 1,
                "by_closed_b": {
                    "hidden": {"planned": 2, "completed": 2, "passed": 1},
                    "visible": {"planned": 2, "completed": 1, "passed": 0},
                },
                "counterfactual_pairs": {
                    "planned": 2,
                    "completed": 1,
                    "both_passed": 0,
                },
            },
        },
        "cases": [
            {"agent": "runner", "seed": 4000, "status": "passed", "answer_saved": True},
            {
                "agent": "runner",
                "seed": 4001,
                "status": "budget_exhausted",
                "budget_reason": "timeout",
                "worker_seconds": 420.008,
                "requests": 20,
                "answer_saved": True,
                "artifacts": "cases/saved svg",
                "offline_artifact_diagnostic": {
                    "not_a_score_override": True,
                    "verdict": {"passed": True},
                },
                "request_max_output_tokens": [16384],
            },
            {
                "agent": "runner",
                "seed": 4003,
                "status": "technical_error",
                "answer_saved": True,
                "offline_artifact_diagnostic": {
                    "not_a_score_override": True,
                    "verdict": {"passed": True},
                },
            },
        ],
    }


class PaperFoldWindowReportTests(TestCase):
    def test_official_score_pairs_and_correct_saved_svg_are_distinct(self):
        summary = _summary()
        report = render_report(summary)
        self.assertEqual(report, render_report(summary))
        self.assertIn("Завершено 3/4 сессий", report)
        self.assertIn("| 1/4 (завершено 3) | 0/2 (завершено 1) | 3/3 | 1 / 1 |", report)
        self.assertIn("бюджетная остановка даёт 0", report)
        self.assertIn("Выходные бюджеты связок не нормализованы.", report)
        self.assertIn("заявлено 16384 токенов на запрос; по запросам: 16384", report)
        self.assertIn("## Таймаут с корректным SVG", report)
        self.assertIn("420.008 с; запросов — 20.", report)
        self.assertIn("официально — 0 баллов", report)

    def test_timeout_without_successful_retained_svg_is_not_geometric_success(self):
        summary = _summary()
        summary["cases"][0]["answer_saved"] = False
        summary["cases"][1]["offline_artifact_diagnostic"]["verdict"]["passed"] = False
        report = render_report(summary)
        self.assertIn("| 1/4 (завершено 3) | 0/2 (завершено 1) | 1/3 | 1 / 1 |", report)
        self.assertNotIn("## Таймаут с корректным SVG", report)

    def test_links_require_real_files_inside_the_summary_directory(self):
        summary = _summary()
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            root = directory / "live"
            target = root / "cases/saved svg/case/0001/result.json"
            target.parent.mkdir(parents=True)
            target.write_text("{}", encoding="utf-8")
            external = directory / "external/case/0001/result.json"
            external.parent.mkdir(parents=True)
            external.write_text("{}", encoding="utf-8")
            (root / "escape").symlink_to(
                directory / "external", target_is_directory=True
            )

            report = render_report(summary, links_at=root)
            self.assertIn("](cases/saved%20svg/case/0001/result.json)", report)
            for invalid in ("../external", "escape", str(directory / "external")):
                with self.subTest(invalid=invalid):
                    summary["cases"][1]["artifacts"] = invalid
                    self.assertNotIn(
                        "[Вердикт и офлайн-диагностика]",
                        render_report(summary, links_at=root),
                    )

    def test_cli_writes_new_files_only_and_defaults_to_stdout(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            summary = root / "run.json"
            summary.write_text(json.dumps(_summary()), encoding="utf-8")
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main([str(summary)]), 0)
            output = root / "report.md"
            self.assertEqual(main([str(summary), "--output", str(output)]), 0)
            self.assertEqual(output.read_text(encoding="utf-8"), stdout.getvalue())
            self.assertIn("](run.json)", stdout.getvalue())
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main([str(summary), "--output", str(output)])
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(output.read_text(encoding="utf-8"), stdout.getvalue())
