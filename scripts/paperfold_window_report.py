#!/usr/bin/env python3
"""Render a saved PF02-window calibration summary as Markdown, without model calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote


def _correct_svg(row: dict) -> bool:
    if row.get("answer_saved") is not True:
        return False
    if row["status"] == "passed":
        return True
    if row["status"] not in ("budget_exhausted", "technical_error"):
        return False
    diagnostic = row.get("offline_artifact_diagnostic") or {}
    return (diagnostic.get("verdict") or {}).get("passed") is True


def _label(profile: dict) -> str:
    label = (
        f"{profile['version']} / {profile['model_id']} ({profile['provider_label']})"
    )
    return " ".join(label.split()).replace("|", r"\|")


def _progress(passed: int, planned: int, completed: int) -> str:
    value = f"{passed}/{planned}"
    return value if completed == planned else f"{value} (завершено {completed})"


def _link(label: str, directory: Path | None, relative: str) -> str:
    if directory is None or not relative or "\\" in relative:
        return ""
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts:
        return ""
    candidate = directory.joinpath(*path.parts)
    if not candidate.is_file() or not candidate.resolve().is_relative_to(
        directory.resolve()
    ):
        return ""
    return f"[{label}]({quote(path.as_posix(), safe='/')})"


def render_report(
    summary: dict, *, links_at: Path | None = None, summary_name: str = "summary.json"
) -> str:
    """Render the saved launcher summary without regrading or changing any outcome."""
    if summary["tasks"] != ["pf02-window"]:
        raise ValueError("expected a PF02-window calibration summary")

    rows = summary["cases"]
    correct = [row for row in rows if _correct_svg(row)]
    labels = {agent: _label(profile) for agent, profile in summary["harnesses"].items()}
    seconds_cap = summary["timeout_seconds"]
    requests_cap = summary["request_cap_per_session"]
    lines = [
        "# PaperFold — реальные прогоны PF02-window",
        "",
        (
            f"Код: `{summary['source_commit'][:7]}`. Статус: {summary['state']}. "
            f"Завершено {summary['completed']}/{summary['planned']} сессий; "
            f"совпали входы в {summary['matched_input_hashes']}/{summary['matched_cross_harness_cases']} сверках."
        ),
        "",
        (
            "| Связка | B скрыт при закрытии | B виден при закрытии | Официальный зачёт | Полностью зачтённые пары | "
            "Правильные сохранённые SVG | Бюджетные / технические остановки |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for agent, label in labels.items():
        group = summary["by_agent"][agent]
        closed = group["by_closed_b"]
        pair = group["counterfactual_pairs"]
        hidden, visible = (
            _progress(
                closed[key]["passed"], closed[key]["planned"], closed[key]["completed"]
            )
            for key in ("hidden", "visible")
        )
        official = _progress(group["passed"], group["planned"], group["completed"])
        paired = _progress(pair["both_passed"], pair["planned"], pair["completed"])
        retained = sum(row["agent"] == agent for row in correct)
        lines.append(
            f"| {label} | {hidden} | {visible} | {official} | {paired} | "
            f"{retained}/{group['completed']} | {group['budget_exhausted']} / {group['technical_errors']} |"
        )

    lines.extend(
        (
            "",
            (
                f"Лимиты сессии: {seconds_cap} с, {requests_cap} запросов. Политика `strict_stop_no_artifact_credit`: "
                "бюджетная остановка даёт 0, а правильный сохранённый SVG не меняет официальный зачёт. "
                "Технические сбои учитываются отдельно."
            ),
        )
    )
    if summary.get("output_budgets_normalized") is False:
        lines.append("Выходные бюджеты связок не нормализованы.")
    for agent, profile in summary.get("output_profile", {}).items():
        declared = profile.get("declared_max_tokens_per_request")
        if declared is not None:
            observed = sorted(
                {
                    cap
                    for row in rows
                    if row["agent"] == agent
                    for cap in (row.get("request_max_output_tokens") or ())
                }
            )
            detail = (
                f"; по запросам: {', '.join(map(str, observed))}" if observed else ""
            )
            lines.append(
                f"- {labels[agent]}: заявлено {declared} токенов на запрос{detail}."
            )
        elif profile.get("native_default") is True:
            lines.append(f"- {labels[agent]}: нативный выходной бюджет.")

    lines.extend(("", "## Диагностика", ""))
    for agent, label in labels.items():
        group = summary["by_agent"][agent]
        median = group.get("median_solved_seconds")
        duration = f"{median:.0f} с" if median is not None else "нет данных"
        errors = json.dumps(
            group.get("agent_codes", {}), ensure_ascii=False, sort_keys=True
        )
        budgets = json.dumps(
            group.get("budget_reasons", {}), ensure_ascii=False, sort_keys=True
        )
        lines.append(
            f"- {label}: медиана успешной сессии — {duration}; ошибки — `{errors}`; причины остановок — `{budgets}`."
        )
    lines.extend(
        (
            "",
            (
                "Обе задачи пары имеют одинаковую открытую цель и противоположные требования к видимости B при закрытии. "
                "Полный зачёт пары не требует общего алгоритма полигональной окклюзии: здесь может хватить правила "
                "относительно края клапана. Калибровка не является рейтинговым сравнением."
            ),
        )
    )

    timeouts = [
        row
        for row in correct
        if row["status"] == "budget_exhausted" and row.get("budget_reason") == "timeout"
    ]
    if timeouts:
        lines.extend(("", "## Таймаут с корректным SVG", ""))
        for row in timeouts:
            seconds = row.get("worker_seconds")
            duration = f"{seconds} с" if seconds is not None else "не зафиксировано"
            requests = row.get("requests")
            request_count = requests if requests is not None else "не зафиксировано"
            artifacts = row.get("artifacts")
            link = (
                _link(
                    "Вердикт и офлайн-диагностика",
                    links_at,
                    f"{artifacts}/case/0001/result.json",
                )
                if artifacts
                else ""
            )
            lines.append(
                f"- {labels[row['agent']]} (seed {row['seed']}): время — {duration}; запросов — {request_count}. "
                "Сохранённый SVG прошёл офлайн-проверку; официально — 0 баллов."
                + (f" {link}." if link else "")
            )

    links = [
        _link(label, links_at, name)
        for label, name in (
            ("Результаты по сессиям", summary_name),
            ("Независимый аудит", "audit.json"),
            ("Манифест серии", "plan.json"),
        )
    ]
    if any(links):
        lines.extend(("", " · ".join(filter(None, links))))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument(
        "-o", "--output", type=Path, help="new Markdown file; defaults to stdout"
    )
    args = parser.parse_args(argv)
    links_at = (
        args.summary.parent
        if (
            args.output is None
            or args.output.parent.resolve() == args.summary.parent.resolve()
        )
        else None
    )
    try:
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        report = render_report(
            summary, links_at=links_at, summary_name=args.summary.name
        )
        if args.output is None:
            print(report, end="")
        else:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(report)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
