"""The public source-only SVG contract; contains no verifier or reference data."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .gateway import gateway_failure
else:
    from gateway import gateway_failure


STRING = {"type": "string"}


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def request(folder, stage, difficulty, count, prompt):
    """Build the original Codex prompt and schema verbatim."""
    spatial = difficulty in {"hard", "expert", "master"}
    if stage not in {"draw", "code"}:
        raise ValueError(f"Неизвестный этап: {stage}")
    if stage == "draw":
        field = "drawings"
        item = obj({"name": STRING, "svg": STRING})
        prompt += "\nАдаптер сохранит файлы за тебя. Верни массив drawings в порядке 0…9, у каждого name и полный svg."
    else:
        item = STRING
        if spatial:
            field = "answers"
            prompt += ("\nАдаптер запишет desc.txt за тебя. Верни десять строк «строка,столбец | название» "
                       "в массиве answers по порядку вопросов 1…10.")
            inputs = ["board"]
        else:
            field = "answers" if difficulty in {"fixed", "generated"} else "names"
            prompt += (f"\nАдаптер запишет desc.txt за тебя. Верни массив {field} в порядке файлов 0…{count - 1}, "
                       "для пропуска верни пустую строку.")
            inputs = [str(i) for i in range(count)]
        for stem in inputs:
            prompt += f"\n\n--- {stem}.svg ---\n" + (folder / f"{stem}.svg").read_text(encoding="utf-8")
    prompt += "\nВесь материал уже в сообщении. Выполни задачу без инструментов."
    size = count if stage != "draw" and not spatial else 10
    schema = obj({field: {"type": "array", "items": item, "minItems": size, "maxItems": size}})
    return prompt, field, size, schema


def prompt_json(prompt, field, size):
    """State only the JSON envelope that the stock Codex schema enforces."""
    entry = '{"name":"…","svg":"…"}' if field == "drawings" else '"…"'
    return (prompt + f'\nОтвет — только объект JSON: {{"{field}":[{entry}, …]}}. '
            f'Ровно {size} элементов; без пояснений и Markdown.')


def codex_command(work, model, effort, executable):
    command = [*executable, "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
               "--sandbox", "read-only", "--model", model, "-c", f'model_reasoning_effort="{effort}"',
               "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0", "--json",
               "--output-schema", str(work / "schema.json"), "-o", str(work / "answer.json")]
    for feature in ("shell_tool", "unified_exec", "apps", "plugins", "hooks", "memories",
                    "multi_agent", "multi_agent_v2", "code_mode", "skill_search"):
        command.extend(["--disable", feature])
    return [*command, "-"]


class CodexGateway(RuntimeError):
    """The stock adapter uses EX_TEMPFAIL to retain its retry policy."""


def codex_reply(prompt, schema, model, *, effort="medium", executable=("codex",), timeout=None,
                on_failure=None):
    with TemporaryDirectory(prefix="svg-codex-") as tmp:
        work = Path(tmp)
        (work / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
        reply = work / "answer.json"
        command = codex_command(work, model, effort, executable)
        try:
            result = subprocess.run(command, cwd=work, input=prompt, capture_output=True, text=True,
                                    check=False, timeout=timeout)
            if gateway_failure(result.returncode, result.stderr, result.stdout):
                raise CodexGateway
            if result.returncode:
                raise RuntimeError(f"Codex: {result.stderr[-1600:]} {result.stdout[-800:]}")
            for line in result.stdout.splitlines():
                event = json.loads(line)
                if "item" in event and event["item"]["type"] not in {"agent_message", "reasoning"}:
                    raise RuntimeError(f"Codex использовал инструмент: {event['item']['type']}")
            return reply.read_text(encoding="utf-8")
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
            if on_failure is not None:
                try:
                    with reply.open("rb") as stream:
                        on_failure(stream.read(16 * 1024).decode("utf-8", errors="replace"))
                except OSError:
                    pass
            raise


def write_codex_artifacts(folder, stage, field, size, text):
    """Preserve the stock adapter's validation and serialization, including its failures."""
    payload = json.loads(text)[field]
    if len(payload) != size:
        raise ValueError(f"Ожидалось {size} позиций в ответе Codex.")
    files = []
    if stage == "draw":
        for i, entry in enumerate(payload):
            filename = f"{i}.svg"
            (folder / filename).write_text(entry["svg"], encoding="utf-8")
            files.append(filename)
        names = [entry["name"] for entry in payload]
    else:
        names = payload
    (folder / "desc.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    return [*files, "desc.txt"]
