# Spatial Harness Bench · Лидерборд

Обновлено 2026-12-24. [GitHub Pages](https://krestnikov.org/spatial-harness-bench/)

Прежняя общая оценка даёт до 90 баллов. Серия «Оснастка для сборки и изготовления» (Print3D v5, флаг --tooling) добавляет до 10 баллов, по одному за каждую принятую деталь. В столбце «Харнес» отдельно отмечены связки, где 3D-печать измерялась на другом харнесе или его версии.

| Место | Модель | Харнес | Балл из 100 |
| ---: | --- | --- | ---: |
| 1 | Gemini 4 Neon | Antigravity CLI 1.6.4 · Google · medium | 100,00 |
| 2 | GPT-6.2 Astra | Codex 0.171.0 · OpenAI · medium / 3D · Claude Code 2.1.278 · OpenRouter | 99,10 |
| 3 | Gemini Helium | Antigravity CLI 1.6.4 · Google · medium | 99,01 |
| 4 | Opus 5.5 · [Разбор ответов](https://krestnikov.org/spatial-harness-bench/answers/opus-claude-code-20261121/) | Claude Code 2.1.278 · OpenRouter · low / medium | 91,16 |
| 5 | DeepSeek V4.1 Flash | Claude Code 2.1.278 · OpenRouter | 88,71 |
| 6 | Astra 6 | Claude Code 2.1.278 · OpenRouter | 85,14 |
| 7 | Kimi K3.1 Pro | Kimi Code 2.9.1 · Moonshot AI | 82,30 |
| 8 | Sonnet 5.5 | Claude Code 2.1.278 · OpenRouter · low / medium | 61,56 |
| 9 | Haiku 5.5 | Claude Code 2.1.278 · OpenRouter / 3D · Claude Code 2.1.333 · OpenRouter · medium | 54,61 |
| 10 | GigaChat-4 | Pi 0.73.1 / 1.6.0 · high / 3D · Pi 1.6.1 · medium | 51,18 |

Kimi K3.1 Pro. Предварительный результат. Для интерактивных заданий ещё проверяется соблюдение лимита ответов модели на одно действие.

[Поэтажные планы](README.md#building) · [Задачи AD&DBench](README.md#adnd) · [Time Sense · 10 задач на время](spatial_harness_bench/time_sense/README.md)

## Примеры задач

Модель работает с рисунками, комнатами лабиринта, записью игры и чертежами деталей.

| Иллюстрация | Задача |
| --- | --- |
| <img src="docs/examples/print3d-duct.png" width="220" alt="Развёртка шаблона наклонной врезки в воздуховод."> | **3D-печать**<br>Модель по размерам строит OpenSCAD-файл шаблона. Что делать с вырезом, если он пересекает шов? |
| <img src="docs/examples/ascii.svg" width="220" alt="Два рисунка из символов, сделанные GPT-6.2 Astra."> | **ASCII-рисунки**<br>Модель рисует десять предметов, а в новой сессии узнаёт их по силуэтам. Какие два предмета нарисовала Astra? |
| <img src="docs/examples/maze.svg" width="220" alt="Карта 5×5 с флажком и увеличенная стартовая комната. Из неё открыты двери вперёд и вправо."> | **Лабиринт**<br>Модель видит только описание дверей в текущей комнате. Какой первый ход от зелёной точки ведёт к флажку кратчайшим путём? |
| <img src="docs/examples/rotation.svg" width="220" alt="Квадрат из четырёх клеток до и после поворота по часовой стрелке."> | **Повороты на поле SVG**<br>Модель следит за своими SVG-рисунками при сдвигах и поворотах. Где окажется парусник после поворота квадрата на 90° по часовой стрелке? |
| <img src="docs/answers/opus-claude-code-20261121/shelf.svg" width="220" alt="Две кухонные полки с посудой и кофемолкой."> | **Вопросы по SVG-сценам**<br>Модель читает код готовой SVG-сцены. Что стоит под чайником и слева от бирюзовой кружки? |
| <img src="docs/examples/replay.svg" width="220" alt="Общий счёт игроков за два клипа по 64 кадра. На границах клипов он равен 0, 6 и 15."> | **Монтажный индекс**<br>Модель строит индекс игровых клипов по 64 кадра. В каком из двух отрезков сильнее вырос общий счёт игроков? |
