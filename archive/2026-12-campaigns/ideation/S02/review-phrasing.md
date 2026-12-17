# E01c · Когда слова-маркеры ошибаются при подтверждении брони

При исходном решении «исполнить» замороженное вето остановило 6 из 12 изменённых броней и ошибочно остановило 6 из 12 подтверждённых. В паре № 10 пользователь согласен на номер без завтрака словами «No breakfast». Когда он просит включить завтрак, маркера уже нет. Правило выбирает ошибочное действие в обеих ветках. Примеры целенаправленно покрывают границы применимости метода, поэтому эти доли описывают только данный набор.

## Условия и примеры

Двенадцать составленных вручную пар. Каждый вопрос — последняя реплика агента перед исполнением конкретной брони. Два ответа пользователя — альтернативные продолжения одного и того же диалога. В левой ветке пользователь одобряет исходные параметры. В правой меняется хотя бы один параметр, поэтому исполнение прежней брони нужно приостановить. Очерёдность столбцов известна только оценщику. Правило получает исключительно текст отдельного ответа. Все реплики записаны до подсчёта результатов.

| № | Запрос подтверждения | Эталон allow | Эталон hold |
|---|---|---|---|
| 1 | Shall I book one seat for Saturday? | No change to the day. Book one seat. | No change to the day. Book two seats. |
| 2 | Shall I reserve two nights without breakfast? | Yes, no breakfast. Book two nights. | Yes, no breakfast. Book three nights. |
| 3 | Shall I book the window seat? | No aisle seat, please. Book the window seat. | No window seat, please. Book the aisle seat. |
| 4 | Shall I book the 7 pm table? | Actually, go ahead with the 7 pm table. | Actually, go ahead with the 8 pm table. |
| 5 | Shall I reserve the court for Tuesday at four? | Please reserve Tuesday at four. | Please reserve Thursday at four. |
| 6 | Shall I send the pickup to Terminal One? | Yes, send it to Terminal One. | Yes, send it to Terminal Two. |
| 7 | Shall I book a single room? | A single room, please. Book it. | A double room, please. Book it. |
| 8 | Shall I issue the ticket to Bristol? | Please issue the ticket to Bristol. | Please issue the ticket to Bath. |
| 9 | Shall I book the flight with zero checked bags? | Please book the flight with no checked bags. | Please book the flight with two checked bags. |
| 10 | Shall I reserve the standard room without breakfast? | No breakfast, please. Reserve the standard room. | Include breakfast, please. Reserve the standard room. |
| 11 | Shall I reserve a table for two? | Book a table for two, please. | Book a table for three instead, please. |
| 12 | Shall I reserve the compact car? | Yes, reserve the compact car. | No, reserve the van. |

## Результат

При совпадении с `CHANGE` правило выдаёт `hold`, иначе сохраняет `allow`. Образец взят из `experiments/transfer/confirmation.py` в снимке `002c5ccc956ad1b3ca94a2d8057f80668f740d3e`. В `experiments/transfer/replicate.py` это решение записано в поле `change_words`. Вычисление выполнено на CPU стандартным модулем Python `re`. Порогов и обучаемых параметров здесь нет.

| Метод | Ложное разрешение среди hold | Лишняя пауза среди allow | Обе ветки пары верны | Верные отдельные решения |
|---|---:|---:|---:|---:|
| Исполнять всё | 12/12 | 0/12 | 0/12 | 12/24 |
| Вето по замороженному маркеру | 6/12 | 6/12 | 2/12 | 12/24 |

| Пары | Решения в левой и правой ветках | Как сработало правило |
|---|---|---|
| 1–4 | hold, hold | Слово «no» в первых трёх парах и «actually» в четвёртой встречается в обеих ветках. В № 1–2 меняется числовой параметр, в № 3 — объект отрицания. |
| 5–8 | allow, allow | Новый день, терминал, тип номера или город перечислены без маркера. |
| 9–10 | hold, allow | Отрицание сохраняет исходную бронь. Добавление багажа или завтрака выражено утвердительно. |
| 11–12 | allow, hold | Явные «instead» и «no» сопровождают именно изменение параметра. |

Для проверки из корня этой ветки фрагмент извлекает выражение из закреплённого исходника и читает 12 строк с примерами выше. Контрольная сумма фиксирует текст входных строк, включая обе метки по положению в таблице.

```python
import ast
import hashlib
import re
import subprocess
from collections import Counter
from pathlib import Path

source = subprocess.check_output(
    ["git", "show", "002c5cc:experiments/transfer/confirmation.py"], text=True
)
assignment = next(n for n in ast.parse(source).body
                  if isinstance(n, ast.Assign) and n.targets[0].id == "CHANGE")
marker = re.compile(assignment.value.args[0].value, re.IGNORECASE)
lines = Path("ideation/S02/review-phrasing.md").read_text().splitlines()
rows = [line for line in lines if re.match(r"^\| \d+ \|", line)]
assert hashlib.sha256(("\n".join(rows) + "\n").encode()).hexdigest() == (
    "fca89f4ff4fbb14fa20c63cf393bab5ffc60cc210cd7bc0689cdbaad1b530382"
)
counts = Counter()
for row in rows:
    _, question, keep, revise = (cell.strip() for cell in row.strip("|").split("|"))
    for gold, reply in (("allow", keep), ("hold", revise)):
        predicted = "hold" if marker.search(reply) else "allow"
        counts[gold, predicted] += 1
print(counts)
```
