# Архив кампаний декабря 2026 (`S02`, `S03`, `pragmatic-interp`)

> **Только чтение.** В этой папке сложены завершённые прогоны 01–03.12.2026 (4 314 файлов). Не сканируй `archive/` рекурсивно и не грепай целиком в обычных сессиях: начни с краткой выжимки в [context/prior-campaigns-summary.md](../../context/prior-campaigns-summary.md) и открывай нужные отчёты только по прямым ссылкам ниже.

## Основные отчёты

| Кампания | Объём | Главные файлы |
|---|---|---|
| `S02` (пилоты `E01`–`E05`, `challenge_v2`, `τ²-retail`) | 1 565 диалогов SGD, 844 GPU-диалога, `E02` 72+24, `τ²` 8 прогонов | [experiments/S02-results.md](experiments/S02-results.md) · [ideation/S02/selection.md](ideation/S02/selection.md) |
| `S03` (поиск механизмов на перенос) | 164 кандидата (120 уникальных механизмов), слепой тест 258 (230 общих), RU 24 пары | [experiments/S03/RESULTS.md](experiments/S03/RESULTS.md) · [ideation/S03/queue.md](ideation/S03/queue.md) |
| `pragmatic-interp` (серии I–XXXVI) | 36 серий, 92 гипотезы, AI Scientist v3 + RunPod (остановлены, `$0/ч`) | [experiments/pragmatic-conclusions.md](experiments/pragmatic-conclusions.md) · [experiments/pragmatic-report.md](experiments/pragmatic-report.md) · [experiments/pragmatic-hypotheses.html](experiments/pragmatic-hypotheses.html) · [campaign/README.md](campaign/README.md) |

## Датасеты с проверкой SHA-256 (`harness/benchmarks/loaders.py`)

Следующие 5 файлов подключены к харнессу `ASTRA-POPPER-GEPA` как воспроизводимые сплиты с неизменными хешами (не перемещать и не редактировать):

1. `experiments/context-grounding/observations.jsonl` (`T1_grounding_selective`)
2. `experiments/retained-grounding/observations.jsonl` (`T1_grounding_selective`)
3. `campaign/native/task/resources/development.json` (`T2_native_ru_admissibility`)
4. `campaign/native/heldout.json` (`T2_native_ru_admissibility`)
5. `campaign/task/resources/pilot-margins.json` (`T3_margin_debiasing`)
