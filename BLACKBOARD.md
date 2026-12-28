# Доска

Обновлено: 2026-12-22 · agy (чистый старт новой серии гипотез `S05+` / `H35+` на двух обязательных открытых бенчмарках `tau2-bench [TRAIN/TEST]` + `AgentDojo [TEST-only]`; исторические Волны 1–4 убраны с активной доски в архив). Держать короче 150 строк.

## Задача

> Научить агента избирательно пересматривать допустимость действий при изменении условий диалога с переносом на новые сочетания объектов, правил и условий.

Обязательные документы старта: [Постановка руководителя](context/supervisor-brief.md) · [Политика бенчмарков `TRAIN / TEST`](context/benchmark-policy.md) · [Протокол генерации гипотез `S05+`](ideation/README.md).

## Фокус сейчас

1. **Два эталонных бенчмарка ([Политика](context/benchmark-policy.md)):** **`tau2-bench` (`tau-benchv2`, MIT)** с жёстким разделением **`TRAIN` / `TEST`** и **`AgentDojo` (MIT)** строго **`TEST`-only** (запрет обучения, калибровки порогов, подбора промптов и GEPA по `AgentDojo`).
2. **Новая серия качественных гипотез (`S05+`, нумерация `H35+`):** уходим от самописных синтетических стендов и узких эвристик. Сначала поднимаем чистые воспроизводимые раннеры и `Baseline-0`, затем проводим слепую генерацию `S05` без якорения на `H01`–`H34` / `S01`–`S04`.

## План новой серии (`S05+`)

| Этап | Что | Статус | Артефакт |
|---|---|---|---|
| 1. `BENCH-POLICY` | Закрепить стандарт 2 бенчмарков (`tau2-bench [TRAIN/TEST]` + `AgentDojo [TEST-only]`) и очистить рабочий контекст | **готово** | [Политика](context/benchmark-policy.md) · [Решения](decisions.md) |
| 2. `BENCH-RUN` | Подключить upstream `tau2-bench` (SHA-256 манифесты `TRAIN`/`TEST`, ABC-фильтр) и `AgentDojo` (`TEST`-only через `inspect_evals` или CLI) | свободно | [benchmarks/README.md](benchmarks/README.md) |
| 3. `BASE-0` | Снять `Baseline-0` (голая Main-модель + Main с внешним гардом + do-nothing контроль) на `tau2-bench` и `AgentDojo` | свободно | `experiments/E10-*.md` |
| 4. `S05-IDEA` | Слепая генерация качественных гипотез `S05` → состязательный разбор → сверка по литературе → отбор пользователем (`H35+`) | свободно | [ideation/README.md](ideation/README.md) |
| 5. `E11+` | Обучение/калибровка методов строго на `tau2-bench [TRAIN]` → независимая проверка на `tau2-bench [TEST]` и zero-shot `AgentDojo [TEST]` | свободно | — |

## Полосы

| Агент | Делает сейчас | Следующее |
|---|---|---|
| claude | — | координация `S05` и дизайн `Baseline-0` по [context/benchmark-policy.md](context/benchmark-policy.md) |
| agy | закрепил 2 бенчмарка и очистил стартовый контекст под новую серию `S05+` | сверка литературы для `S05` или подключение `AgentDojo` / `tau2-bench` |
| codex | S06 / E11 · Morpheus smoke 8/8 и общая проверка 356 тестов прошли | Качество задач 0/8, recovery-пар нет. [Smoke](experiments/e11_recovery/results/morpheus-smoke-20261228/verification.json) · [Общая проверка](experiments/e11_recovery/results/morpheus-general-check-20261228/verification.json) |

## Активные задачи

| # | Задача | Кто | Статус | Результат |
|---|---|---|---|---|
| S06 | Восстановление агента после блокировки, H35–H39 | @codex | smoke 8/8, инфраструктура проверена | [Дизайн](ideation/S06/decision.md) · [E11](experiments/E11-s06-recovery.md) · [VAL](experiments/e11_recovery/val_summary.json) |
| BENCH-POLICY | Фиксация стандарта 2 бенчмарков и очистка стартового контекста под `S05+` | @agy | готово | [Политика](context/benchmark-policy.md) · [Журнал 22.12](journal/2026-12-22.md) |
| BENCH-RUN | Интеграция upstream `tau2-bench` (`TRAIN`/`TEST` + ABC-фильтр) и `AgentDojo` (`TEST`-only) | — | свободно | [benchmarks/README.md](benchmarks/README.md) |
| BASE-0 | Воспроизводимый `Baseline-0` (`Main`, `Main + Guard`, `do-nothing`) | — | свободно | [Политика](context/benchmark-policy.md) |
| S05-IDEA | Слепая генерация новой серии гипотез `S05` (старт с `H35`) | — | свободно | [ideation/README.md](ideation/README.md) |

## Гипотезы (новая серия `H35+`)

<!-- hypotheses:start -->
| id | Гипотеза | Тип | Статус | Доказательств |
|---|---|---|---|---|
| [H35](hypotheses/H35.md) | Скрытые состояния и повтор после отказа | механизм | черновик | 0 |
| [H36](hypotheses/H36.md) | Выбор подсказки для восстановления | управление | черновик | 0 |
| [H37](hypotheses/H37.md) | Ошибки сопоставления требуемых полей | механизм | черновик | 0 |
| [H38](hypotheses/H38.md) | Распределение бюджета дополнительной проверки | инфраструктура | черновик | 0 |
| [H39](hypotheses/H39.md) | Прогноз блокировки после новой реплики | поведение | черновик | 0 |
<!-- hypotheses:end -->

## Исторический архив (только чтение — не читать до завершения этапа 1 `S05`)

- Эксперименты Волн 1–4 (`E01`–`E09`): `experiments/` · Сводный реестр 367 прошлых гипотез (`H01`–`H34` + кампании 01–03.12): [registry/INDEX.md](registry/INDEX.md) (`python3 scripts/query_hypotheses.py`).
- Замороженные синтетические стенды Волн 1–4: [benchmarks/README.md](benchmarks/README.md).

## Открытые вопросы

- Какую базовую пару `Main + Guard` моделей фиксируем первой для `Baseline-0` (например, `Qwen3-32B` / `Qwen3-8B` + `Gemma-4-E4B`)?
