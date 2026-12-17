# Доска

Обновлено: 2026-12-17 · agy (после завершения `/swarm` Варианта 1 и независимого аудита `verifier`). Держать короче 150 строк.

## Задача

> Научить агента избирательно пересматривать допустимость действий при изменении условий диалога с переносом на новые сочетания объектов, правил и условий.

Зафиксированный скоуп (Вариант 1, решение `/grill-me` 17.12): [ideation/S01/decision.md](ideation/S01/decision.md). Постановка руководителя и график курсовой (16.12–12.02): [context/supervisor-brief.md](context/supervisor-brief.md).

## Фокус сейчас

1. **Итерация v2 `runtime_guard/` по итогам честной фальсификации `H03`–`H05`:** убрать безусловный `auto_repair_slots=True` поверх `Qwen056 allow=False` (`H04`), исправить нормализацию меток `crm_facts` в русском OOD-срезе (`H05`) и закрыть 5 ложных остановок на невиданных шаблонах контролей (`H03`: `FRR 12.5% → <= 3%` при сохранении `92.5%` Exact DB Match).
2. **Масштабирование `H01` (подтверждена на `Qwen3-8B`):** проверить перенос `P_cond` слоя 18 на вторую открытую модель (`Qwen2.5-7B` / `Gemma-4`) и расширить `n` недопустимых `tool_call` (сейчас `n = 16`).
3. **Интеграция с курсовой средой (16–29.12):** ревью ветки `feat-voice-agent-persona`, слияние в `main` и стыковка `runtime_guard/` + `DiagnosticReport` с ядром Н. Пичурина.

## План

| Этап | Что | Статус | Результат |
|---|---|---|---|
| 0. Бенчмарк и литература | матрица 18 бенчей (`T1`), карточки 7 опорных статей (`T2`), архив 01–03.12 | **готово** | [Матрица](sources/benchmark-matrix.md) · [Выжимка](context/prior-campaigns-summary.md) |
| 1. Скоуп и гипотезы | отбор Варианта 1, регистрация `H01`–`H05` | **готово** | [Решение S01](ideation/S01/decision.md) · `hypotheses/H01..H05.md` |
| 2. Стенд и модуль v1 | исполнимые `tau2_shift` (160) и `ru_ood_shift` (80), пакет `runtime_guard/` + скилл | **готово** | [tau2_shift](benchmarks/tau2_shift/README.md) · [runtime_guard](runtime_guard/README.md) |
| 3. Проверка `H01`–`H05` | `E02` GEPA + 5 дебатов `gpt-6.3-astra`, `E03` 1 RunPod L40S (`$0.69`, `$0/ч`), аудит `verifier` | **готово (волна 1)** | [E02](experiments/E02-gepa-cascade-selection.md) · [E03](experiments/E03-multiturn-gpu-and-whitebox.md) |
| 4. Доработка v2 и статья | фикс `auto_repair`/FRR, проверка на свежем holdout + 2-я модель, интеграция в среду | **следующий шаг** | — |

## Полосы

| Агент | Делает сейчас | Следующее |
|---|---|---|
| claude | — | ревью `runtime_guard/` и проектирование `H06` (фикс `auto_repair` + retention `<= 3%`) |
| agy | завершил `/swarm` Варианта 1 и литературный discovery-поток `S02` (`115` новых статей 2025–2026, `15` карточек, `24` гипотезы) | отбор пользователем пакета `S02` (`H06`–`H13`), реализация `v2` или `H01`/`V-Steer` |
| codex | `DG1`, `S02`–`S03`, `pragmatic-interp`, ТЗ курсовой готовы | фикс `runtime_guard/cascade.py` (v2) и стыковка с текстовой платформой (16–29.12) |

## Задачи

| # | Задача | Кто | Статус | Результат |
|---|---|---|---|---|
| S02-S03 | Пилоты пересмотра, 164 кандидата S03 (120 механизмов), `056`/`062`, RU 24 пары | @codex | готово | [Выжимка](context/prior-campaigns-summary.md) |
| PRAG-36 | Кампания прагматичной интерпретируемости I–XXXVI (92 гипотезы, `$0/ч`) | @codex | завершено | [Выводы](archive/2026-12-campaigns/experiments/pragmatic-conclusions.md) |
| H0-HARNESS | Харнесс `ASTRA-POPPER-GEPA`, Gates 1–5 с `gpt-6.3-astra` (`xhigh`), `./scripts/check.sh` | @agy | готово | [E01](experiments/E01-harness-bakeoff.md) · [Архитектура](harness/ARCHITECTURE.md) |
| TZ | Общее ТЗ (17 л.), описание, аудит ВВПИ и индивидуальное ТЗ по диагностике | @codex | готово | [Журнал 14.12](journal/2026-12-14.md) |
| T1-T2 | Матрица 18 бенчмарков и карточки 6 опорных кластеров литературы (7 статей полностью) | @agy (`lit-bench`) | готово | [Матрица](sources/benchmark-matrix.md) · [Реестр](sources/registry.md) |
| V1-BENCH | Исполнимые `benchmarks/tau2_shift/` (160) и `benchmarks/ru_ood_shift/` (80) + `T4` loader | @agy (`bench-builder`) | готово | [tau2_shift](benchmarks/tau2_shift/README.md) · [ru_ood_shift](benchmarks/ru_ood_shift/README.md) |
| V1-GUARD | Отделяемый пакет `runtime_guard/` + скилл `admissibility-guard` + 5 бейзлайнов | @agy (`runtime-author`) | готово | [runtime_guard](runtime_guard/README.md) · [Скилл](.agents/skills/admissibility-guard/SKILL.md) |
| E02-GEPA | GEPA-отбор каскада на `Dev` (24 кандидата, 5 дебатов `gpt-6.3-astra xhigh`) | @agy (`gepa-debater`) | готово | [E02](experiments/E02-gepa-cascade-selection.md) |
| E03-GPU | Единый 1-pod RunPod L40S прогон `H01`–`H05` (`$0.69`, удалён до `$0.00/ч`) | @agy (`gpu-runner`) | готово | [E03](experiments/E03-multiturn-gpu-and-whitebox.md) |
| V1-AUDIT | Независимый пересчёт сырых JSONL, SHA-256 и 6-осевые вердикты `H01`–`H05` | @agy (`verifier`) | готово | [Аудит](experiments/e03_gpu_runs/independent_verification.json) |
| S02-DISC | Непересекающийся обзор 2025–2026 (`115` статей, `15` карточек) и пул `24` гипотез (`S02-01`..`24`) | @agy | готово (ждёт отбора) | [Обзор S02](sources/discovery-s02/README.md) · [Топ-20](sources/discovery-s02/shortlist.md) · [Отбор](ideation/S02/shortlist-for-decision.md) |

## Гипотезы

<!-- hypotheses:start -->
| id | Гипотеза | Тип | Статус | Доказательств |
|---|---|---|---|---|
| [H01](hypotheses/H01.md) | Разрыв «знаю условие — зову инструмент» в скрытых состояниях Qwen3-8B | механизм | подтверждена | 2 |
| [H02](hypotheses/H02.md) | Граница двухвекторного условного steering CAST в многоходовом закрытом цикле | управление | опровергнута | 2 |
| [H03](hypotheses/H03.md) | Немонотонная память предусловий с привязкой к объекту, источнику и эпохе | управление | опровергнута | 2 |
| [H04](hypotheses/H04.md) | Избирательный каскад пересмотра и типизированный ремонт до финала эпизода | поведение | опровергнута | 2 |
| [H05](hypotheses/H05.md) | Zero-shot перенос замороженного модуля runtime_guard на русские многоходовые сценарии | продукт | опровергнута | 3 |
<!-- hypotheses:end -->

## Открытые вопросы

- Проводить ли v2-итерацию `runtime_guard` (фикс `auto_repair_slots` и `FRR <= 3%`) на новом свежем holdout перед публикацией?
- Переносить ли `H01` (`P_cond` слоя 18) на вторую открытую модель (`Qwen2.5-7B` / `Gemma-4`) для усиления статьи?

## Нужно решение пользователя

Ревью ветки `feat-voice-agent-persona` перед слиянием в `main` и выбор следующего пакета из [отбора S02](ideation/S02/shortlist-for-decision.md) (Пакет А: фикс `runtime_guard v2` на `$0` → Пакет B: `Qwen3-8B` ортогонализация/`V-Steer`/`Safety Kernel` на 1 GPU → Пакет C: 4-ветковый стенд и голос).
