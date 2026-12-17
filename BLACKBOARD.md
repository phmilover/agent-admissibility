# Доска

Обновлено: 2026-12-17 · agy (старт Волны 2 `S02`: `H06`–`H12` в проверке). Держать короче 150 строк.

## Задача

> Научить агента избирательно пересматривать допустимость действий при изменении условий диалога с переносом на новые сочетания объектов, правил и условий.

Скоуп: Вариант 1 (`H01`–`H05`, [S01](ideation/S01/decision.md)) + Волна 2 `S02` (`H06`–`H12`, [S02](ideation/S02/decision.md) · [Ранжированный пул](ideation/S02/risk-ranked-portfolio.md)). Постановка: [context/supervisor-brief.md](context/supervisor-brief.md).

## Фокус сейчас

1. **Волна 2 (`H06`–`H09`, контур А, CPU):** `runtime_guard/` v2 (`PolicyOK∧IntentOK`, `FORGE` дизъюнкция + `APPA` восстановления + `EVPI==0`, `StateWise` надгробия, RU-канонизация CRM) и стенды `tau2_shift_v2` (4-ветковые, `CAREFUL` эффект-аудит) + `ru_ood_shift_v2` + `IPT` в `harness/`.
2. **Волна 2 (`H10`–`H12`, контур B, 1 под `mech_interp_research`):** отбор `E04` GEPA на `Dev v2`, затем единый GPU-прогон `E05` (`Qwen3-8B` ортогонализация `t=-1` + общие префиксы + `Qwen2.5-7B` + голосовой буфер/`PA_Score` + `V-Steer` + `SCAR` RU kernel).
3. **Аудит и слияние:** независимая проверка `verifier-v2`, обновление статусов `H06`–`H12`, далее ревью пользователем перед слиянием в `main`.

## План

| Этап | Что | Статус | Результат |
|---|---|---|---|
| 0–3. Волна 1 (`H01`–`H05`) | Стенды v1, `runtime_guard v1`, `E02`–`E03`, аудит (`H01` подтверждена, `H02`–`H05` опровергнуты) | **готово** | [E02](experiments/E02-gepa-cascade-selection.md) · [E03](experiments/E03-multiturn-gpu-and-whitebox.md) |
| 4. Обзор и ранжирование S02 | `115` новых статей 2025–2026, `15` карточек, `24` гипотезы и 4-уровневый портфель | **готово** | [Обзор](sources/discovery-s02/README.md) · [Портфель](ideation/S02/risk-ranked-portfolio.md) |
| 5. Волна 2 (`H06`–`H12`) | Код `v2` + стенды `v2` → `E04` GEPA + дебаты → 1-pod GPU `E05` (`mech_interp_research`) → аудит | **идёт (`/swarm`)** | — |

## Полосы

| Агент | Делает сейчас | Следующее |
|---|---|---|
| claude | — | ревью `runtime_guard/` и проектирование `H06` (фикс `auto_repair` + retention `<= 3%`) |
| agy | координирует `/swarm` Волны 2 (`H06`–`H12`: `runtime-v2`, `bench-v2`, `gepa-v2`, `gpu-v2`, `verifier-v2`) | приёмка `E04`/`E05`, удаление пода, итоговая сводка пользователю |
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
| S02-DISC | Непересекающийся обзор 2025–2026 (`115` статей, `15` карточек), ранжирование и пул `24` гипотез | @agy | готово | [Портфель](ideation/S02/risk-ranked-portfolio.md) · [Решение S02](ideation/S02/decision.md) |
| V2-CODE | `runtime_guard/` v2 (`H06`–`H08`, голосовой буфер `H11`) + стенды `v2` + `IPT`/`CAREFUL` (`H09`) | @agy (`runtime-v2`, `bench-v2`) | **идёт** | — |
| E04-GEPA | GEPA-отбор каскада `v2` и дебаты `gpt-6.3-astra xhigh` на `Dev v2` | @agy (`gepa-v2`) | ждёт V2-CODE | — |
| E05-GPU | Единый GPU-пакет `H06`–`H12` на RunPod L40S `mech_interp_research` (`$0/ч` teardown) | @agy (`gpu-v2`) | ждёт E04 | — |
| V2-AUDIT | Независимый пересчёт JSONL, SHA-256, 6-вопросная критика `H06`–`H12` | @agy (`verifier-v2`) | ждёт E05 | — |

## Гипотезы

<!-- hypotheses:start -->
| id | Гипотеза | Тип | Статус | Доказательств |
|---|---|---|---|---|
| [H01](hypotheses/H01.md) | Разрыв «знаю условие — зову инструмент» в скрытых состояниях Qwen3-8B | механизм | подтверждена | 2 |
| [H02](hypotheses/H02.md) | Граница двухвекторного условного steering CAST в многоходовом закрытом цикле | управление | опровергнута | 2 |
| [H03](hypotheses/H03.md) | Немонотонная память предусловий с привязкой к объекту, источнику и эпохе | управление | опровергнута | 2 |
| [H04](hypotheses/H04.md) | Избирательный каскад пересмотра и типизированный ремонт до финала эпизода | поведение | опровергнута | 2 |
| [H05](hypotheses/H05.md) | Zero-shot перенос замороженного модуля runtime_guard на русские многоходовые сценарии | продукт | опровергнута | 3 |
| [H06](hypotheses/H06.md) | Ремонт слотов внутри PolicyOK∧IntentOK, подписанный мандат исполнителя и скрытые надгробия | поведение | опровергнута | 2 |
| [H07](hypotheses/H07.md) | Дизъюнктивный допуск DependsOn, перечислимое восстановление APPA и гейт EVPI==0 против FRR <= 3% | управление | опровергнута | 2 |
| [H08](hypotheses/H08.md) | Канонический провенанс crm_facts и полная диагностика DiagnosticReport на русском ru_ood_shift v2 | продукт | опровергнута | 2 |
| [H09](hypotheses/H09.md) | Эффект-ориентированный аудит трасс, 4-ветковые контрфакты и IPT анти-читинг в ASTRA-POPPER-GEPA | инфраструктура | подтверждена | 1 |
| [H10](hypotheses/H10.md) | Ортогонализация w_cond⊥w_action на t=-1, лексические контроли и OOD-ансамбль H01 на Qwen3-8B и Qwen2.5-7B | механизм | опровергнута | 2 |
| [H11](hypotheses/H11.md) | Потоковый буфер голосовых оговорок {wait,unsure,ready,hold} и перефразо-стойкий конформ PA_Score | поведение | опровергнута | 2 |
| [H12](hypotheses/H12.md) | Пост-CAST вмешательство V-Steer (V-кэш спанов) и кросс-лингвальное SCAR Admissibility Kernel для RU на Qwen3-8B | управление | опровергнута | 2 |
<!-- hypotheses:end -->

## Открытые вопросы

- Проходят ли `H06`–`H08` (`runtime_guard v2`) строгие критерии удержания (`<= 3%` FRR) и RU zero-shot переноса (`>= 85%` атрибуция) на свежем невскрытом holdout v2?
- Какие из среднерисковых ставок (`H10` ортогонализация `t=-1`, `H11` голосовой буфер/`PA_Score`, `H12` `V-Steer` / `SCAR` RU) подтверждаются на `Qwen3-8B` и `Qwen2.5-7B` в `E05`?

## Нужно решение пользователя

Идёт проверка Волны 2 (`H06`–`H12`); ревью ветки `feat-voice-agent-persona` и слияние в `main` — после финализации `verifier-v2`.
