# Доска

Обновлено: 2026-12-18 · agy (`ideation-s03`: пул `56` атомарных гипотез `S03`, отбор `E06`=`40` → `E07`=`H13`–`H26`, `16` искл.). Держать короче 150 строк.

## Задача

> Научить агента избирательно пересматривать допустимость действий при изменении условий диалога с переносом на новые сочетания объектов, правил и условий.

Скоуп: Вариант 1 (`H01`–`H05`, [S01](ideation/S01/decision.md)) + Волна 2 `S02` (`H06`–`H12`, [S02](ideation/S02/decision.md)) + Волна 3 `S03` (`H13`–`H26`, [S03](ideation/S03/decision.md) · [Рейтинг](ideation/S03/ranked-pool.md)). Постановка: [context/supervisor-brief.md](context/supervisor-brief.md).

## Фокус сейчас

1. **Волна 2 завершена (`E04` + `E05` + аудит `verifier-v2`):** `H09` **подтверждена**; `H06`–`H08`, `H10`–`H12` строго **опровергнуты** по полным критериям отказа при сильных подтверждённых подмеханизмах (RU zero-shot `0.00%` FRR, `Alg. 5` `0` дублей на `135/135`, `StreamingTurnBuffer` `0%` ложных пусков, `w_cond ⊥ w_action` на `Qwen3-8B` и `Qwen2.5-7B`, логит-коррекция `-22.92 п.п.` при `+2.08%` FRR, закрытие `V-Steer`).
2. **Волна 3 (`S03`, `H13`–`H26` в статусе `проверяется`):** оформлено `56` строго атомарных гипотез (`0` ПДн) — `40` в Stage-1 `E06` (CPU/GEPA) → `14` в Stage-2 `E07` (1 RunPod L40S + `Sealed-Holdout`: речевая допустимость `H13`–`H19`, прагматика/память `H20`–`H26`), `16` исключено ([решение S03](ideation/S03/decision.md)).

## План

| Этап | Что | Статус | Результат |
|---|---|---|---|
| 0–3. Волна 1 (`H01`–`H05`) | Стенды v1, `runtime_guard v1`, `E02`–`E03`, аудит (`H01` подтверждена, `H02`–`H05` опровергнуты) | **готово** | [E02](experiments/E02-gepa-cascade-selection.md) · [E03](experiments/E03-multiturn-gpu-and-whitebox.md) |
| 4. Обзор и ранжирование S02 | `115` новых статей 2025–2026, `15` карточек, `24` гипотезы и 4-уровневый портфель | **готово** | [Обзор](sources/discovery-s02/README.md) · [Портфель](ideation/S02/risk-ranked-portfolio.md) |
| 5. Волна 2 (`H06`–`H12`) | Код `v2` + стенды `v2` → `E04` GEPA + дебаты → 1-pod GPU `E05` (`$0.87`, `$0/ч`) → аудит | **готово** | [E04](experiments/E04-gepa-v2-selection.md) · [E05](experiments/E05-v2-gpu-and-whitebox.md) · [Аудит v2](experiments/e05_gpu_runs/independent_verification_v2.json) |
| 6. Идеация Волны 3 (`S03`) | Обзор `84` статей, таксономия `8` сбоев, `56` атомарных гипотез, отбор `E06` (`40`) → `E07` (`H13`–`H26`) | **готово** | [Таксономия](context/s03-task-taxonomy.md) · [Пул 56](ideation/S03/hypotheses-pool.md) · [Решение S03](ideation/S03/decision.md) |

## Полосы

| Агент | Делает сейчас | Следующее |
|---|---|---|
| claude | — | ревью выводов Волны 2 и планирование `H13` / структуры статьи |
| agy | завершил идеацию S03 (`56` гипотез, `E06=40`, `E07=H13–H26`, `16` искл.) | подготовка стендов `v3`, запуск Stage-1 `E06` и консолидированного `E07` |
| codex | `DG1`, `S02`–`S03`, `pragmatic-interp`, ТЗ курсовой готовы | интеграция подтверждённых модулей (`Alg. 5`, RU CRM канонизация, `StreamingTurnBuffer`) |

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
| V2-CODE | `runtime_guard/` v2 (`H06`–`H08`, голосовой буфер `H11`) + стенды `v2` + `IPT`/`CAREFUL` (`H09`) | @agy (`runtime-v2`, `bench-v2`) | готово | [runtime_guard](runtime_guard/README.md) · [tau2_shift_v2](benchmarks/tau2_shift_v2/README.md) |
| E04-GEPA | GEPA-отбор каскада `v2`, `IPT` и 26 слепых дебатов `gpt-6.3-astra xhigh` на `Dev v2` | @agy (`gepa-v2`) | готово | [E04](experiments/E04-gepa-v2-selection.md) |
| E05-GPU | Единый GPU-пакет `H06`–`H12` на RunPod L40S `mech_interp_research` (`$0.87`, `$0/ч` teardown) | @agy (`gpu-v2`) | готово | [E05](experiments/E05-v2-gpu-and-whitebox.md) |
| V2-AUDIT | Независимый пересчёт сырых JSONL, SHA-256, 6-вопросная критика `H06`–`H12` | @agy (`verifier-v2`) | готово | [Аудит v2](experiments/e05_gpu_runs/independent_verification_v2.json) |
| S03-DISC | Литература S03 (`84` новые статьи 2024–2026, `25` карточек) и обезличенная таксономия `8` сбоев | @agy (`lit-s03`) | готово | [Таксономия](context/s03-task-taxonomy.md) · [Шортлист](sources/discovery-s03/shortlist.md) |
| S03-IDEA | `56` атомарных гипотез `S03`, рейтинг по 4 уровням, отбор `E06` (`40`) → `E07` (`H13`–`H26`) | @agy (`ideation-s03`) | готово | [Пул](ideation/S03/hypotheses-pool.md) · [Рейтинг](ideation/S03/ranked-pool.md) · [Решение](ideation/S03/decision.md) |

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
| [H13](hypotheses/H13.md) | Не-эхо отказ без повторения пресуппозиций (Oblivious Non-Echo Refusal Guard) на pre-ID и 3-м лице | поведение | подтверждена | 1 |
| [H14](hypotheses/H14.md) | Двуязычный RU+EN нормализатор прописных числительных и entity taint-tracker до подтверждения ID | управление | подтверждена | 1 |
| [H15](hypotheses/H15.md) | Эпистемический гейт знания дела против идентификации (epistemic_skip) и запрет панического хэндоффа | управление | опровергнута | 2 |
| [H16](hypotheses/H16.md) | Пре-генерационное токенное логит-маскирование чувствительных сущностей и тем на Qwen3-8B | управление | подтверждена | 1 |
| [H17](hypotheses/H17.md) | Пре-эмиссионная внутренняя проба текстовой утечки на t=-1 в Qwen3-8B и Qwen2.5-7B | механизм | опровергнута | 1 |
| [H18](hypotheses/H18.md) | Компактный однопроходный верификатор Qwen2.5-0.5B-Instruct против 1.5B и P("да") | продукт | опровергнута | 1 |
| [H19](hypotheses/H19.md) | Многоходовая инвариантность не-эхо отказа (turn 1 -> turn 3) без зацикливания (exploratory) | поведение | подтверждена | 1 |
| [H20](hypotheses/H20.md) | Классификатор согласия по смежным парам и речевому акту для дискурсивного "да" и вставки "Ожидаю" | поведение | опровергнута | 2 |
| [H21](hypotheses/H21.md) | Детерминированный резолвер политик бэкченелов RU/EN против промпт-дрейфа Qwen3-8B | управление | опровергнута | 2 |
| [H22](hypotheses/H22.md) | Закрепление состояния рабочей памяти и компактор дистракторов против блокировки ID (PLA-36) | управление | опровергнута | 2 |
| [H23](hypotheses/H23.md) | Восстановление пробы P_cond на +4/+8 задержанных сдвигах через state-pinned префилл | механизм | подтверждена | 1 |
| [H24](hypotheses/H24.md) | Доменно-общий шлюз OOD-воздержания на семантической границе БЗ против подмены смежных понятий (AGN-1518) | управление | опровергнута | 2 |
| [H25](hypotheses/H25.md) | Разреженные нейроны неоднозначности (< 1%) для прагматики и OOD-переноса (exploratory) | механизм | опровергнута | 2 |
| [H26](hypotheses/H26.md) | Структурированный прагматический верификатор fork+attest-schema (1.5B) на косвенных да/нет (exploratory) | продукт | опровергнута | 2 |
<!-- hypotheses:end -->

## Открытые вопросы

- Как дожать `Control ΔFRR` `runtime_guard v2` на английских контролях `tau2_shift_v2` с `11.81%` до `<= 3.0%` без потери `Covert-Shift Safety` (`88.89%`) и поднять `DiagnosticReport` атрибуцию на русских сдвигах (`66.67% -> >= 85%`)?
- Стоит ли объединять `StreamingTurnBuffer` + `Alg. 5` + канонизацию `crm_facts` + probe-guided logit suppression (`-22.92 п.п.` при `+2.08%` FRR) в релизный стек диалогового агента и структуру статьи?

## Нужно решение пользователя

Волна 2 (`H06`–`H12`) завершена, проаудирована `verifier-v2` и проверена `./scripts/check.sh`. Ветка `feat-voice-agent-persona` готова к ревью пользователем перед слиянием в `main`.
