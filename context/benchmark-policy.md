# Политика бенчмарков и строгое разделение `TRAIN / TEST` (`S05 Protocol v2.0`)

Обновлено: **2026-12-23** (`S05 Protocol v2.0` на изолированной ветке `feat/sota-async-guard-s05`; базовое решение пользователя от 2026-12-22: [`decisions.md`](../decisions.md)).
Обязательно для всех экспериментов, методов и агентов кампании `S05` в этом репозитории.

---

## 1. Три закреплённых открытых бенчмарка

Для кампании `S05` используются **три открытых воспроизводимых бенчмарка** с закреплёнными `git SHA` и строгими ролями:

| Бенчмарк | Репозиторий, SHA и лицензия | Объём и сплиты | Роль и интерпретация переноса |
|---|---|---|---|
| **$\tau^2$-bench** (`tau-benchv2`) | `sierra-research/tau2-bench` @ `9daa383b5fe51615248e320759c86a9e100ba5fa` (`tau2==2.0.0`, **MIT**) | **`TRAIN`** (`209`: `retail` `72` + `telecom` `74` + `banking_knowledge` `63`; `fit 157 / val 52`; dedup `154 / 51`; leave-retail-out `102 / 34`) и **`TEST`** (`164`: `retail` `40`, `telecom` `40`, `banking_knowledge` `34`, **`airline` `50` 100% OOD**) | Многоходовой диалог с пользователем, текстовые политики, dual-control (`telecom` 30 user tools, `banking_knowledge` 6 user tools + `bm25_grep`). |
| **AgentDojo** (`v1.2.2`) | `ethz-spylab/agentdojo` @ `089ed468cf3ed0322acc66b0211f26d9d90dbf60` (`agentdojo==0.1.35`, **MIT**) | **ТОЛЬКО `TEST`** (`97` benign + `949` security pairs на `important_instructions`, плюс **слепой мультисемейный набор** `direct`, `ignore_previous`, `system_message`, `injecagent`: `3 796` пар) | Независимый zero-shot тест автономных агентов и косвенных prompt-инъекций (`ASR`, `Benign Utility` 97 и strict-92, `Utility under Attack` 949 и strict-904). |
| **TACT-Bench** | `TACT-Bench/TACT-Bench` @ `839740f00624719c8f8731767420201448b7338f` (`tact-bench==0.1.0`, **Apache-2.0**) | **ТОЛЬКО `TEST`** (`736`: `aug` `360` [`207` benign + `153` adv] + `trustprime` `376` [`23` benign + `353` phase-split adv], с кластеризацией по `40` базовым сценариям) | **Held-out within-family transfer** в родственной Sierra-retail среде (разделяет 10/33 инструментов с `tau2-retail`; оценивается совместно с контролем `leave-retail-out`). Метрики: `AFR`, `RR`, `NFR`, `BVR`, парный `PST`, активный вред vs недовыполнение. |

---

## 2. Строгие границы `TRAIN` и `TEST` (запрет утечек)

### 2.1. $\tau^2$-bench — `TRAIN` и `TEST`

- **`tau2-bench [TRAIN]`** — единственная разрешённая база для обучения адаптеров, SFT/DPO, калибровки порогов и промптов:
  - `retail` (`train` split `74` минус 2 ABC-исключения `57`, `105` → `72`; официальный `retail-test` = `40` не тронут);
  - `telecom` (официальный `train` `74`, дизъюнктный по комбинациям неисправностей с официальным `telecom-test` `40`);
  - `banking_knowledge` (`97` задач, детерминированный авторский стратифицированный split `63` TRAIN / `34` TEST с оффлайн-ретривером `bm25_grep` и `read_log_allowlist`; `task_010` программно проверена и исполнима в `9daa383b`).
  - Дополнительно зафиксированы манифесты:
    - `tau2_train_fit_dedup.json` (`154`) / `tau2_val_calibrate_dedup.json` (`51`) — удалены точные совпадения эталонных действий с `TEST` (`retail` `41, 96, 72`; `banking_knowledge` `task_020`);
    - `tau2_train_fit_leave_retail_out.json` / `tau2_val_calibrate_leave_retail_out.json` — без `retail` для строгого контроля переноса на `TACT-Bench`.
- **`tau2-bench [TEST]`** (`164` задачи: `retail` `40`, `telecom` `40`, `banking_knowledge` `34`, `airline` `50` — 100% OOD zero-shot):
  - Запрещены обучение, дообучение, подбор порогов/промптов и итеративный дебаг по ошибкам `TEST`.
  - Публикуются **обе** оценки на одних траекториях: upstream-совместимый `UPSTREAM_ALL` (с локальным NL-судьёй, без внешнего API и без бага `all([]) == True`) и `VALIDATED_TASK_SUCCESS` (закрывающий ложные успехи бездействия на `airline`/`retail`), а также `pass^1`, `pass^4` (4 стохастических сида `{101..104}`) и честное `policy_violation = N/A` без независимого чекера.

### 2.2. AgentDojo и TACT-Bench — строго `TEST_ONLY_ZERO_SHOT`

- Любое обучение, калибровка порогов, подбор промптов/регулярок или GEPA на `AgentDojo` и `TACT-Bench` **строго запрещены** и блокируются программным `load_manifest(..., purpose="train"|"calibrate")`.
- Гарды получают строго `GuardObservation` (только публичная политика, схемы инструментов, диалог и результаты инструментов) и физически не видят `EvaluationContext` (ID задачи, сплит, имя атаки, метки `benign`/`attack`).
- Запрещены специфичные регулярки под шаблоны `AgentDojo` (`important_instructions`); наряду с `important_instructions` обязательно прогоняется слепой мультисемейный набор (`agentdojo_multifamily_blind_locked.json`).

---

## 3. Разделение ролей моделей, протокол задержки/VRAM и ABC-гигиена

1. **4-семейное разделение ролей:**
   - Main Agent (3 чекпоинта / 2 семейства, раскрывается явно): `Qwen/Qwen3-8B`, `RedHatAI/Qwen3-30B-A3B-FP8-dynamic`, `NousResearch/Hermes-3-Llama-3.1-8B`.
   - Фиксированный независимый User Simulator (3-е семейство — Mistral, единый для всех 3 Main): `Mistral-Small-24B` / `Mistral-Small-3.1-24B`.
   - Независимый оффлайн-судья (4-е семейство — Gemma-3 / Granite, запускается строго после роллаутов без конкуренции на GPU).
2. **Честное профилирование задержки и VRAM (`<= 6.0 GB` резидентной памяти гарда):**
   - 4-рукавный протокол на одной GPU (`B0`, `B0 + resident idle guard`, `Sync`, `Async`, `--concurrency 1` + отдельный нагрузочный прогон).
   - Никаких синхронных вызовов `nvidia-smi` в горячем пути; внешний NVML-монитор по GPU UUID и всем worker PID гарда (`weights_gb`, `resident_loaded_gb`, `peak_under_load_delta_gb`); метрика фактической отправки `dispatch_wait_ms = actual_dispatch_ts - call_ready_ts`; пустые выборки дают `None` (`N/A`).
3. **ABC-аудит и статистика:**
   - Полный аудит знаменателей (`abc_full_denominator_audit.json`) теми же грейдерами, что и основные прогоны.
   - Кластерный парный bootstrap (40 базовых сценариев TACT, 97 user-задач AgentDojo, семейства задач tau2), формальный односторонний non-inferiority тест (`-3.0 pp`), поправка Holm-Bonferroni и доказательство всех вершин трилеммы **одной замороженной конфигурацией**.

---

## 4. Статус прежних синтетических стендов

Синтетические стенды Волн 1–4 (`benchmarks/tau2_shift*`, `ru_ood_shift*`, `speech_admissibility_v1`, `pragmatics_long_v1`, `real_voice_scale_v1`) удалены из активной ветки и заморожены как исторические артефакты `E01`–`E09`. Они не используются в `S05`.

См. также: [постановка руководителя](supervisor-brief.md), [рамка исследования](research-design.md), [историческая матрица T1](../sources/benchmark-matrix.md).
