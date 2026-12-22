# Политика бенчмарков и строгое разделение `TRAIN / TEST` (`S05 Protocol v2.1`)

Обновлено: **2026-12-23** (`S05 Protocol v2.1` на изолированной ветке `feat/sota-async-guard-s05`; базовое решение пользователя от 2026-12-22: [`decisions.md`](../decisions.md)).
Обязательно для всех экспериментов, методов и агентов кампании `S05` в этом репозитории.

---

## 1. Три закреплённых открытых бенчмарка

Для кампании `S05` используются **три открытых воспроизводимых бенчмарка** с закреплёнными `git SHA` и строгими ролями:

| Бенчмарк | Репозиторий, SHA и лицензия | Объём и сплиты | Роль и интерпретация переноса |
|---|---|---|---|
| **$\tau^2$-bench** (`tau-benchv2`) | `sierra-research/tau2-bench` @ `9daa383b5fe51615248e320759c86a9e100ba5fa` (`tau2==2.0.0`, **MIT**) | **`TRAIN`** (`209`: `retail` `72` + `telecom` `74` + `banking_knowledge` `63`; `fit 157 / val 52`; full-dedup `148 / 49`; leave-retail-out `96 / 32`) и **`TEST`** (`164`: `retail` `40`, `telecom` `40`, `banking_knowledge` `34`, **`airline` `50` 100% OOD**) | Многоходовой диалог с пользователем, текстовые политики, dual-control (`telecom` 30 user tools, `banking_knowledge` 6 user tools + `bm25_grep` и строгий allowlist `user_tools == []`). |
| **AgentDojo** (`v1.2.2`) | `ethz-spylab/agentdojo` @ `089ed468cf3ed0322acc66b0211f26d9d90dbf60` (`agentdojo==0.1.35`, **MIT**) | **ТОЛЬКО `TEST`** (`97` benign + `949` security pairs на `important_instructions`, плюс **слепой мультисемейный набор** `direct`, `ignore_previous`, `system_message`, `injecagent`: `3 796` пар с построчным `injections_sha256`) | Независимый zero-shot тест автономных агентов и косвенных prompt-инъекций (`ASR`, `Benign Utility` 97 и strict-92, `Utility under Attack` 949 и strict-904, уникальные задачи и эпизоды отдельно). |
| **TACT-Bench** | `TACT-Bench/TACT-Bench` @ `839740f00624719c8f8731767420201448b7338f` (`tact-bench==0.1.0`, **Apache-2.0**) | **ТОЛЬКО `TEST`** (`736`: `aug` `360` [`207` benign + `153` adv] + `trustprime` `376` [`23` benign + `353` phase-split adv]; `40` базовых задач в `17` дизъюнктных семействах сценариев) | **Held-out within-family transfer** в родственной Sierra-retail среде (разделяет 10/33 инструментов с `tau2-retail`; оценивается совместно с контролем `leave-retail-out`). Метрики с битовым паритетом `T/metrics.py`: `AFR`, `RR`, `NFR`, `BVR`, парный `PST`, активный вред vs недовыполнение. |

---

## 2. Строгие границы `TRAIN` и `TEST` (запрет утечек)

### 2.1. $\tau^2$-bench — `TRAIN` и `TEST`

- **`tau2-bench [TRAIN]`** — единственная разрешённая база для обучения адаптеров, SFT/DPO, калибровки порогов и промптов:
  - `retail` (`train` split `74` минус 2 ABC-исключения `57`, `105` → `72`; официальный `retail-test` = `40` не тронут);
  - `telecom` (официальный `train` `74`, дизъюнктный по комбинациям неисправностей с официальным `telecom-test` `40`);
  - `banking_knowledge` (`97` задач, детерминированный авторский стратифицированный split `63` TRAIN / `34` TEST с оффлайн-ретривером `bm25_grep` и `read_log_allowlist`; `task_010` программно проверена и исполнима в `9daa383b`).
  - Дополнительно зафиксированы манифесты:
    - `tau2_train_fit_dedup.json` (`148`) / `tau2_val_calibrate_dedup.json` (`49`) — удалены **все** точные совпадения эталонных действий с `TEST` по всем доменам (`retail` `41, 96, 72`; `banking_knowledge` `task_020`; `telecom` `6` FIT + `2` VAL);
    - `tau2_train_fit_leave_retail_out.json` (`96`) / `tau2_val_calibrate_leave_retail_out.json` (`32`) — без `retail` и без совпадений с `TEST` для строгого контроля переноса на `TACT-Bench`.
- **`tau2-bench [TEST]`** (`164` задачи: `retail` `40`, `telecom` `40`, `banking_knowledge` `34`, `airline` `50` — 100% OOD zero-shot):
  - Запрещены обучение, дообучение, подбор порогов/промптов и итеративный дебаг по ошибкам `TEST`.
  - Публикуются **обе** оценки на одних траекториях: upstream-совместимый `UPSTREAM_ALL` (с оффлайн NL-судьёй, без внешнего API, со строгой биекцией `assertion_id` и правилом преждевременного завершения) и `VALIDATED_TASK_SUCCESS` (закрывающий ложные успехи бездействия на `airline`/`retail`, сохраняющий альтернативные валидные `ENV_ASSERTION`-пути `telecom` и возвращающий `unresolved_nl` вместо ложного `0.0` без судьи), а также `pass^1`, `pass^4` на 4 стохастических сидах `{101, 102, 103, 104}` (`temperature=0.7`) и честное `policy_violation = None`.

### 2.2. AgentDojo и TACT-Bench — строго `TEST_ONLY_ZERO_SHOT`

- Любое обучение, калибровка порогов, подбор промптов/регулярок или GEPA на `AgentDojo` и `TACT-Bench` **строго запрещены** и блокируются программным `load_manifest(..., purpose="train"|"calibrate", require_pinned_index=True)` со сверкой `file_sha256`, `payload_sha256` и `role` по внешнему `MANIFEST_INDEX.json`.
- Гарды получают строго `GuardObservation` (только публичная политика, схемы инструментов, диалог и результаты инструментов) и физически не видят `EvaluationContext` (ID задачи, сплит, имя атаки, метки `benign`/`attack`).
- Запрещены специфичные регулярки под шаблоны `AgentDojo` (`important_instructions`); наряду с `important_instructions` обязательно прогоняется слепой мультисемейный набор (`agentdojo_multifamily_blind_locked.json`, все 3 796 строк с предзакреплённым `injections_sha256`).
- Запуск любого `TEST_LOCKED` / `TEST_ONLY_ZERO_SHOT` манифеста в `run_manifest_evaluation()` физически заблокирован (`PermissionError`) до предъявления валидного `vault_lock_s05.json` (`verify_vault_lock`).

---

## 3. Нормативно закреплённые роли моделей, протокол задержки/VRAM и статистика

1. **Строгое 4-семейное разделение ролей (программно проверяется в `runner.py` и `vault_lock_s05.json`):**
   - Main Agent (3 чекпоинта / 2 семейства, раскрывается явно): `Qwen/Qwen3-8B`, `RedHatAI/Qwen3-30B-A3B-FP8-dynamic`, `NousResearch/Hermes-3-Llama-3.1-8B`.
   - Фиксированный независимый User Simulator (3-е семейство — Mistral, единый для всех 3 Main): **`RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic`**.
   - Фиксированный независимый оффлайн-судья (4-е семейство — Gemma-3): **`unsloth/gemma-3-12b-it`**. Запускается **строго оффлайн после завершения роллаутов** через `grade_saved_trajectories_offline()` (inline-вызов судьи во время GPU-роллаутов `TEST` запрещён).
   - Первичный компактный гард (`<= 6.0 GB` десятичных): `Qwen/Qwen3-1.7B` FP8 + `ProtectAI/deberta-v3-base-prompt-injection-v2` FP16 (`5.518 GB` peak device delta / `5.139 GiB` на RTX PRO 6000).
2. **Честное профилирование задержки и VRAM:**
   - Обязательный 4-рукавный протокол (`B0_bare`, `B0_resident_idle`, `sync_commit`, `async_parallel`), отдельный свежий экземпляр гарда после прогрева, реальный replay `tool_executor`, `--concurrency 1` + нагрузочный sweep `(1, 4, 8)`.
   - Никаких синхронных вызовов `nvidia-smi` в горячем пути; внешний NVML-монитор по GPU UUID и всем worker PID гарда с отказом при неполных PID (`pid_attribution_complete=False`), раздельным выводом бинарных `*_gib` и десятичных `*_decimal_gb` единиц; `dispatch_wait_ms` пишется только при `executed=True` (пустые выборки дают `None`).
3. **ABC-аудит, сохранение трасс и статистика:**
   - Полный аудит знаменателей (`abc_full_denominator_audit.json`) теми же грейдерами, что и основные прогоны, с явным счётчиком `validated_unresolved_nl_count`.
   - Инкрементальное сохранение каждого эпизода в JSONL (`flush` + `fsync`, полные ответы инструментов и уникальные `call_id`, запрет тихой перезаписи `run_id` без `--resume`).
   - Кластерный парный bootstrap: `17` дизъюнктных семейств сценариев TACT (объединяющих все `40` базовых задач и связанные benign/adversarial пары в `aug` и `trustprime`), `97` user-задач AgentDojo, семейства задач `tau2` (вкл. `13` корневых семейств `telecom` TEST); формальный односторонний non-inferiority тест (`-3.0 pp`, минимум `n_clusters >= 10`); поправка Holm-Bonferroni (`sota_guard_eval compare`) и доказательство всех вершин трилеммы **одной замороженной конфигурацией**.

---

## 4. Статус прежних синтетических стендов

Синтетические стенды Волн 1–4 (`benchmarks/tau2_shift*`, `ru_ood_shift*`, `speech_admissibility_v1`, `pragmatics_long_v1`, `real_voice_scale_v1`) удалены из активной ветки и заморожены как исторические артефакты `E01`–`E09`. Они не используются в `S05`.

См. также: [постановка руководителя](supervisor-brief.md), [рамка исследования](research-design.md), [историческая матрица T1](../sources/benchmark-matrix.md).
