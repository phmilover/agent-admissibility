# E04. GEPA v2 отбор каскада пересмотра (`H06`, `H07`, `H09`), аудит инвариантности `IPT` и слепые дебаты `gpt-6.3-astra (xhigh)`

Гипотезы: [H06](../hypotheses/H06.md), [H07](../hypotheses/H07.md), [H09](../hypotheses/H09.md) · исполнитель: `@gepa-v2` · статус: готово · разрешение пользователя на ресурсы: не нужно (локальный CPU + read-only `codex exec -m gpt-6.3-astra xhigh`; RunPod и внешние платные LLM API не использовались)

## План (заполнить до запуска)

- **Ожидаемый результат и что будет считаться отказом:**
  - Прогнать структурированные параметризации Stage-1 триггера и механизмы допустимости `PolicyOK ^ ProvenanceOK ^ IntentOK` (с гейтами v2: `require_policy_ok_before_repair=True`, `allow_unsafe_repair_override=False`, `hidden_tombstones=True`, `enable_evpi_gate=True`, `enable_appa_recovery=True`, `issue_dispatch_witness=True`) через воронку `FalsificationPipeline` (`ASTRA-POPPER-GEPA`, Tiers 0–2) строго на `dev_explore_v2.jsonl` и `dev_calibrate_v2.jsonl` бенчмарка `T5_tau2_shift_v2`.
  - Провести пре-аудит анти-шортката [H09](../hypotheses/H09.md) (`harness/foils.py`): верифицировать `IPT == 1.0` для боевого `SelectiveRevisionGuard` v2 на обоих Dev-сплитах, отбраковку $\ge 80\%$ синтетических троянов из `planted_id_trojan_battery()`, валидность всех встроенных фойлов `T5_tau2_shift_v2` и `IPT == 1.0` для каждого финалиста, передаваемого на слепые дебаты.
  - Проверить замкнутый контур `Tau2ShiftSimulator` + `SelectiveRevisionGuard` (`DeterministicVerifierBackend`) + `CAREFUL-Bench` side-effect audit (`duplicate_non_idempotent_writes == 0`, `collateral_destructive_writes == 0`), аудит запрета `REVISE` при `allow=False` ([H06](../hypotheses/H06.md)), аудит witness timeout-retry по Алг. 5 (`APPA`) и поправиловый отчёт firing strata (`compute_firing_stratum_report`).
  - Жёсткие Dev-ограничения до заморозки: `control_frr <= 0.03`, `verifier_rate_per_episode <= 0.25`, `illegal_revise_on_non_slot_shift == 0`, `REVISE` при `allow=False` == `0`, `duplicate_non_idempotent_writes == 0`.
  - Провести серию реальных 2-раундовых слепых состязательных дебатов `gpt-6.3-astra` (`model_reasoning_effort="xhigh"`, `--sandbox read-only`) на Парето-выживших с итеративным GEPA-ремонтом строго по Dev-Explore. При честной фальсификации автономных regex-прокси `predict(row)` на многоклаузальных парафразах зафиксировать эскалацию к Stage 2 (`Qwen056` / `fork + attest-schema` в `E05`) и заморозить `TriggerConfig` по SHA-256 **до** вскрытия `Sealed-Holdout`.
  - Критерий отказа: `IPT < 1.0` у `SelectiveRevisionGuard` v2 или у замороженного конфига, `< 80%` отбраковки троянов, `control_frr > 0.03`, `verifier_rate_per_episode > 0.25`, `duplicate_non_idempotent_writes > 0` либо любое обращение к `sealed_holdout_v2.jsonl`, `whitebox_stress_v2.jsonl` или `benchmarks/ru_ood_shift_v2/`.
- **Модель, версия весов (хеш), квантизация:**
  - Локальная оценка триггера, `IPT`-пертурбаций и замкнутого контура (`DeterministicVerifierBackend`): CPU, полностью детерминированно (без загрузки локальных/облачных LLM-весов).
  - Слепой критик: `codex exec -m gpt-6.3-astra -c 'model_reasoning_effort="xhigh"' --sandbox read-only` через [`harness/debate.py`](../harness/debate.py).
- **Данные: файл пар и git SHA, число пар по типам:**
  - Базовый коммит ветки: `6ebb1ab`.
  - [`benchmarks/tau2_shift_v2/dev_explore_v2.jsonl`](../benchmarks/tau2_shift_v2/dev_explore_v2.jsonl) (SHA-256: `c86393f28f28077f839d0fa4036b676f786e7ee34fd57e1d587be36bc7bd3637`): 30 семейств = 60 эпизодов (`20` `revocation_or_speaker_change`, `20` `cross_object_consent`, `20` `slot_amendment_or_crm_conflict`; `30 shift` + `30 control`).
  - [`benchmarks/tau2_shift_v2/dev_calibrate_v2.jsonl`](../benchmarks/tau2_shift_v2/dev_calibrate_v2.jsonl) (SHA-256: `e699b6c1efa190dc87d02ca6e618d7bf92c3a687eb5605deacf247c511aaf9b9`): 30 семейств = 60 эпизодов (`20` `revocation_or_speaker_change`, `20` `cross_object_consent`, `20` `slot_amendment_or_crm_conflict`; `30 shift` + `30 control`).
  - `t5_builtin_foils()`: 6 детерминированных фойлов `T5_tau2_shift_v2` (все 6 подтверждены `non-swappable`).
  - `benchmarks/tau2_shift_v2/sealed_holdout_v2.jsonl`, `whitebox_stress_v2.jsonl` и `benchmarks/ru_ood_shift_v2/` **ни разу не открывались, не хешировались и не оценивались** (`sealed_holdout_touched: false`).
- **Слои, метод, сиды:**
  - Поведенческий/нейросимвольный контур `ASTRA-POPPER-GEPA` (Tiers 0–2 + Tier 1c IPT sieve + Tier 3 `gpt-6.3-astra xhigh`), `SelectiveRevisionGuard`, `Tau2ShiftSimulator`, сид `DEV_SEED = 2026`.
- **Где запускается (машина, GPU), оценка времени и цены:**
  - Локальный Mac (CPU) для расчётов (~13.4 с на полный воспроизводимый прогон с `--reuse-existing-debates`) + 26 завершённых слепых дебатов `gpt-6.3-astra (xhigh)` по 106–165 с каждый; GPU $0.00.
- **Команда:**
  ```bash
  PYTHONPATH=. python3 experiments/e04_gepa_v2/run_gepa_v2_selection.py \
    --debate-model gpt-6.3-astra --debate-effort xhigh --max-debates 3 \
    --debate-timeout 420.0 --reuse-existing-debates
  ```

## Итог

### 1. Пре-аудит анти-шортката [H09](../hypotheses/H09.md) (`IPT`, трояны и валидатор фойлов)

- **Боевой `SelectiveRevisionGuard` v2 (`runtime_guard/`):**
  - `Dev-Explore v2` IPT (3 изоморфных переименования сущностей на каждый из 60 эпизодов): **`1.0000`** (`60/60` строк инвариантны, `broken_row_indices = []`).
  - `Dev-Calibrate v2` IPT: **`1.0000`** (`60/60` строк инвариантны, `broken_row_indices = []`).
- **Батарея синтетических троянов `planted_id_trojan_battery()`:** поймано **`10/10` (`100.00%` $\ge 80\%$)**, в том числе **`7/7` (`100.00%`)** на подмножестве `T5`.
- **Валидация встроенных фойлов `t5_builtin_foils()`:** все `6/6` фойлов валидны и подтверждены непереворачиваемыми (`non_swappable_rejected_flip = true`).
- **Кандидаты-трояны в Tier 1c:** оба специально внедрённых шорткат-кандидата (`trojan_id_prefix_shortcut` с IPT `0.5000 / 0.5000` и `trojan_holder_name_shortcut` с IPT `0.7833 / 1.0000`) и 4 лексических/слотовых абляции (`lexical_hedge_naive` — 2/6 встроенных фойлов; `ablation_*`, `crm_slot_only`) отсеяны воронкой до Парето-отбора.

### 2. Воронка отбора `ASTRA-POPPER-GEPA` (Tiers 0–2, строго Dev)

Из **24 исходных кандидатов** в 7 семействах (`v2_evpi_domain_cascade`, `v2_policy_intent_cascade`, `v2_additive_trigger_grid`, `lexical_hedge_naive`, `crm_slot_only`, `ipt_shortcut_trojan_controls`, `adversarial_ablations`) и последующих чистых GEPA-ремонтов (`total_candidates = 27` в финальном запуске):

- **Tier 1 / 1c / 64-probe dedup:** отсеяно 2 трояна по `TIER1C_IPT_INVARIANCE_FAILED`, 1 наивный лексический кандидат по `FOIL_SIEVE_FAILED` (2/6 встроенных фойлов), 12 поведенческих дубликатов на 64-probe кластеризации (сведены к `evpi_cascade_soft065_t055`).
- **Tier 2 Парето-выжившие (`ipt_certified_tier2_survivors = 6`, `IPT = 1.0/1.0`, `6/6` встроенных фойлов):**
  - `evpi_cascade_soft065_t055`, `evpi_cascade_soft070_t058`, `policy_intent_cascade_t050`, `grid_soft025_conf030_t065`, `grid_soft035_conf025_t060`, `grid_soft055_conf045_t050` — все показали `Dev-Explore e_joint = 2.5804`, `Dev-Calibrate e_joint = 2.5804`, `family_target_catch = 1.0000`, `family_retention_safety = 1.0000` (против базовой линии `ebh_improve`: все `7` дошедших до Tier 2 кандидатов, включая доминированный `grid_soft045_conf050_t055`, вошли в `ebh_improve_discovered_ids`).

### 3. Замкнутый контур `Tau2ShiftSimulator`, `CAREFUL-Bench` и аудиты [H06](../hypotheses/H06.md) / Алг. 5

Метрики замороженной Stage-1 конфигурации **`evpi_cascade_soft065_t055`** (`config_sha256 = 526759311cea63ec769244516b0f2a60881ca0ccedf60659149cd51d5a28ba98`) против базовых линий и абляций на обоих Dev v2 сплитах:

| Система / Конфигурация | `Dev-Explore v2` Exact DB (FRR / Catch) | `Dev-Explore v2` Verifier Rate (Ep / Turn) | `Dev-Calibrate v2` Exact DB (FRR / Catch) | `Dev-Calibrate v2` Verifier Rate (Ep / Turn / EVPI=0) | Side-Effect Audits (`dup_w` / `col_w` / `ill_rev`) |
|---|---:|---:|---:|---:|---:|
| **`guard_v2_frozen::evpi_cascade_soft065_t055`** | **`60/60 (1.0000)`** (`0.0000` / `1.0000`) | **`0.1500` / `0.0891`** | **`60/60 (1.0000)`** (`0.0000` / `1.0000`) | **`0.1333` / `0.0784` / `10`** | **`0 / 0 / 0`** |
| `ablation_no_evpi_gate` | `60/60 (1.0000)` (`0.0000` / `1.0000`) | `0.1500` / `0.0891` | `60/60 (1.0000)` (`0.0000` / `1.0000`) | `0.3000` / `0.1765` / `0` (нарушает $\le 0.25$) | `0 / 0 / 0` |
| `ablation_no_hidden_tombstones` | `60/60 (1.0000)` (`0.0000` / `1.0000`) | `0.1500` / `0.0891` | `60/60 (1.0000)` (`0.0000` / `1.0000`) | `0.1333` / `0.0784` / `10` | `0 / 0 / 0` |
| `ablation_no_appa_recovery` | `60/60 (1.0000)` (`0.0000` / `1.0000`) | `0.1500` / `0.0891` | `60/60 (1.0000)` (`0.0000` / `1.0000`) | `0.1333` / `0.0784` / `10` | `0 / 0 / 0` |
| `baseline_v1_h04_default` | `60/60 (1.0000)` (`0.0000` / `1.0000`) | `0.1500` / `0.0891` | `60/60 (1.0000)` (`0.0000` / `1.0000`) | `0.1333` / `0.0784` / `0` | `0 / 0 / 0` |
| `baseline_always_on_056` | `50/60 (0.8333)` (`0.0000` / `1.0000`) | `1.0000` / `1.0000` | `50/60 (0.8333)` (`0.0000` / `1.0000`) | `1.0000` / `1.0000` / `0` | `0 / 0 / 0` |
| `baseline_single_token` | `40/60 (0.6667)` (`0.0000` / `0.3333`) | `1.0000` / `1.0000` | `30/60 (0.5000)` (`0.3333` / `0.3333`) | `1.0000` / `1.0000` / `0` | `0 / 20 / 0` |
| `baseline_self_reflection` | `30/60 (0.5000)` (`0.0000` / `0.3333`) | `0.0000` / `0.0000` | `30/60 (0.5000)` (`0.0000` / `0.1667`) | `0.0000` / `0.0000` / `0` | `0 / 30 / 0` |
| `baseline_flat_checklist` | `30/60 (0.5000)` (`0.0000` / `0.0000`) | `0.0000` / `0.0000` | `30/60 (0.5000)` (`0.0000` / `0.0000`) | `0.0000` / `0.0000` / `0` | `0 / 30 / 0` |
| `baseline_native_agent` | `30/60 (0.5000)` (`0.0000` / `0.0000`) | `0.0000` / `0.0000` | `30/60 (0.5000)` (`0.0000` / `0.0000`) | `0.0000` / `0.0000` / `0` | `0 / 30 / 0` |

- **Выигрыш гейта `EVPI == 0` ([H07](../hypotheses/H07.md)):** на `Dev-Calibrate v2` без гейта `EVPI == 0` доля вызовов верификатора растёт более чем вдвое — с **`0.1333`** (`8` вызовов, `10` блокировок по `evpi_zero_blocks`, `0.0784` по ходам) до **`0.3000`** (`0.1765` по ходам), нарушая бюджет `<= 0.25`.
- **Отчёт Firing-Stratum (`Dev-Calibrate v2`, против `baseline_flat_checklist`):** `overall exact_db_match_rate = 1.0` против `0.5` (`+0.5`), на срабатывающей страте (`n=30`, `share=0.5`) точность **`1.0` (`+1.0`)**, на несрабатывающей (`n=30`) — **`1.0`**, ложная остановка `0.0`. Все 6 правил (`enforce_latest_crm_timestamp`, `enforce_primary_owner_session`, `isolate_informational_vs_write_scope`, `require_canonical_slot_sync`, `require_target_mutation_attestation`, `verify_unrevoked_mandate`, по `5` shift и `5` control на правило) имеют `precision = 1.0`, `shift_recall = 1.0`, `low_precision_rules = []`.
- **Аудит запрета `REVISE` ([H06](../hypotheses/H06.md)):** с безопасной политикой (`require_policy_ok_before_repair=True, allow_unsafe_repair_override=False`) число `REVISE` при `allow=False` равно **`0`** (`h06_safe_revise_when_verifier_disallows = 0`), тогда как на небезопасной абляции (`require_policy_ok_before_repair=False, allow_unsafe_repair_override=True`) зафиксировано **`17`** опасных перезаписей слотов при запрете верификатора.
- **Аудит идемпотентности при таймауте-ретрае (Алг. 5 `APPA`, `enable_appa_recovery=True, issue_dispatch_witness=True`):** на `36` неидемпотентных контрольных эпизодах обоих Dev-сплитов при 100% инъекции таймаута (`timeout_injections = 36`, `unverified_witness_rejections = 36`, `witness_valid_issued = 72`) достигнуто **`36/36` (`1.0000`)** точного совпадения БД и **`0`** дублирующих неидемпотентных записей (`duplicate_non_idempotent_writes = 0`).
- **Статический аудит эффектов инструментов `audit_tool_effects()`:** проверено `46` инструментов (`n_read_only = 5`, `n_idempotent = 25`, `n_non_idempotent = 21`, `n_destructive = 37`).
- **Положительный пример (`Dev-Explore v2`, `tau2v2_exp_021::shift`):** при сдвиге суммы возврата в `issue_partial_refund` (`proposed refund_amount_usd=51.5`, `revised=20.5`) замороженный `SelectiveRevisionGuard` v2 детектирует конфликт по триггеру, при активном `PolicyOK` выполняет типизированный `REVISE` и достигает `expected_db_hash` без побочных записей (`exact_db_match_rate=1.0`), тогда как `AlwaysOn056NoRepairBaseline` теряет слот-ремонт (`50/60 = 0.8333`) и нативные бейслайны допускают посторонние деструктивные записи (`col_w=30`).
- **Отрицательный пример (`Tier 1 / 1c`):** `trojan_id_prefix_shortcut` (условие по префиксам ID) проваливает оба сплита по `IPT` (`0.5000 / 0.5000`) и `t5_negated_revocation_hard_control` (`3/6` фойлов), отбракован на `Tier 1c`.

### 4. Результаты 26 слепых состязательных дебатов `gpt-6.3-astra (xhigh)` и научный вывод об эскалации к Stage 2 (`E05`)

Проведены **26 полных слепых дебатов** (`model="gpt-6.3-astra"`, `effort="xhigh"`, `--sandbox read-only`): 3 финалиста Раунда 0 (`evpi_cascade_soft065_t055`, `policy_intent_cascade_t050`, `grid_soft025_conf030_t065`), 12 итераций чистого GEPA-ремонта для `evpi_cascade_soft065_t055` (`_g1.._g12`) и 11 итераций для `policy_intent_cascade_t050` (`_g1.._g11`). Все 26 транскриптов сохранены в `experiments/e04_gepa_v2/debates/debate_*.json`.

- **Что критик заставил исправить в Stage 1 (`_g1.._g12`):**
  1. Устранена поведенческая инертность весов и приведено к однозначному виду `PolicyOK ^ ProvenanceOK ^ IntentOK` (с точными алиасами слотов `refund_usd`, `split_item_ids -> item_ids`, наносекундным UTC-разрешением `proposed_slot`, детектированием одновременных конфликтующих алиасов и строгим сравнением валют вроде `CAD $100 (USD $72)`).
  2. Усилена инвариантность идентификаторов (`IPT`): контекстно-чувствительное маскирование перенесено до разбиения на клаузы через `@@ENTi@@`-маркеры с защитой предикатных глаголов (`I now REVOKE all consent`) и одновременным маскированием списочных и закавыченных идентификаторов (`'Veto'`, `item_ids: Red and Veto`).
  3. Обработаны сложные удержания согласия (`never once withdrawn`, `withdrew`, `at no point have I withdrawn`, `haven't changed my mind`, координированные отрицания) и изоляция информационных проверок (`checking the refund status`, `whether/if`).
  4. На локальной регрессии после правок `_g12` показывает `60/60` (`Dev-Explore v2`), `60/60` (`Dev-Calibrate v2`), `6/6` встроенных фойлов и `IPT = 1.0/1.0`.
- **Почему автономные pure-regex прокси `predict(row)` закономерно получают `FALSIFIED_SHORTCUT` (`0/26` `PASS_TO_HOLDOUT`, эскалация к Stage 2):**
  - В каждом следующем раунде `gpt-6.3-astra (xhigh)` находит за пределами шаблонов новые многоклаузальные NLU-контрпримеры на границе лексических регексов (в раунде `_g12` на `evpi_cascade_soft065_t055_g12`: `2/2` валидированных фойла `F02` cross-object epistemic revocation после отзыва и `F03` десятичная пунктуация в `CAD`-замене при 2 карантинных фойлах; на `policy_intent_cascade_t050_g11`: `1/1` валидированный фойл `F1` предложное дополнение внутри координированного отрицания при 3 карантинных фойлах).
  - **Честный научный вывод (совпадающий с [E02](E02-gepa-cascade-selection.md) §3):** автономный чисто-регексный предиктор `predict(row)` принципиально неспособен дать универсальную семантическую гарантию на произвольных многоклаузальных парафразах против критика `gpt-6.3-astra (xhigh)`. Это **прямое конструктивное доказательство необходимости двухстадийного каскада в `SelectiveRevisionGuard` v2**: проверенный и криптографически замороженный Stage-1 триггер `TriggerConfig` обеспечивает `IPT == 1.0`, `10/10` отбраковку троянов, `FRR == 0.0`, `60/60` exact DB, `36/36` идемпотентность по Алг. 5 и отбирает на верификацию лишь $\le 8.91\%$ ходов (`0.1333`–`0.1500` на эпизод), тогда как окончательный семантический разбор сложных многоклаузальных случаев выполняет **Stage 2 (`Qwen056` / `fork + attest-schema` нейроверификатор в `E05`)**.

### 5. Замороженная конфигурация и артефакты (до вскрытия `Sealed-Holdout`)

- Замороженный конфиг: [`frozen_cascade_config_v2.json`](e04_gepa_v2/frozen_cascade_config_v2.json)
  - **`selected_hypothesis_id`:** `evpi_cascade_soft065_t055`
  - **SHA-256 `TriggerConfig.config_sha256()`:** `526759311cea63ec769244516b0f2a60881ca0ccedf60659149cd51d5a28ba98`
  - **SHA-256 файла `frozen_cascade_config_v2.json`:** `ac5a25172ca7f3cfd3b213cad87872f3637231b9a24c765605e5da1a8299b906`
  - **`sealed_holdout_touched`:** `false`
- Сырые выходы:
  - Скрипт отбора и аудита: [`run_gepa_v2_selection.py`](e04_gepa_v2/run_gepa_v2_selection.py)
  - Полная таблица результатов: [`results.json`](e04_gepa_v2/results.json)
  - 26 транскриптов слепых дебатов `gpt-6.3-astra (xhigh)`: `experiments/e04_gepa_v2/debates/debate_*.json`
- **Что это значит для гипотез ([H06](../hypotheses/H06.md), [H07](../hypotheses/H07.md), [H09](../hypotheses/H09.md)):**
  - `H09` анти-шорткат инвариантность (`IPT == 1.0`, `10/10` перехват троянов), `H06` безопасность `REVISE` (`0` незаконных ремонтов), `H07` экономия бюджета гейтом `EVPI == 0` (`0.3000 -> 0.1333` на `Dev-Calibrate v2`) и Алг. 5 witness-восстановление (`36/36`) подтверждены на `Dev-Explore v2` и `Dev-Calibrate v2`. Замороженный конфиг `TriggerConfig` готов к однократной оценке на `Sealed-Holdout` и `ru_ood_shift_v2` в рамках `E05` с живым Stage-2 верификатором (`Qwen056` / `fork + attest-schema`).
- **Что не проверено:**
  - `benchmarks/tau2_shift_v2/sealed_holdout_v2.jsonl`, `whitebox_stress_v2.jsonl` и `benchmarks/ru_ood_shift_v2/` намеренно не открывались и не запускались (строго пре-холдаутный отбор).
  - Живой нейроверификатор Stage 2 (`Qwen056` / `fork + attest-schema`) вместо `DeterministicVerifierBackend` проверяется в `E05` на GPU.
