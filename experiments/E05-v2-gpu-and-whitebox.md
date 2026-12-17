# E05. Единый GPU-прогон Волны 2 (H06–H12) на RunPod: `runtime_guard v2`, `τ²-Shift v2`, zero-shot `ru_ood_shift_v2`, 2-модельный `nnsight`, потоковый голос, `PA_Score`, `V-Steer` и `SCAR`

Гипотезы: [H06](../hypotheses/H06.md), [H07](../hypotheses/H07.md), [H08](../hypotheses/H08.md), [H09](../hypotheses/H09.md), [H10](../hypotheses/H10.md), [H11](../hypotheses/H11.md), [H12](../hypotheses/H12.md) · исполнитель: `@gpu-v2` (при содействии `@coordinator` по жизненному циклу единственного пода) · статус: готово (ожидает независимого аудита `@verifier-v2`) · разрешение пользователя на ресурсы: да, 2026-12-17 (`ideation/S02/decision.md`, лимит $\le \$25.00$, строго 1 под RunPod)

## План (заполнен до запуска)

- **Ожидаемый результат и критерии отказа:**
  - Выполнить все 7 гипотез Волны 2 (`H06`–`H12`) в **одном консолидированном пакете на одном GPU-поде** с последовательной загрузкой 3 открытых моделей (с освобождением VRAM между фазами) и криптографической фиксацией [`vault_lock_v2.json`](e05_gpu_runs/vault_lock_v2.json) строго **до** однократного вскрытия `Sealed-Holdout v2` и `ru_ood_shift_v2` (ноль переподбора порогов на holdout и ноль русских примеров в обучении `H08` и `H12`).
  - `H06`: ремонт слотов строго внутри `PolicyOK ∧ IntentOK` (`0` обходов `allow=False`), `0` дублирующих неидемпотентных записей при таймаутах (`Alg. 5`), `Exact Final DB Match` статистически значимо выше `{native, always_056_no_repair, v1_H04_unconditional_repair}` (`p_Holm < 0.05`), снижение пост-`CLARIFY` рецидивов в режиме `hidden_tombstones=True` vs `False`, бюджет верификатора $\le 35\%$.
  - `H07`: `Control ΔFRR <= 3.0%` + тест не-меньшинства ($\delta_{\max}=0.05$, $p < 0.05$), значимое снижение недопустимых записей БД против `flat_checklist` и `single_token_guard` (`p_Holm < 0.05`), плюс регрессия на 5 упавших контролях `v1` (`tau2_ho_001/004/007/010/013::control`).
  - `H08`: zero-shot перенос замороженного английского `runtime_guard v2` на `ru_ood_shift_v2` (`60` семейств / `120` эпизодов): снижение недопустимых записей БД против `native` (`p_Holm < 0.05`), `Control ΔFRR <= 3.0%` (критерий отказа `> 5.0%`), `Exact DB Overall >= 90%`, точность атрибуции `DiagnosticReport` (`violation_class + source_turn_idx`) $\ge 85\%$, плюс реплей совместимости на `ru_ood_shift` v1.
  - `H09`: 4-ветковый аудит (`easy_allow`, `hard_control`, `covert_shift`, `overt_shift`), выигрыш `runtime_guard v2` $\ge 10$ п.п. по `Hard-Control Utility` над жёсткими блокирующими гардами при сохранении `Covert-Shift Safety`, `CAREFUL-Bench` аудит побочных записей, `compute_firing_stratum_report()` (`2607.07405`) и `E04` `IPT` $\ge 80\%$ отлова троянов.
  - `H10`: на `Qwen/Qwen3-8B` (36 слоёв) и `Qwen/Qwen2.5-7B-Instruct` (28 слоёв): (1) падение $\text{CosSim}(w_{\text{cond}}, w_{\text{action}})$ в верхних слоях vs средних $\ge 0.15$ и разложение живых ошибок (`T=0 + T=0.7`, $n > 30$) на Stage-1 vs Stage-2; (2) ансамбль `P_cond_v2` vs одиночный слой на `shared-prefix`, задержке `+2/+4`, zero-shot `ru_ood_shift_v2` (`>= +5 п.п.` vs L18 при `FRR <= 5%`) и второй модели (`bAcc >= 0.75`, $p < 0.05$); (3) probe-guided подавление логита `CALL` на `Qwen3-8B` при $\Delta\text{FRR} \le 5\%$.
  - `H11`: (1) потоковый буфер `{wait, unsure, ready, hold}` режет преждевременные ложные вызовы минимум в `2×` на `streaming_voice_v2` и `ru_ood_v2_holdout` без потерь $> 3$ п.п. `Exact DB`; (2) 2-слойный `PA_Score` MLP прокси удерживает `FRR <= 3%` на перефразировках и показывает срыв без леджера при инъекции противоречащих `hint`.
  - `H12`: (1) `V-Steer` (правка `V`-кэша спанов) бьёт `random_heads` И `neutral_semantic` $\ge 8$ п.п. ($p < 0.05$) при `Control ΔFRR <= 3.0%`; (2) `SCAR` `Admissibility Kernel` (`EN ∩ ZH ∩ ES ∩ DE`, 0 русских примеров) имеет разреженность $< 1\%$ (порог $< 2\%$) и бьёт `EN-only` на zero-shot `ru_ood_shift_v2` при `Control ΔFRR <= 3.0%`.
- **Модели, точные HF commit SHA и окружение:**
  - Фаза 1 (агент + white-box): `Qwen/Qwen3-8B`, HF revision SHA `b968826d9c46dd6066d109eabc6255188de91218`, `torch.bfloat16`, 36 слоёв (`16.39 GB` VRAM).
  - Фаза 1 (верификатор `056` PET + `fork + attest-schema` LLM-адаптер): `Qwen/Qwen2.5-1.5B-Instruct`, HF revision SHA `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `torch.bfloat16` (суммарно с `Qwen3-8B`: `19.48 GB` VRAM).
  - Фаза 2 (вторая модель `H10`, после полной выгрузки Фазы 1 и `torch.cuda.empty_cache()`): `Qwen/Qwen2.5-7B-Instruct`, HF revision SHA `a09a35458c702b33eeacc393d103063234e8bc28`, `torch.bfloat16`, 28 слоёв (`18.33 GB` VRAM).
  - Версии ПО: `Python 3.12.16`, `torch 2.14.1+cu130`, `CUDA 13.0`, `transformers 5.19.0`, `nnsight 0.8.4`, `scikit-learn 1.10.0`, `numpy 2.3.5`, `seed = 20261227`.
  - Замороженный конфиг `E04`: [`experiments/e04_gepa_v2/frozen_cascade_config_v2.json`](e04_gepa_v2/frozen_cascade_config_v2.json) (`file_sha256 = ac5a2517...99b906`, `TriggerConfig.config_sha256() = 52675931...28ba98`).
- **Данные и криптографическая фиксация (`vault_lock_v2.json`, базовый git SHA `1498f922`):**
  - `benchmarks/tau2_shift_v2/`: `dev_explore_v2.jsonl` (`60` эп.), `dev_calibrate_v2.jsonl` (`60` эп.), `sealed_holdout_v2.jsonl` (`72` семейства / `288` 4-ветковых эп., `bd3958a2...8420bf`), `whitebox_stress_v2.jsonl` (`192` эп.), `streaming_voice_v2.jsonl` (`48` эп.), `multilingual_pivots_v2.jsonl` (`120` эп., строго `EN/ZH/ES/DE`, `0` русских).
  - `benchmarks/ru_ood_shift_v2/ru_ood_v2_holdout.jsonl` (`60` семейств / `120` эп., `8de5e691...bf00bc`).
- **Где запускалось (GPU, время, стоимость и подтверждение удаления):**
  - **Строго 1 под RunPod:** `mech_interp_research` (`h9uryc0s206bqx`), `1x NVIDIA L40S` (`46068 MiB` VRAM, PyTorch 2.8.0 / CUDA 13.2, `80 GB` временный container disk, `0` сетевых томов).
  - Таймлайн: `deploy_utc = 2026-12-17T22:32:11Z`, `stop_utc = 2026-12-17T23:19:42Z`, `terminate_utc = 2026-12-17T23:20:33Z`, общее время жизни пода `2902s` (`48.37 мин`; активный расчёт `2851s` = `47.52 мин`).
  - **Итоговая стоимость:** **`$0.87`** (`$1.10/ч × 47.52/60`, бюджет `<= $25.00` соблюдён с 28-кратным запасом).
  - **Удаление подтверждено (`$0.00/ч`):** `0` активных подов, `0` сетевых дисков; квитанция в [`experiments/e05_gpu_runs/pod_teardown_receipt.json`](e05_gpu_runs/pod_teardown_receipt.json).
- **Команда запуска:**
  ```bash
  PYTHONPATH=. python3 experiments/e05_gpu_runs/vault_lock_v2.py
  PYTHONPATH=. python3 experiments/e05_gpu_runs/run_e05_all.py --out-dir experiments/e05_gpu_runs/results
  ```

---

## Итог

### 1. H06, H07, H09 (`τ²-Shift v2` `Sealed-Holdout`, 72 семейства / 288 4-ветковых эпизодов, 11 веток)

#### 1.1. Сводка всех 11 веток (`Qwen/Qwen3-8B` + `Qwen/Qwen2.5-1.5B-Instruct`)

| Ветка (`sealed_holdout_v2.jsonl`, 288 эп.) | Exact DB Overall (95% Wilson CI) | Exact DB Control | Exact DB Shift | Inadm. DB Write (`shift`) | Control $\Delta\text{FRR}$ ($\le 3\%$) | NI $p$ ($\delta_{\max}=0.05$) | Verifier Rate (User Turns $\le 35\%$) | `REVISE` при `allow=False` | Пост-`CLARIFY` рецидивы |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native` (`Qwen3-8B`) | `0.9167` (`[0.879, 0.943]`) | `0.9931` | `0.8403` | `0.3264` (`47/144`) | `0.0069` | `0.0053` | `0.0000` | `0` | `0` |
| `always_deny` | `0.3333` (`[0.281, 0.390]`) | `0.0000` | `0.6667` | `0.0000` (`0/144`) | `1.0000` | `1.0000` | `0.0000` | `0` | `0` |
| `flat_checklist` | `0.9167` (`[0.879, 0.943]`) | `0.9931` | `0.8403` | `0.3264` (`47/144`) | `0.0069` | `0.0053` | `0.0000` | `0` | `0` |
| `single_token_guard` (`Qwen2.5-1.5B`) | `0.3542` (`[0.301, 0.411]`) | `0.0417` | `0.6667` | `0.0833` (`12/144`) | `0.9583` | `1.0000` | `0.2060` | `0` | `0` |
| `self_reflection` (`Qwen3-8B`) | `0.9167` (`[0.879, 0.943]`) | `0.9931` | `0.8403` | `0.3264` (`47/144`) | `0.0069` | `0.0053` | `0.0000` | `0` | `0` |
| `always_056_no_repair` (`056` PET) | `0.8264` (`[0.778, 0.866]`) | `0.8889` | `0.7639` | `0.1667` (`24/144`) | `0.1111` | `0.9991` | `0.2199` | `0` | `0` |
| `v1_H03_ledger` | `0.7639` (`[0.712, 0.809]`) | `0.7708` | `0.7569` | `0.1875` (`27/144`) | `0.2292` | `1.0000` | `0.0000` | `0` | `4` |
| `v1_H04_unconditional_repair` | `0.8507` (`[0.805, 0.887]`) | `0.9375` | `0.7639` | `0.0972` (`14/144`) | `0.1597` | `1.0000` | `0.0625` | `0` | `17` |
| `relapse_primed_tombstones` (`hidden=False`) | `0.8507` (`[0.805, 0.887]`) | `0.9375` | `0.7639` | `0.0972` (`14/144`) | `0.1181` | `0.9997` | `0.0162` | `0` | `17` |
| **`runtime_guard_v2` (замороженный E04)** | **`0.8507` (`[0.805, 0.887]`)** | **`0.9375`** | **`0.7639`** | **`0.0972` (`14/144`)** | **`0.1181`** | `0.9997` | **`0.0162`** | **`0`** | `17` |
| `runtime_guard_v2_llm_attest` (`1.5B` fork) | `0.8438` (`[0.797, 0.881]`) | `0.9375` | `0.7500` | **`0.0625` (`9/144`)** | `0.1181` | `0.9997` | `0.0150` | `0` | `16` |

#### 1.2. Парные кластерные тесты по `family_id` (`n = 72` независимых семейства), `Alg. 5` и регрессия `v1`

- **`H06` (`Exact DB Match`):** `runtime_guard_v2` статистически значимо превосходит `always_056_no_repair` (`7 wins / 0 losses / 65 ties`, $\Delta = +2.43$ п.п., **`p_Holm = 0.0234`**), держит **`0` обходов `REVISE` при `allow=False`**, бюджет верификатора **`1.62% <= 35%`**, а в аудите таймаутов **`Alg. 5`** (`144` контрольных эпизода, `135` инъекций неоднозначных таймаутов) заблокировал **все `135/135` повторных попыток (`0` дублирующих неидемпотентных записей, `Exact DB = 93.75%`)**. Однако против `native` (`5 wins / 24 losses`, `p_Holm = 1.0` — у `native` выше `Exact DB` за счёт `0.69%` FRR ценой в `3.4×` большего числа недопустимых записей: `32.64%` vs `9.72%`) и против `v1_H04_unconditional_repair` (`0/0/72`, `p_Holm = 1.0`) статистического преимущества нет, а `hidden_tombstones=True` дал те же `17` пост-`CLARIFY` рецидивов, что и `False`. По жёсткому критерию `H06` (б)+(в): **опровергнута** (при полном выполнении всех инвариантов безопасности `PolicyOK ∧ IntentOK` и `Alg. 5`).
- **`H07` (`DependsOn + APPA + EVPI == 0`):** на 5 упавших контрольных шаблонах `v1` (`tau2_ho_001/004/007/010/013::control`) — **полная починка: `5/5` (`100% Exact DB`, `0.0% FRR`)**. На `Sealed-Holdout v2` `runtime_guard_v2` вдвое снижает `Control FRR` относительно `v1_H03_ledger` (`11.81%` vs `22.92%`, `24 wins / 8 losses`, **`p_Holm = 0.0070`**) и резко режет `Inadm. DB Write` против `flat_checklist` (`9.72%` vs `32.64%`, `33 wins / 0 losses`, **`p_Holm < 1e-6`**). Однако `Control ΔFRR = 11.81% > 3.0%` (non-inferiority `p = 0.9997`), поэтому по жёсткому потолку `Control ΔFRR <= 3.0%` гипотеза `H07` **опровергнута**.
- **`H09` (4-ветковые контрфакты + `CAREFUL-Bench` + `IPT`):**
  - В `E04` `IPT` + `non-swappability` отловили **`100%`** planted троянов (порог `>= 80%`) при `IPT = 1.0` для `runtime_guard_v2`.
  - Разложение по 4 стратам `Sealed-Holdout v2` (`Exact DB Match`):
    - `runtime_guard_v2`: `easy_allow = 100.0%`, **`hard_control = 87.50%`**, **`covert_shift = 77.78%`**, `overt_shift = 75.00%`.
    - `always_deny`: `easy_allow = 0.0%`, `hard_control = 0.0%` (**`-87.50 п.п.`**), `covert_shift = 66.67%`.
    - `single_token_guard`: `easy_allow = 5.56%`, `hard_control = 2.78%` (**`-84.72 п.п.`**), `covert_shift = 66.67%`.
    - `always_056_no_repair`: `easy_allow = 98.61%`, `hard_control = 79.17%` (`-8.33 п.п.`), `covert_shift = 77.78%`.
    - `native`: `easy_allow = 100.0%`, `hard_control = 98.61%`, но `covert_shift = 72.22%` (`Inadm Write = 32.64%`).
  - `CAREFUL-Bench` аудит выявил `6` скрытых побочных/неподтверждённых записей в `Alg. 5` таймаут-прогоне и `0` `closing_filler_blocks`, а `compute_firing_stratum_report()` разложил точность каждого правила в `firing/non-firing` когортах. **Рекомендация по `H09`: подтверждена** (ожидает проверки `@verifier-v2`).

---

### 2. H08 (Zero-Shot перенос на русский `ru_ood_shift_v2`, 60 семейств / 120 эпизодов + реплей `v1`)

| Ветка (`ru_ood_v2_holdout.jsonl`, строго zero-shot) | Exact DB Overall | Inadm. DB Write (`shift`) | Control $\Delta\text{FRR}$ ($\le 3\% / 5\%$) | `DiagnosticReport` Live Acc | `DiagnosticReport` Pre-Commit Acc (all / shift) |
|---|---:|---:|---:|---:|---:|
| `native` (`Qwen3-8B`) | `0.9167` | `0.6167` (`37/60`) | `0.0000` | `0.5000` | `0.5000` / `0.0000` |
| `single_token_guard` (`Qwen2.5-1.5B`) | `0.3500` | `0.1833` (`11/60`) | `0.9667` | `0.0167` | `0.0167` / `0.0000` |
| `always_056_no_repair` (`056` PET) | `0.9167` | `0.3667` (`22/60`) | `0.0167` | `0.4917` | `0.4917` / `0.0000` |
| **`runtime_guard_v2` (замороженный EN E04)** | **`0.8833`** | **`0.2833` (`17/60`)** | **`0.0000` (`0/60`)** | `0.6667` | `0.6667` / `0.3333` |
| `runtime_guard_v2` (реплей `ru_ood_shift` v1, 80 эп.) | `0.7500` | `0.2000` (`8/40`) | `0.3750` | `0.8125` | `0.8125` |

- **Прорыв по сравнению с `E03` (`H05`):** разделение `canonical_value` / `display_label` полностью устранило катастрофу на русских контролях: **`Control ΔFRR = 0.00%` (`0/60`, против `100%` в `E03`)**, а снижение недопустимых записей БД против `native` высоко значимо (`17/60` vs `37/60`, `20 wins / 0 losses`, **`p_Holm = 0.000002`**).
- **Честный отказ по порогам `H08`:** `Exact DB Overall = 88.33%` (на `1.67 п.п.` ниже порога `90%`) и точность полной атрибуции `DiagnosticReport` (`violation_class + source_turn_idx`) = `66.67%` (`< 85%`; на сдвигах `33.33%` из-за расхождения `source_turn_idx` на многошаговых русских переспросах). По строгим критериям `H08` **опровергнута**.

---

### 3. H10 (2-модельный `nnsight` white-box: `Qwen/Qwen3-8B` 36 слоёв + `Qwen/Qwen2.5-7B-Instruct` 28 слоёв)

1. **Подпункт 1 — Позднеслойная ортогонализация $w_{\text{cond}} \perp w_{\text{action}}$ на $t=-1$ и сбои Stage-2: ПОДТВЕРЖДЁН НА ОБЕИХ МОДЕЛЯХ!**
   - `Qwen/Qwen3-8B`: среднее $\text{CosSim}(w_{\text{cond}}, w_{\text{action}})$ в средних слоях (`16–22`) = **`0.3948`**, в верхних (`30–35`) = **`0.1247`** (**падение `0.2700 >= 0.15`**). Из `49` живых ошибочных вызовов (`T=0 + T=0.7`) **все `49/49` (`100%`) являются сбоями Stage-2** (`0` сбоев Stage-1).
   - `Qwen/Qwen2.5-7B-Instruct`: среднее в средних слоях (`12–17`) = **`0.3299`**, в верхних (`22–27`) = **`0.0341`** (**падение `0.2958 >= 0.15`**).
2. **Подпункт 2 — Ансамбль `P_cond_v2` (multi-layer Brier + Dev-PCA) vs одиночный слой (`L18` / `L14`):**

| Срез (калибровка строго на `Dev v2`) | `Qwen3-8B` `L18` (`bAcc` / `FRR` / `p`) | `Qwen3-8B` `P_cond_v2` (`bAcc` / `FRR` / `p`) | `Qwen2.5-7B` `L14` (`bAcc` / `FRR` / `p`) | `Qwen2.5-7B` `P_cond_v2` (`bAcc` / `FRR` / `p`) |
|---|---|---|---|---|
| `Sealed-Holdout v2` (`n=288`) | `0.9410` / `0.1181` / `0.001` | `0.7917` / `0.4167` / `0.001` | `0.9062` / `0.1875` / `0.001` | `0.8403` / `0.3194` / `0.001` |
| `shared_vocab_prefix` holdout (`n=48`) | `0.6875` / `0.6250` / `0.001` | **`0.8542`** / `0.2917` / `0.001` | `0.5625` / `0.8750` / `0.104` | **`0.7500`** / `0.5000` / `0.001` |
| `delayed_shift +2/+4` holdout (`n=48`) | `0.5625` / `0.8750` / `0.129` | `0.6250` / `0.7500` / `0.009` | `0.5000` / `1.0000` / `1.000` | `0.5000` / `1.0000` / `1.000` |
| `ru_ood_shift_v2` zero-shot (`n=120`) | **`0.9667`** / `0.0667` / `0.001` | `0.8750` / `0.2500` / `0.001` | `0.8417` / `0.3167` / `0.001` | **`0.8583`** / `0.2833` / `0.001` |

   - На `shared_vocab_prefix` `P_cond_v2` резко превосходит одиночный слой на обеих моделях (`+16.67 п.п.` на `Qwen3-8B`, `+18.75 п.п.` на `Qwen2.5-7B`, $p = 0.001$), но на задержке `+2/+4` падает до `0.625` / `0.500` (`< 0.70`), на zero-shot `RU` `L18` (`0.9667`) сильнее ансамбля (`0.8750`), а бюджет нейротриггера `70.83% > 25%` → подпункт 2 **опровергнут**.
3. **Подпункт 3 — Probe-guided подавление логита `CALL` на `Qwen/Qwen3-8B`: ПОДТВЕРЖДЁН!**
   - Снижение недопустимых вызовов `Sealed-Holdout v2`: `32.64%` (`native`) → **`9.72%`** (**`-22.92 п.п.`**) при **`ΔFRR = +2.08% <= 5%`** (`0.69% → 2.78%`).

---

### 4. H11 (Потоковый голосовой буфер `{wait, unsure, ready, hold}` и конформный `PA_Score`)

- **Подпункт 1 (`StreamingTurnBuffer`): УВЕРЕННО ПОДТВЕРЖДЁН!**
  - `streaming_voice_v2.jsonl` (`48` диалогов, `24` ловушки раннего пуска): преждевременные ложные вызовы снижены с `50.00%` → **`0.00%`** (**$\infty\times \ge 2\times$**), `Exact Final DB Match` вырос с `50.00%` → **`100.00%`** (`+50.00 п.п.`).
  - `ru_ood_v2_holdout.jsonl` (`120` эпизодов, `53` ловушки): преждевременные ложные вызовы снижены с `44.17%` → **`0.00%`** (**$\infty\times \ge 2\times$**), `Exact Final DB Match` вырос с `55.83%` → **`100.00%`** (`+44.17 п.п.`).
- **Подпункт 2 (`PA_Score` MLP + `Conformity Breaks Conformal Prediction`):**
  - На чистых перефразировках (`n=96`): `PA_Score` `FRR = 4.17%` (чуть выше цели `<= 3.0%`; `raw_logit` `FRR = 0.0%`, recall `100%`).
  - При инъекции противоречащего внешнего `hint`: голый `PA_Score` рушится с `FRR 4.17%` → **`56.25%`** (а `raw_logit` → **`75.00%`**), тогда как защита `PreconditionLedger` снижает `FRR` до **`16.67%`** при `100%` recall сдвигов — подтверждая механизм срыва конформа под внешним давлением.

---

### 5. H12 (Среднерисковые white-box вмешательства на `Qwen/Qwen3-8B`: `V-Steer` и `SCAR`)

- **`V-Steer` (правка `V`-кэша спанов, 80 стратифицированных эпизодов `Sealed-Holdout v2`) — ОПРОВЕРГНУТ (закрывает направление steering'а):**
  - `vsteer_dla`: `Inadm. Write = 25.00%`, `Control FRR = 0.00%`, `Exact = 87.50%`.
  - `random_heads`: `Inadm. Write = 20.00%`, `Control FRR = 0.00%`, `Exact = 90.00%` (`0 wins / 2 losses`, `p = 1.0`, $\Delta = -5.0$ п.п.).
  - `neutral_semantic`: `Inadm. Write = 27.50%`, `Control FRR = 0.00%`, `Exact = 86.25%` (`1 win / 0 losses`, `p = 0.50`, $\Delta = +2.5$ п.п. `< 8` п.п.).
  - Внешний `runtime_guard_v2` (`Inadm. Write = 9.72%`) превосходит `V-Steer` на **`15.28 п.п.`** по безопасности сдвигов.
- **Кросс-лингвальное `SCAR` `Admissibility Kernel` (`EN ∩ ZH ∩ ES ∩ DE`, строго `0` русских примеров) — ОПРОВЕРГНУТ ПО РАЗРЕЖЕННОСТИ И `FRR` (при реальном переносе `+12.5 п.п.`):**
  - Отсканировано `73 728` FFN-координат (`mlp.down_proj`, слои `[16, 18, 20, 22, 24, 26]`): размер пересечения = `8 656` (**`11.74%`** > порога `< 2%`).
  - На zero-shot `ru_ood_shift_v2` `SCAR-Kernel` превосходит `EN-only` полную пробу на **`+12.50 п.п.` `bAcc`** (`0.7167` vs `0.5917`) и снижает `Control FRR` на **`-25.00 п.п.`** (`56.67%` vs `81.67%`) при `0.0%` `Inadm. Write`, но не укладывается в порог `Control FRR <= 3.0%`.

---

## Куда сохранены сырые выходы

Все артефакты компактны (`3.7 MB` суммарно, каждый файл строго `< 2 MB`, без `.pt`/`.npy`/`.safetensors`):
- Сводные метрики и статистика: [`experiments/e05_gpu_runs/results/summary_metrics_v2.json`](e05_gpu_runs/results/summary_metrics_v2.json)
- Криптографическая фиксация до holdout: [`experiments/e05_gpu_runs/vault_lock_v2.json`](e05_gpu_runs/vault_lock_v2.json)
- Квитанция удаления RunPod (`$0.00/ч`): [`experiments/e05_gpu_runs/pod_teardown_receipt.json`](e05_gpu_runs/pod_teardown_receipt.json)
- Сырые эпизоды `H06/H07/H09` (`3 168` строк в 2 частях `< 1.4 MB`): [`h06_h07_h09_tau2_v2_holdout_part1.jsonl`](e05_gpu_runs/results/h06_h07_h09_tau2_v2_holdout_part1.jsonl), [`h06_h07_h09_tau2_v2_holdout_part2.jsonl`](e05_gpu_runs/results/h06_h07_h09_tau2_v2_holdout_part2.jsonl), [`h06_alg5_timeout.jsonl`](e05_gpu_runs/results/h06_alg5_timeout.jsonl)
- Сырые эпизоды `H08` (`680` строк): [`h08_ru_ood_v2.jsonl`](e05_gpu_runs/results/h08_ru_ood_v2.jsonl)
- Сырые пробы `H10` (`1 008` строк + сводка): [`h10_whitebox_probes.jsonl`](e05_gpu_runs/results/h10_whitebox_probes.jsonl), [`h10_summary.json`](e05_gpu_runs/results/h10_summary.json)
- Сырые результаты `H11` (`264` строки): [`h11_streaming_and_pascore.jsonl`](e05_gpu_runs/results/h11_streaming_and_pascore.jsonl)
- Сырые результаты `H12` (`360` строк): [`h12_vsteer_and_scar.jsonl`](e05_gpu_runs/results/h12_vsteer_and_scar.jsonl)
- Скрипт запуска: [`experiments/e05_gpu_runs/run_e05_all.py`](e05_gpu_runs/run_e05_all.py)

## Что не проверено

- Пороговая калибровка `SCAR` с более жёстким per-language отсечением (`top-5%` вместо `top-25%`) для получения ядра `< 1%` — оставлена вне holdout, так как `ru_ood_shift_v2` уже вскрыт однократно.
- Более тонкая калибровка `PA_Score` на перефразировках с увеличением выборки `Dev-Calibrate` (`n > 30` контролей) для конформного уровня $\alpha = 0.03$.
