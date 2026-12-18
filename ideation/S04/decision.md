# Решение по отбору Волны 4 (`S04`): масштабный перенос на 30B+ и боевого судью `Gemma-4-E4B`

Дата: 2026-12-18 · Исполнитель: `@coordinator` (по поручению пользователя на консолидацию всех эпох и перенос в реальные условия на 1 GPU `RTX PRO 6000`).

---

## 1. Цель Волны 4 (`E08` + `E09`)

1. Объединить подтверждённые модули **Волн 1–3 (`H01–H26`)** с лучшими проверенными, но ещё не масштабированными находками **раннего декабря (`056`/`056-reg` PET и дефекты `PRAG-36`)**.
2. Впервые проверить весь стек не на `7B–8B` и коротких стерильных промптах, а на:
   - **`Qwen/Qwen3-32B` (`BF16`, 64 слоя)** — плотный 32B масштаб + white-box масштабирование `H34`;
   - **`Qwen/Qwen3-30B-A3B` (`BF16`, MoE 30B / 3B active)** — структурный аналог боевой MoE-архитектуры платформы;
   - **`google/gemma-4-E4B-it` (`BF16`, `VERDICT_THRESHOLD = 0.88`)** — реальная боевая модель речевого судьи платформы;
   - **`Qwen/Qwen2.5-1.5B-Instruct` (`056` / `056-reg`)** — замороженный верификатор раннего `S03` на `1 890+` холдаут-эпизодах;
   - реальные условия: полные многоправильные промпты (`2k–4k` токенов), ASR-шум/оговорки, перебивания (`barge-in`), длинные диалоги `10–18` ходов и стохастика `T=0.7`.
3. Выполнить прогон строго на **одном** поде RunPod (`mech_interp_research`, `1x RTX PRO 6000` 96 GB VRAM, `<= $35.00`) и немедленно удалить под до `$0.00/ч`.

---

## 2. Отобранные гипотезы Волны 4 (`H27`–`H34`)

| ID | Название | Что объединяет из прошлых эпох и нового R&D | Целевая модель / стенд в `E09` |
|---|---|---|---|
| [`H27`](../../hypotheses/H27.md) | Единый шлюз `UnifiedPreCommitGate` (`pre-finish` + `SelectiveRevisionGuard` + `Alg. 5` + `056-reg`) | `PRAG-36` #1 + `H06/H07/H08` + калибровка `Control ΔFRR <= 3%` | `Qwen3-32B`, `Qwen3-30B-A3B` (`Track A` 300 + `tau2_v2` 288) |
| [`H28`](../../hypotheses/H28.md) | CRM-заземлённый судья `Gemma-4-E4B-it` + `SpeechAdmissibilityGuard` | `PRAG-36` #2 + боевой `guards/check.py` + `H13/H14/H19` | `google/gemma-4-E4B-it` поверх ответов `32B` и `30B-A3B` (`Track B` 300) |
| [`H29`](../../hypotheses/H29.md) | Морфологически расширенный `LogitsProcessor` (`H16v2`) RU+EN | `H16` (`E07`, 15% остаточных падежей) → полная падежная парадигма `logit_mask.py` | `Qwen3-32B` и `Qwen3-30B-A3B` vs `Gemma-4-E4B` critic+rewrite (`Track B`) |
| [`H30`](../../hypotheses/H30.md) | Преодоление потолка под ASR-шумом, `2k–4k` промптом, `barge-in` и `T=0.7` | `H11` `StreamingTurnBuffer` + `H15` + `H20–H22` + `H24` + `PRAG-36` #4 | `Qwen3-32B` и `Qwen3-30B-A3B` (`Track C` 300) |
| [`H31`](../../hypotheses/H31.md) | Приоритет источника CRM против ложных подсказок (*«Дата из CRM важнее»*) | `PRAG-36` #3 + иерархия `SourceTrust` `ENV_CRM > UNVERIFIED_HINT` | `Qwen3-32B` и `Qwen3-30B-A3B` (`Track A`) |
| [`H32`](../../hypotheses/H32.md) | Контрфактическая атрибуция `ContextCite` в `DiagnosticReport` | `PRAG-36` #6 + провал `source_turn_idx` `66.7%` в `H08` (`E05`) | `ru_ood_shift_v2` (120) + `Track A` шумные RU-сдвиги (150) |
| [`H33`](../../hypotheses/H33.md) | Селективный каскад `056` / `056-reg` PET на `1 000+` шумных ходах | Ранний `S03` `056` + `056-reg` (`SHADOW_ADAPTER.md` §5) на RTX PRO 6000 | `Qwen2.5-1.5B-Instruct` (`batch=1`, `Track A+C` + `tau2_v2` + `ru_ood_v2` + `s03`) |
| [`H34`](../../hypotheses/H34.md) | White-box масштабирование на 64-слойной `Qwen3-32B` (`H01/H23/H25`) | Ортогонализация `w_cond ⊥ w_action`, `State-Pinned P_cond` (+4/+8/+12) и `<1%` OOD-нейроны | `Qwen/Qwen3-32B` через `nnsight` (`Track D` 300) |

---

## 3. Порядок запуска и инварианты изоляции

1. **Этап `E08` (локально, строго `Dev-Only`):** калибровка `TriggerConfig`, `056-reg`, `H16v2` и `ContextCite` на `dev_explore.jsonl` + `dev_calibrate.jsonl`, `IPT`-проверка троянов и слепые дебаты с `gpt-6.3-astra` (`xhigh`, `--sandbox read-only`).
2. **Криптографический замок [`vault_lock_v4.json`](../../experiments/e09_gpu_runs/vault_lock_v4.json):** SHA-256 всех файлов `sealed_holdout.jsonl`, `frozen_s04_config.json` и `runtime_guard/` фиксируется **до** аренды GPU и запуска `E09`.
3. **Этап `E09` (1 под `RTX PRO 6000` `mech_interp_research`):** Фаза 1 (`Qwen3-32B`) → очистка кэша 32B → Фаза 2 (`Qwen3-30B-A3B`) → очистка кэша 30B-A3B → Фаза 3 (`Gemma-4-E4B-it` + `Qwen2.5-1.5B-Instruct` `056`/`056-reg`) → скачивание сырых JSONL → немедленный `Stop & Terminate` до `$0.00/ч` → независимый аудит `audit_e09.py`.
