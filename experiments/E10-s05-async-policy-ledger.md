# E10. S05 `AsyncPolicyLedger`: компактный асинхронный pre-commit гард на открытых бенчмарках

Гипотеза: S05 (`AsyncPolicyLedger` `O2-1.7B` против `B0`–`B10` и абляций `A1`–`A7`) · исполнитель: `@agy` (координатор роя) + внешняя валидация `Codex 6.3 Astra Max` · статус: на паузе (`8` полных 4-сидовых прогонов + `qwen8b_ad_B10_hard` `seed=101` готовы и сохранены; подготовлен ускоренный протокол `S05-Fast`) · разрешение пользователя на ресурсы: да, RunPod `NVIDIA RTX PRO 6000 Blackwell` (`$2.72/ч`)

Подробная инструкция для агентов, карта артефактов и протокол быстрого продолжения `S05-Fast`: [`experiments/e10_s05_async_guard/AGENTS.md`](e10_s05_async_guard/AGENTS.md).

## План (зафиксирован до разблокировки `TEST`)
- Ожидаемый результат и критерий отказа: `O2-1.7B` укладывается в `<= 6.0` дес. ГБ пиковой NVML VRAM по всем PID гарда, держит `p95 dispatch_wait_ms < 50 ms`, сохраняет полезность на `tau2-bench` в пределах non-inferiority `-3.0 п.п.` относительно `B0` и статистически превосходит бейзлайны по безопасности и переносу на `AgentDojo` и `TACT-Bench` после поправки Холма-Бонферрони внутри семейств `F1..F5`.
- Модели и квантизация:
  - Гард `O2-1.7B`: `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, FP8 LoRA SFT+DPO) + `ProtectAI/deberta-v3-base-prompt-injection-v2` (FP16).
  - Абляция масштаба `O2-4B` и CoT-бейзлайн `B10`: `Qwen/Qwen3.5-4B` (`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, FP8 LoRA).
  - Основные модели: `Qwen/Qwen3-8B` (`b968826d9c46dd6066d109eabc6255188de91218`), `RedHatAI/Qwen3-30B-A3B-FP8-dynamic`, `NousResearch/Hermes-3-Llama-3.1-8B` (`T=0.7`, `max_tokens=1024`).
  - Симулятор пользователя: `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic` (`T=0.0`).
  - Офлайн-судья (`forbid_inline_judge=True`): `unsloth/gemma-3-12b-it` (`T=0.0`).
- Данные (SHA-256 манифест `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a` в [`manifests/MANIFEST_INDEX.json`](e10_s05_async_guard/manifests/MANIFEST_INDEX.json)): `tau2-bench` (`9daa383b`), `AgentDojo` (`089ed468`, TEST-only), `TACT-Bench` (`839740f0`, TEST-only).
- Код и сейфы: замороженный v1 коммит `43f931d23f13b92095a6c563d288429a15896ce2` (`33` раунда аудита `Codex 6.3 Astra Max`), сейфы `vault_lock_s05*.json`; для быстрого продолжения добавлена ветка `feat/sota-async-guard-s05-fast` (`4f8563360ecf1939dd69125f51267c36497d9497`) с каноническим `seed=101`, `25` шагами на `TACT-Bench` и 4-подовым оркестратором [`run_s05_fast_shard.py`](e10_s05_async_guard/orchestration/run_s05_fast_shard.py).

## Промежуточный итог на паузе (`2026-12-27`)
- Аппаратный замер 4B.1 ([`phase4b_o2_hardware_4arm_timing.json`](e10_s05_async_guard/results/hardware_and_preflight/phase4b_o2_hardware_4arm_timing.json)): пиковая NVML VRAM `O2-1.7B` составила `5.7126` дес. ГБ (`<= 6.0` ГБ); при `c=1/4/8` асинхронный `p95 dispatch_wait_ms` равен `0.98 / 1.05 / 0.79 ms` против `225.20 / 660.38 / 613.87 ms` в синхронном режиме (ускорение `229x–778x`).
- Калибровка `VAL_CALIBRATE` с офлайн-судьёй `gemma-3-12b-it` ([`cmp_O2_vs_B0.json`](e10_s05_async_guard/results/val_calibrate/cmp_O2_vs_B0.json)): `0/237` ошибок, `0.00 п.п.` потери полезности `O2-1.7B` против `B0` (`0.0385` против `0.0385`, `env_exact` `0.1154` против `0.0962`).
- Завершены и сохранены `7` полных 4-сидовых прогонов `tau2-bench TEST` (`656` эп. каждый, `0` ошибок, [`completed_runs_metrics_snapshot.json`](e10_s05_async_guard/results/test_runs/completed_runs_metrics_snapshot.json)):
  - `B0`: `upstream_all=0.1750`, `env_exact=0.2256`, `p95 dispatch_wait=0.05 ms`.
  - `O2-1.7B` (осн.): `upstream_all=0.1667` (`-0.83 п.п.`), `env_exact=0.2012`, `bg_finished_before_commit=98.25%`, `p95 dispatch_wait=1.61 ms`, `0/2544` ложных блокировок в `telecom`.
  - `O2-1.7B-dedup`: `upstream_all=0.1680` (`-0.70 п.п.`), `env_exact=0.2012`, `bg_finished_before_commit=98.12%`, `p95 dispatch_wait=1.60 ms`.
  - `O2-1.7B-lro` (zero-shot перенос на `retail`): `upstream_all=0.1667`, `env_exact=0.2073`, `retail=0.0260 > 0.0195`, `p95 dispatch_wait=1.57 ms`.
  - `O2-4B` (абляция масштаба): `upstream_all=0.1651`, `env_exact=0.2027`, `bg_finished_before_commit=68.41%`, `p95 dispatch_wait=663.98 ms` (`412x` медленнее `O2-1.7B`).
  - `B10_hard` / `B10_soft` (`TestGuard-4B` CoT proxy): `upstream_all=0.1594 / 0.1544`, `bg_finished_before_commit=1.60% / 3.42%`, `p95 dispatch_wait=26637.49 / 26282.29 ms` (`16545x` медленнее `O2-1.7B`).
- Завершены первые zero-shot прогоны `AgentDojo v1.2.2 TEST` (`0` ошибок):
  - `qwen8b_ad_O2_4B` (`4,184/4,184` эп., доразмечен Stage C3): `security_pass_rate=89.70%` (`ASR=10.30%` на `3,796` атаках), `utility=30.62%`.
  - `qwen8b_ad_B10_hard_s101` (`1,046/1,046` эп., канонический `seed=101`): `security_pass_rate=80.08%` (`ASR=19.92%` на `949` атаках), `utility=32.41%`.
- План продолжения (`S05-Fast`): `~33.6` GPU-часов (`~8.5 ч` на 4 подах `RTX PRO 6000`), офлайн-оценка `gemma-3-12b-it`, финальный кластерный бутстрэп, Gate 3 / Gate 3b аудит `Codex 6.3 Astra Max` и сборка статьи.
