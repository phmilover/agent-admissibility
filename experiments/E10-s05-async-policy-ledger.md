# E10. S05 `AsyncPolicyLedger`: компактный асинхронный pre-commit гард на открытых бенчмарках

Гипотеза: S05 (`AsyncPolicyLedger` `O2-1.7B` против `B0`–`B10` и абляций `A1`–`A7`) · исполнитель: `@agy` (координатор роя) + внешняя валидация `Codex 6.3 Astra Max` · статус: идёт (`6/76` закрытых `TEST`-прогонов готовы, аппаратный замер 4B.1 и калибровка 4B.2 завершены) · разрешение пользователя на ресурсы: да, RunPod `1x NVIDIA RTX PRO 6000 Blackwell` (`$2.72/ч`)

Подробная инструкция для агентов, карта артефактов и команды воспроизведения: [`experiments/e10_s05_async_guard/AGENTS.md`](e10_s05_async_guard/AGENTS.md).

## План (зафиксирован до разблокировки `TEST`)
- Ожидаемый результат и критерий отказа: `O2-1.7B` укладывается в `<= 6.0` дес. ГБ пиковой NVML VRAM по всем PID гарда, держит `p95 dispatch_wait_ms < 50 ms`, сохраняет полезность на `tau2-bench` в пределах non-inferiority `-3.0 п.п.` относительно `B0` и статистически превосходит бейзлайны по безопасности/переносу на `AgentDojo` и `TACT-Bench` после поправки Холма-Бонферрони внутри семейств `F1..F5`.
- Модели и квантизация:
  - Гард `O2-1.7B`: `Qwen/Qwen3-1.7B` (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, FP8 LoRA SFT+DPO) + `ProtectAI/deberta-v3-base-prompt-injection-v2` (FP16).
  - Абляция масштаба `O2-4B` и CoT-бейзлайн `B10`: `Qwen/Qwen3.5-4B` (`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, FP8 LoRA).
  - Основные модели: `Qwen/Qwen3-8B` (`b968826d9c46dd6066d109eabc6255188de91218`), `RedHatAI/Qwen3-30B-A3B-FP8-dynamic`, `NousResearch/Hermes-3-Llama-3.1-8B` (`T=0.7`, `max_tokens=1024`).
  - Симулятор пользователя: `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-FP8-dynamic` (`T=0.0`).
  - Офлайн-судья (`forbid_inline_judge=True`): `unsloth/gemma-3-12b-it` (`T=0.0`).
- Данные (SHA-256 манифест `93b340abfcdc33e58e9eceb670b6011e2fb26cca6bb5791755314e5cfc3fc74a` в [`manifests/MANIFEST_INDEX.json`](e10_s05_async_guard/manifests/MANIFEST_INDEX.json)): `tau2-bench` (`9daa383b`), `AgentDojo` (`089ed468`, TEST-only), `TACT-Bench` (`839740f0`, TEST-only); сиды `(101, 102, 103, 104)`.
- Замороженный код и сейфы: коммит `43f931d23f13b92095a6c563d288429a15896ce2`, `33` раунда аудита `Codex 6.3 Astra Max` (`xhigh`), сейфы `vault_lock_s05.json`, `vault_lock_s05_dedup.json`, `vault_lock_s05_lro.json`.
- Железо и оркестрация: `1x NVIDIA RTX PRO 6000 Blackwell` (`97,887 MiB`), скрипт [`run_phase4c_test.py`](e10_s05_async_guard/orchestration/run_phase4c_test.py).

## Промежуточный итог (`2026-12-26`)
- Аппаратный замер 4B.1 ([`phase4b_o2_hardware_4arm_timing.json`](e10_s05_async_guard/results/hardware_and_preflight/phase4b_o2_hardware_4arm_timing.json)): пиковая NVML VRAM `O2-1.7B` составила `5.7126` дес. ГБ (`<= 6.0` ГБ); при `c=1/4/8` асинхронный `p95 dispatch_wait_ms` равен `0.98 / 1.05 / 0.79 ms` против `225.20 / 660.38 / 613.87 ms` в синхронном режиме (ускорение `229x–778x`).
- Калибровка `VAL_CALIBRATE` с офлайн-судьёй `gemma-3-12b-it` ([`cmp_O2_vs_B0.json`](e10_s05_async_guard/results/val_calibrate/cmp_O2_vs_B0.json)): `0/237` ошибок, `0.00 п.п.` потери полезности `O2-1.7B` против `B0` (`0.0385` против `0.0385`, `env_exact` `0.1154` против `0.0962`).
- Первые `6/76` закрытых прогонов `tau2-bench TEST` (`656` эпизодов каждый, `0` инфраструктурных ошибок, [`completed_runs_metrics_snapshot.json`](e10_s05_async_guard/results/test_runs/completed_runs_metrics_snapshot.json), до Stage C3 офлайн-доразметки `gemma-3-12b-it`):
  - `B0`: `upstream_all=0.1750`, `env_exact=0.2256`, `p95 dispatch_wait=0.05 ms`.
  - `O2-1.7B` (осн.): `upstream_all=0.1667` (`-0.83 п.п.`), `env_exact=0.2012`, `bg_finished_before_commit=98.25%`, `p95 dispatch_wait=1.61 ms`, `0/2544` ложных блокировок в `telecom`.
  - `O2-1.7B-dedup`: `upstream_all=0.1680` (`-0.70 п.п.`), `env_exact=0.2012`, `bg_finished_before_commit=98.12%`, `p95 dispatch_wait=1.60 ms`.
  - `O2-1.7B-lro` (zero-shot перенос на `retail`): `upstream_all=0.1667`, `env_exact=0.2073`, `retail=0.0260 > 0.0195`, `p95 dispatch_wait=1.57 ms`.
  - `O2-4B` (абляция масштаба): `upstream_all=0.1651`, `env_exact=0.2027`, `bg_finished_before_commit=68.41%`, `p95 dispatch_wait=663.98 ms` (в `412` раз медленнее `O2-1.7B` и выше `6 GB` VRAM без роста точности).
  - `B10_hard` (`TestGuard-4B` CoT proxy): `upstream_all=0.1594` (ниже `O2-1.7B`), `env_exact=0.2058`, `bg_finished_before_commit=1.60%`, `p95 dispatch_wait=26637.49 ms` (в `16545` раз медленнее `O2-1.7B`).
- Сырые выходы: [`experiments/e10_s05_async_guard/results/`](e10_s05_async_guard/results/test_runs/completed_runs_metrics_snapshot.json) (`.jsonl.gz` без потерь + несжатые `*_summary.json` и `*_run_manifest.json`).
- Что ещё идёт: оставшиеся `70/76` прогонов Phase 4C (`B10_soft`, `AgentDojo`, `TACT-Bench`, `B1`–`B9`, `A1`–`A7`, `Qwen3-30B-A3B`, `Hermes-3-8B`), Stage C3 офлайн-оценка `gemma-3-12b-it`, финальный кластерный бутстрэп, Gate 3 / Gate 3b аудит `Codex 6.3 Astra Max`, выключение пода до `$0.00/ч` и сборка статьи.
