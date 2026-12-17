---
name: mass-hypothesis-harness
description: Протокол массовой проверки гипотез (~1 000/день) и обязательных состязательных дебатов с gpt-6.3-astra (xhigh) на базе ASTRA-POPPER-GEPA в репозитории agent-admissibility. Используй при запуске кампаний проверки гипотез, эволюции механизмов (GEPA) и при каждом архитектурном или статистическом решении.
---

# Массовая проверка гипотез (`ASTRA-POPPER-GEPA`) и дебаты с `gpt-6.3-astra`

## Когда применять
- Запуск массовой проверки кандидатов (десятки–тысячи гипотез) на кешированных данных или реплее.
- Любое ключевое решение по архитектуре эксперимента, метрикам, выбору фреймворка или продвижению финалистов в `Sealed-Holdout`.

## 5-уровневая воронка (разделение Exploratory vs Confirmatory)
1. **Tier 0 (Intake & Dedup):** строгий `HypothesisSpec` + AST safety linter + жёсткая AST-дедупликация + 64-зондовая поведенческая кластеризация (с сохранением структурно различных семейств и 10% аудитом воскрешения).
2. **Tier 1 (Purity & Foil Sieve):** быстрый пакетный JSONL-сандбокс + проверка инвариантности к 2 перестановкам + differential fresh-process spot-check + нулевая терпимость к провалу polarity/negation/retention якорей.
3. **Tier 2 (Exploratory Pareto Arena):** раздельные `Dev-Explore` (только для GEPA ASI) и `Dev-Calibrate` (скрининг). Вектор `(family_target_catch, family_retention_safety, foil_pass_rate, -cost_passes)` — никогда не сворачивать безопасность в один скаляр. Парные family-level betting e-values (`min(E_improve, E_retain)`) + e-BH как консервативный фильтр.
4. **Tier 3 (GEPA Evolution + Blinded `gpt-6.3-astra` Adversarial Debate):**
   - Вызов критика строго в read-only режиме:
     ```sh
     codex exec -m gpt-6.3-astra -c 'model_reasoning_effort="xhigh"' --sandbox read-only --ephemeral -o <out.md> - < <prompt.md>
     ```
   - Критик ослеплён к dev-скорам, проверяет соответствие кода заявленной гипотезе (Code-to-Claim Faithfulness) и синтезирует новые контрпримеры-фойлы.
   - Только фойлы, прошедшие детерминированный оракул (`harness/foils.py`), исполняются на кандидате и могут его отклонить; остальные уходят в `ADVISORY_ONLY`.
5. **Tier 4 (Single-Use Confirmatory Holdout Vault):**
   - Заморозить всю когорту финалистов ($K \le 6$, SHA-256) **до** открытия `Sealed-Holdout`.
   - Независимая единица — **семейство диалогов (cluster)**. Применять Holm-adjusted Intersection–Union $p_{\text{claim}} = \max(p_{\text{efficacy}}, p_{\text{retention}})$ и всегда печатать `confirmatory_feasibility()` (`is_attainable` + `power_at_alternative`). Если выборка не позволяет достичь $\alpha/K$, помечать результат `UNDERPOWERED_EXPLORATORY_HOLDOUT`.

## Обязательное правило дебатов на решениях
При выборе фреймворка, изменении статистического критерия, пререгистрации эксперимента или публикации выводов:
1. Сформулировать позицию и доказательства в файле `<gate>_round1_prompt.md`.
2. Вызвать `gpt-6.3-astra` (`xhigh`, `--sandbox read-only`) с задачей найти уязвимости и контрпримеры.
3. Зафиксировать вердикт, спорные пункты и внесённые правки в `experiments/.../debates/`. Не игнорировать выявленные блокеры.

## Команды запуска
См. `harness/README.md` (`python3 -m harness.cli task-info | run | debate`) и `tests/test_harness.py`.
