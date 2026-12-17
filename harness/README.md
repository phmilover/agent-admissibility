# `ASTRA-POPPER-GEPA` Mass Hypothesis Falsification & Discovery Harness

Модульный Python-харнесс для массовой проверки гипотез (~1 000+ кандидатов/день на локальном CPU) с защитой от ложных подтверждений, кластерной статистикой и обязательными состязательными дебатами с моделью `gpt-6.3-astra` (`xhigh`).

Подробная спецификация и математика (прошедшая аудиты Decision Gate 1–3): [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Быстрый старт (CLI)

Все команды запускаются из корня worktree (`stonefish`) с `PYTHONPATH=.`:

```sh
# 1. Проверить SHA-256 контрольные суммы и сплиты задачи
PYTHONPATH=. python3 -m harness.cli task-info --task T1_grounding_selective

# 2. Прогнать поток кандидатов (JSONL из HypothesisSpec) через воронку Tiers 0–2
PYTHONPATH=. python3 -m harness.cli run \
  --task T1_grounding_selective \
  --candidates path/to/candidates.jsonl \
  --out experiments/run_out.json

# 3. Полный прогон со слепыми состязательными дебатами gpt-6.3-astra (xhigh) и однократным Tier 4 holdout
PYTHONPATH=. python3 -m harness.cli run \
  --task T1_grounding_selective \
  --candidates path/to/candidates.jsonl \
  --enable-debate --debate-model gpt-6.3-astra --debate-effort xhigh \
  --open-holdout \
  --out experiments/run_out_debated.json

# 4. Отдельные слепые дебаты для одного кандидата
PYTHONPATH=. python3 -m harness.cli debate \
  --task T2_native_ru_admissibility \
  --candidate path/to/one_candidate.json \
  --model gpt-6.3-astra --effort xhigh \
  --transcript-dir experiments/debates/
```

## Тесты и проверка статистической валидности

```sh
PYTHONPATH=. uv run --with pytest pytest -q tests/test_harness.py
```

Проверяет:
- Монте-Карло валидность парных betting e-values ($\mathbb{E}_{H_0}[E] \le 1$) и e-BH FDR ($\le \alpha$ на 1 000 нулевых гипотез);
- кластерный знаковый тест по независимым семействам диалогов и Holm-Bonferroni Intersection–Union;
- AST-дедупликацию и 64-зондовую поведенческую кластеризацию;
- отлов скрытого состояния (state contamination) через 2 перестановки + differential fresh-process spot-check;
- строгие детерминированные оракулы фойлов (`T1`, `T2`, `T3`) и SHA-256 загрузчики датасетов.

## Подключаемые адаптеры дебатов

По умолчанию `harness/debate.py` вызывает `codex exec -m gpt-6.3-astra -c 'model_reasoning_effort="xhigh"' --sandbox read-only --ephemeral --output-schema ...`.
Для расширенных интерактивных расследований в Orca или триады агентов можно подключать:
- **Orca worker:** `orca orchestration worker-start --environment local --agent codex --model gpt-6.3-astra --effort xhigh --worktree current --spec-file <prompt.md>`
- **Claude 3rd Arbiter:** `claude -p --model <model> < <prompt.md>`

## Инварианты безопасности и честности
1. Любые повторно используемые `Dev-Explore` и `Dev-Calibrate` считаются строго **EXPLORATORY**; GEPA ASI читает только `Dev-Explore`.
2. `Sealed-Holdout` (Tier 4) открывается **один раз** для замороженной когорты финалистов $K \le 6$ с расчётом `is_attainable` и `power_at_alternative`.
3. Критик (`gpt-6.3-astra`) **ослеплён** к dev-скорам и рангам кандидата; синтезированные критиком фойлы без прохождения детерминированного оракула помечаются `ADVISORY_ONLY` и не имеют права вето.
