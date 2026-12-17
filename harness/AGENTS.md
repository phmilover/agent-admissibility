# Локальные правила харнесса (`harness/`)

Этот файл загружается автоматически при работе внутри `harness/` (progressive disclosure). Общие правила исследования: [корневой AGENTS.md](../AGENTS.md). Архитектура и формулы: [ARCHITECTURE.md](ARCHITECTURE.md). Операторские команды: [README.md](README.md).

## Карта модулей

| Файл | Ответственность | Жёсткий инвариант |
|---|---|---|
| `spec.py` | Контракты `TaskSpec`, `HypothesisSpec`, `SliceScore`, `DebateVerdict` | `TaskSpec.output_polarity` явно задаёт `"allow"` (`T1`/`T3`) vs `"hold"` (`T2`). |
| `dedup.py` | AST-канонизация + 64-зондовая кластеризация | Жёстко удаляем только по каноническому AST; 64-probe кластер сохраняет разные семейства + 10% аудит воскрешения. |
| `sandbox.py` | AST-линтер, пакетный JSONL-воркер, проверка чистоты | Всегда запускать `verify_purity()` (2 перестановки + свежие подпроцессы). Ошибки линтера должны содержать `[AGENT-HINT]`. |
| `foils.py` | Батареи фойлов и детерминированные оракулы | Фойл критика без прохождения `validate_foil_for_task()` карантинизируется (`ADVISORY_ONLY`) и не имеет права вето. |
| `stats.py` | Парные betting e-values, e-BH, кластерный тест, Holm-IUT, мощность | `E_joint = min(E_improve, E_retain)`. Независимая единица — **семейство диалогов (cluster)**. |
| `pareto.py` | 4D Парето-фронт и UCB1-отбор родителей | Никогда не сворачивать `(target, retain, foil, -cost)` в один скаляр безопасности. |
| `evolve.py` | GEPA-мутации по Actionable Side Information (ASI) | ASI строится **строго** по ошибкам `dev_explore`. `dev_calibrate` и `sealed_holdout` запрещены в промпте мутаций. |
| `debate.py` | 2-раундовые слепые дебаты `gpt-6.3-astra` (`xhigh`) | Запрещено передавать `hypothesis_id`, `title`, `mechanism_family`, dev-скоры и ранг; только `anon_id = cand_<sha8>` и `--sandbox read-only`. |
| `pipeline.py` | 5-уровневая воронка и Tier 4 vault | `sealed_holdout` не трогать до `open_confirmatory_holdout()` после заморозки всей когорты $K$. |
| `benchmarks/loaders.py` | Read-only загрузчики `T1`, `T2`, `T3` | Проверять SHA-256 исходных файлов; не пересекать семейства между сплитами. |

## Как добавить новый бенчмарк или задачу

1. Добавить загрузчик в `harness/benchmarks/loaders.py` с проверкой SHA-256, явной декларацией `output_polarity` и разбиением по **независимым семействам** (`Dev-Explore`, `Dev-Calibrate`, `Sealed-Holdout`).
2. Добавить строгий детерминированный оракул и якоря полярности/отрицания/удержания в `harness/foils.py`.
3. Добавить позитивный эталон `harness/examples/golden_<task>.json` и проверить через `./scripts/check.sh`.

## Обязательная проверка после любой правки `harness/`

```sh
./scripts/check.sh
```
