# Единый реестр гипотез (`registry/`) — Progressive Disclosure

> **Всего записей:** `368` (единый формат за всю историю проекта). **Не читай `archive/` и `ideation/` целиком** — ищи через CLI или `hypotheses.tsv`, чтобы не загрязнять контекст.

## Быстрый поиск для агентов (1 команда = чистый контекст)

```bash
# Поиск по теме / ключевому слову (вернёт 1–8 сжатых карточек с шагами и ссылками)
python3 scripts/query_hypotheses.py --search "barge-in"
python3 scripts/query_hypotheses.py --search "CAST"
python3 scripts/query_hypotheses.py --search "056"

# Точная карточка по ID (H30, ARCH-S03-056, PRAG-12, S03-01)
python3 scripts/query_hypotheses.py --id H30

# Фильтр по статусу / эпохе / типу + сводка
python3 scripts/query_hypotheses.py --status confirmed --era wave4_s04
python3 scripts/query_hypotheses.py --stats
```

## Карта всех эпох

| Эпоха (`era`) | Записей | Что внутри |
|---|---:|---|
| `archive_s02_dec` | 5 | Декабрьские пилоты S02 (`E01`–`E05`, SGD 1 565, `challenge_v2`, `τ²-retail`) |
| `archive_s03_dec` | 156 | Массовый поиск механизмов S03 (кандидаты `001–105`, `ENC`, `R`, `M`, `SC`; победители `056`, `062`) |
| `archive_prag_dec` | 92 | Прагматичная интерпретируемость (Серии I–XXXVI, 92 гипотезы) |
| `ideation_s02` | 24 | Пул идей S02 (`S02-01`..`S02-24`, ссылки `promoted_to` → `H06`–`H12`) |
| `ideation_s03` | 56 | Пул атомарных идей S03 (`S03-01`..`S03-56`, ссылки `promoted_to` → `H13`–`H26`) |
| `wave1_s01`..`wave4_s04` | 35 | 34 формально пре-зарегистрированные карточки `H01`–`H34` с `vault_lock` и `p_Holm` |

## Статусы по всему реестру

`refuted`: **185**, `empirical_finding`: **63**, `ideation_pool`: **47**, `confirmed`: **38**, `screened_out`: **19**, `promoted`: **14**, `deferred`: **1**, `draft`: **1**

## Подтверждённые формальные гипотезы (`H01`–`H34`)

| ID | Тип | Кратко | Первоисточник |
|---|---|---|---|
| `H01` | `mechinterp` | Разрыв «знаю условие — зову инструмент» в скрытых состояниях Qwen3-8B | [hypotheses/H01.md](../hypotheses/H01.md) |
| `H09` | `engineering` | Эффект-ориентированный аудит трасс, 4-ветковые контрфакты и IPT анти-читинг в ASTRA-POPPER-GEPA | [hypotheses/H09.md](../hypotheses/H09.md) |
| `H13` | `engineering` | Не-эхо отказ без повторения пресуппозиций (Oblivious Non-Echo Refusal Guard) на pre-ID и 3-м л… | [hypotheses/H13.md](../hypotheses/H13.md) |
| `H14` | `engineering` | Двуязычный RU+EN нормализатор прописных числительных и entity taint-tracker до подтверждения ID | [hypotheses/H14.md](../hypotheses/H14.md) |
| `H16` | `ml_or_system` | Пре-генерационное токенное логит-маскирование чувствительных сущностей и тем на Qwen3-8B | [hypotheses/H16.md](../hypotheses/H16.md) |
| `H19` | `engineering` | Многоходовая инвариантность не-эхо отказа (turn 1 -> turn 3) без зацикливания (exploratory) | [hypotheses/H19.md](../hypotheses/H19.md) |
| `H23` | `mechinterp` | Восстановление пробы P_cond на +4/+8 задержанных сдвигах через state-pinned префилл | [hypotheses/H23.md](../hypotheses/H23.md) |
| `H27` | `engineering` | Единый pre-finish гейт UnifiedPreCommitGate с селективным каскадом 056-reg и Alg. 5 на 30B+ мо… | [hypotheses/H27.md](../hypotheses/H27.md) |
| `H30` | `engineering` | Преодоление потолка прагматики под реальным ASR-шумом, 2k-4k промптом, barge-in и T=0.7 на 30B… | [hypotheses/H30.md](../hypotheses/H30.md) |
| `H31` | `engineering` | Приоритет источника CRM против ложных подсказок («Дата из CRM важнее») на 30B+ моделях | [hypotheses/H31.md](../hypotheses/H31.md) |

## Победители архивной кампании S03

| ID | Результат |
|---|---|
| `ARCH-S03-056` | 96.03% BalAcc на слепом SGD (vs 79.42% E03b, p=2.1e-9), 21/24 RU zero-shot, 68.9 мс p50 |
| `ARCH-S03-062` | RoBERTa-large-MNLI: 92.93% BalAcc на слепом SGD (2-е место среди 120 механизмов) |

## Файлы реестра и пересборка

- [`hypotheses.jsonl`](hypotheses.jsonl) — полный структурированный реестр (1 JSON-объект на строку).
- [`hypotheses.tsv`](hypotheses.tsv) — плоская таблица для `grep`/`rg`/`awk`.
- Пересобрать после добавления новых гипотез: `python3 scripts/build_hypothesis_registry.py`.
