# Реестр источников

Уровень прочтения: `выдержка` (сниппет поиска), `аннотация`, `частично (разделы)`, `полностью (основной текст, разд. ...)`. Карточки ключевых работ — в `papers/*.md` по шаблону внизу; сравнительная матрица 18 бенчмарков (`T1`) — в [`benchmark-matrix.md`](benchmark-matrix.md).
Ведёт agy. Сначала раздел «От команды и руководителя» (номера arXiv/ACL верифицированы 17.12.2026), затем находки claude (01.12.2026, 5 веб-поисков: это не обзор, а стартовый список).

## От команды и руководителя

Работы, которые команда разобрала до 24.11.2026 (см. `context/supervisor-brief.md`). Номера arXiv/ACL сверены 17.12.2026 (`@lit-bench`): все 15 ссылок соответствуют названиям.

### Бенчмарки (13 основных + 2 смежных)

| Вопрос | Работа | Ссылка | Уровень | Зачем нам |
|---|---|---|---|---|
| A1 сценарий | τ-bench | arXiv 2406.12045 | аннотация (17.12) | диалог, инструменты, правила домена (MIT) |
| A1 | τ²-bench | arXiv 2506.07982 · [карточка](papers/2506.07982-tau2-bench.md) | полностью (разд. 1–5) | действия агента и пользователя в общей среде (MIT; основа `τ²-Shift`) |
| A1 | SOPBench | arXiv 2503.08669 · [карточка](papers/sopbench-and-revbench.md) | полностью (разд. 1–6) | процедуры и ограничения, графы поведения (MIT; одноходовой ввод) |
| A1 | FlowBench | arXiv 2406.14884 | аннотация (17.12) | workflow текстом, кодом, блок-схемой (51 сценарий, 6 доменов) |
| A1 | ABCD | arXiv 2104.00783 | аннотация (17.12) | диалоги поддержки, действия по правилам компании, >10K диалогов (MIT) |
| A2 многоходовые ошибки | MultiChallenge | arXiv 2501.17399 | аннотация (17.12) | удержание требований из контекста (чат, LLM-judge) |
| A2 | Multi-IF | arXiv 2410.15553 | аннотация (17.12) | инструкции на 3 ходах и 8 языках вкл. RU (Apache-2.0) |
| A2 | ACEBench | arXiv 2501.12851 | аннотация (17.12) | неполные инструкции, многоходовой вызов инструментов (MIT) |
| A2 | When2Call | arXiv 2504.18851 | аннотация (17.12) | вызвать, переспросить или отказать (Apache-2.0) |
| A2 | ToolSandbox | arXiv 2408.04682 | аннотация (17.12) | состояние среды, зависимости действий (Apple custom license) |
| A3 неоднозначность | AmbiEnt | arXiv 2304.14399 | аннотация (17.12) | неоднозначность и варианты прочтения (1 645 примеров) |
| A3 | Circa | arXiv 2010.03450 | аннотация (17.12) | косвенные ответы на «да/нет» (34 268 пар) |
| A3 | ClarifyMT-Bench | arXiv 2512.21120 | аннотация (17.12) | уточнения в многоходовом диалоге (6 120 диалогов, 6 персон) |
| A3 | AmbiK | ACL 2025 long.1593 | выдержка (17.12) | размеченные неоднозначные ситуации (воплощённые агенты, 2 000 задач) |
| B1 (отброшен) | ACBench | arXiv 2505.19433 | аннотация (17.12) | влияние сжатия на агентные способности (MIT) |

**Главная задача по последнему указанию руководителя:** выбрать из них (или найти) бенч, максимально близкий к научной задаче, или взять основу и модернизировать под «изменение условий + перенос на новые сочетания». Итог выбора (`τ²-bench` → `τ²-Shift` + RU OOD) зафиксирован в [`benchmark-matrix.md`](benchmark-matrix.md).

### Методы и анализ

| Работа | Ссылка | Уровень | Зачем нам |
|---|---|---|---|
| Lost with a Map (препринт от руководителя) | arXiv 2609.33883 · [карточка](papers/lost-with-a-map.md) | полностью (разд. 1–7) | информация есть внутри, но не используется в действии; `SAC` выборочное исправление |
| Does VLA Even Know the Basics? / Act2Answer (работа руководителя) | EMNLP 2026 main.1782 · [карточка](papers/act2answer.md) | полностью (разд. 1–7) | связь представлений с действием, послойный `Retention`; перенос на диалоги (`H01`) |
| (How) Do Language Models Track State? | arXiv 2503.02854 | не читали | механизм отслеживания состояния (перестановки) |
| LLMs Get Lost in Multi-Turn Conversation | arXiv 2505.06120 | не читали | падение качества при постепенном раскрытии задачи |
| The Calls are Coming from Inside the Model | arXiv 2608.27750 | не читали | ошибки вызова по скрытым состояниям; слабость на многоходовых |
| CAST: Programming Refusal with Conditional Activation Steering | arXiv 2409.05907 · [карточка](papers/2409.05907-cast.md) | полностью (разд. 1–6) | условный steering (`H02`, см. также [`cast-transfer.md`](cast-transfer.md)) |
| SynCode | arXiv 2403.01632 | не читали | ограничение генерации; не про внутренние сигналы |
| IterGen | arXiv 2410.07295 | не читали | итеративная генерация; кандидат в baseline |
| ClarifySAE | github sn0rkmaiden/clarifySAE-steering | не читали | SAE-вмешательство повышает склонность переспрашивать |
| Sparse Neurons Carry Strong Signals of Question Ambiguity | EMNLP 2025 main.813 | не читали | неоднозначность по малому набору нейронов |
| Understanding AI from the Inside | arXiv 2611.08438 | не читали | обзор MI; команда читает |
| MAESTRO (CARE / CARL + скилл) | airi-maestro.github.io/maestro-page · [карточка](papers/maestro-carl.md) | частично (лендинг, skill overview, ARCHITECTURE §1) | образец оформления: библиотека + скилл + лендинг |

## Находки claude 01.12: законное изменение условий + вызов инструмента

Сначала прочитать эти работы: любая из них может уже занимать нишу.

| id | Работа | Уровень | Кто | Зачем нам |
|---|---|---|---|---|
| 2609.32428 | Authorization Closure Graph: minimal repair, evolving user instructions | выдержка | @agy | меняющиеся инструкции пользователя |
| 2609.33910 | When Consent Outlives Context: Residual Authority Replay · [карточка](papers/consent-and-commit-auth.md) | полностью (разд. 1–7) | @lit-bench | устаревшее согласие (+35,1 п.п. ASR на AgentDojo, +24,9 п.п. на Terminal-Bench) |
| zenodo 23854360 | RevBench: mid-task permission revocation · [карточка](papers/sopbench-and-revbench.md) | выдержка (Zenodo HTTP 403) | @lit-bench | отзыв разрешения посреди задачи; per-call проверка ошиблась в 57,9% из 720 прогонов |
| 2609.34790 | CoSec: agent security in communities | выдержка | @agy | неудачный отзыв, перенос из прошлого шага |
| 2606.06460 | Will the Agent Recuse, and Will It Stop? | выдержка | @agy | сигналы управления посреди работы |
| 2607.10487 | Commit-Time Authorization for LLM Agents · [карточка](papers/consent-and-commit-auth.md) | полностью (разд. 1–8) | @lit-bench | временные полномочия, `Coherent(J)` + `COMMITGATE`, проверка на границе коммита |
| 2610.27548 | AuthorizationBench (Act Beyond Your Authorization) | аннотация (17.12) | @lit-bench | выход за полномочия в 19,2% из 6 864 траекторий (286 задач, MIT) |
| 2611.31756 | TACT-Bench | аннотация (17.12) | @lit-bench | многоходовое давление, метрика PST; политика статична (Apache-2.0) |
| 2605.30219 | When Should Models Change Their Minds? Contextual Belief Management | выдержка | @agy | пробы и steering для пересмотра; −46,1% ошибок |

## Внутреннее состояние и вызовы инструментов

| id | Работа | Уровень | Кто | Зачем нам |
|---|---|---|---|---|
| 2605.07990 | Tool Calling is Linearly Readable and Steerable | аннотация | @agy | векторы инструментов, steering 56–78%, AUROC ошибок 0,61–0,78; 8 моделей 4–27B |
| 2610.20808 | PRISM: transfer and limits of activation interventions | аннотация | @agy | перенос на арабский −21,95 п.п.; NF4-копия для меток |
| 2608.27750 | Probe-based detection of tool-calling errors | выдержка | | средние слои, перенос на новые типы ошибок |
| 2608.00218 | A Few Neurons Reveal When LLMs Misuse Tools | выдержка | | разреженные нейроны: детекция и steering |
| 2609.33039 | Detecting Harmful Trajectories from Internal States | выдержка | | замороженная модель, траектории агента |
| 2611.37857 | Monitoring Activations for Cyber Misuse | выдержка | | рекуррентный монитор по токенам |
| 2606.22673 | AgentLens: safety steering, multi-turn coding agent | выдержка | | пошаговые пробы в многоходовом агенте |
| 2610.19679 | MCAIR | выдержка | | отчёт агента не совпадает с действиями |
| 2611.18514 | Can MI explain agent failures? (web hallucination) | выдержка | | steering исправил 85%, сломал 7% верных |

## Осторожность в методе

| id | Работа | Уровень | Кто | Зачем нам |
|---|---|---|---|---|
| 2603.18353 | Interpretability without actionability | аннотация | | проба 98% AUROC, а steering почти не исправляет |
| 2610.04575 | From Probe Scores to Alarm Policies | аннотация | @agy | AUROC ≠ рабочий порог; считать при фиксированной доле ложных тревог |
| 2610.07270 | Does the Model Use the Feature? | выдержка | | steering ≠ механизм |
| 2611.08438 | Understanding AI from the Inside (обзор MI для безопасности) | аннотация | | общая рамка проверки утверждений; есть ноутбуки |

## Найти

- AmbiEnt и бенчи на косвенные ответы и согласие: какие оси можно переиспользовать.
- Работы за последние две недели (после 17.12.2026) — см. выполненный обзор S02 ниже.

## Discovery S02 (17.12.2026): свежие статьи конференций 2025–2026

Проведён непересекающийся поиск по 4 трекам (`115` новых верифицированных статей, **0** дублей с разделами выше): методология и связь с `H01` — [`discovery-s02/README.md`](discovery-s02/README.md), полный реестр — [`discovery-s02/raw-candidates.md`](discovery-s02/raw-candidates.md), Топ-20 матрица — [`discovery-s02/shortlist.md`](discovery-s02/shortlist.md).

| Трек | Ключевая работа (полные карточки) | Ссылка | Уровень | Зачем нам |
|---|---|---|---|---|
| T1 Мехинтерп | Model-Adaptive Tool Necessity (NeurIPS 2026) | `arXiv:2605.14038` · [карточка](papers/2605.14038-tool-necessity-gap.md) | полностью (разд. 1–6, App. A–F) | независимое подтверждение `H01` на `Qwen3-8B` + ортогонализация $w_c \perp w_a$ на $t=-1$ |
| T1 Мехинтерп | Beyond the Black Box | `arXiv:2605.06890` · [карточка](papers/2605.06890-beyond-black-box.md) | полностью (разд. 1–7, App. A) | плотные пробы точнее SAE на 6–10 п.п.; SAE как слой диагностики |
| T1 Мехинтерп | Probes Read Situation, Not Action (ICML AIWILD 2026) | `arXiv:2606.30449` · [карточка](papers/2606.30449-situation-not-action.md) | полностью (разд. 1–8) | стресс-тесты `H01`/`H02`: общий префикс, кросс-домен, нейтральные контроли |
| T1 Пост-CAST | V-Steer: Steering Instruction Hierarchies (COLM 2026) | `arXiv:2607.26228` · [карточка](papers/2607.26228-v-steer.md) | полностью (разд. 1–6, App. A–B) | замена `CAST` (`H02`): DLA-отбор голов + редактирование `V`-кэша спанов |
| T2 Гарды | Progent: Privilege Control | `arXiv:2504.11703` · [карточка](papers/2504.11703-progent.md) | полностью (разд. 1–8, App. E) | `forbid > allow` + Z3 сужения + structured `return msg` (`H04`) |
| T2 Гарды | APPA: Recoverable IFC | `arXiv:2607.24625` · [карточка](papers/2607.24625-appa.md) | полностью (разд. 1–6, App. C–D) | `prior` / `fork+attest-schema` против обвала полезности (`FRR` в `H03`) |
| T2 Гарды | Policy-Constrained Causal Repair | `arXiv:2612.00565` · [карточка](papers/2612.00565-policy-causal-repair.md) | полностью (разд. 1–3, App. C–F) | `PolicyOK ∧ IntentOK` до ремонта + `Alg. 5` (прямой фикс `H04` на `τ²-bench`) |
| T2 Гарды | FORGE: Formal Policy Enforcement | `arXiv:2602.16708` · [карточка](papers/2602.16708-forge.md) | полностью (разд. 1–7, App. E–H) | `Soufflé` на `DependsOn` (`+31,1 п.п.` на `τ²-bench`), дизъюнкт против FRR (`H03`) |
| T3 Диалог | StateWise: Evolving Constraints | `arXiv:2610.33766` · [карточка](papers/2610.33766-statewise.md) | полностью (разд. 1–9) | скрытые надгробия $R_t$ (запрет показа отмен LLM!) + relapse-DPO |
| T3 Калибровка | SAGE-Agent + PA_Score (NeurIPS 2026) | `2511.08798` + `2610.04239` · [карточка](papers/conformal-clarify-uq.md) | полностью (разд. 1–8/10) | `EVPI == 0` при полном слот-домене + конформ по перефразам на `Qwen3-8B` |
| T3 Голос | Heard Enough to Act (subm. ICASSP 2027) | `arXiv:2610.34653` · [карточка](papers/2610.34653-heard-enough-voice.md) | полностью (разд. 1–5) | аудио `τ²-bench`, разделение детектор `{unsure, hold}` → форматтер → гард |
| T3 RU перенос | Safety Kernel: Cross-Lingual Defense | `arXiv:2610.24614` · [карточка](papers/2610.24614-safety-kernel-ru.md) | полностью (разд. 1–5) | `0,12%` `SCAR`-ядро в `Qwen3-8B`: zero-shot перенос на `RU` без роста `FRR` |
| T4 Бенчи | Reason Less, Verify More | `arXiv:2607.07405` · [карточка](papers/2607.07405-reason-less-verify-more.md) | полностью (разд. 1–6) | аудит правил на `τ²-bench` (`firing/non-firing`, per-gate precision) |
| T4 Бенчи | AgentBoundary | `arXiv:2609.33658` · [карточка](papers/2609.33658-agentboundary.md) | полностью (разд. 1–6, App. B–G) | 4-ветковые семейства (`HB vs CM`), `GuardAgent`-коллапс, `non-swappability` |
| T4 Бенчи | CAREFUL-Bench | `arXiv:2611.02978` · [карточка](papers/2611.02978-careful-bench.md) | полностью (разд. 1–8) | автовывод эффектов БД; нулевой эффект пассивных `MCP Hints` на `Qwen3-8B` |

## Шаблон карточки `papers/<id>.md`

```
# <название> (<id>)
Прочитано: полностью | частично (разделы) · кто · дата
Проблема на примере:
Механизм:
Результаты (цифры с разделом/таблицей):
Ограничения (свои и авторов):
Применимость к нам: какая гипотеза, что берём, чего не хватает
```
