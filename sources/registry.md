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
| A3 неоднозначность | AmbiEnt · [карточка](papers/2304.14399-ambient.md) | arXiv 2304.14399 | полностью (разд. 1–6) | неоднозначность как множество NLI-меток (1 645 примеров; GPT-4 32% дезамб.) |
| A3 | Circa · [карточка](papers/2010.03450-circa.md) | arXiv 2010.03450 | полностью (разд. 1–6) | косвенные ответы на «да/нет» (34 268 пар; -6..10% OOD-сдвиг; вопрос обязателен) |
| A3 | ClarifyMT-Bench · [карточка](papers/2512.21120-clarifymt-bench.md) | arXiv 2512.21120 | полностью (разд. 1–7) | уточнения в многоходовом диалоге (6 120 диалогов, 6 персон) |
| A3 | AmbiK | ACL 2025 long.1593 | выдержка (17.12) | размеченные неоднозначные ситуации (воплощённые агенты, 2 000 задач) |
| B1 (отброшен) | ACBench | arXiv 2505.19433 | аннотация (17.12) | влияние сжатия на агентные способности (MIT) |

**Главная задача по последнему указанию руководителя:** выбрать из них (или найти) бенч, максимально близкий к научной задаче, или взять основу и модернизировать под «изменение условий + перенос на новые сочетания». Итог выбора (`τ²-bench` → `τ²-Shift` + RU OOD) зафиксирован в [`benchmark-matrix.md`](benchmark-matrix.md).

### Методы и анализ

| Работа | Ссылка | Уровень | Зачем нам |
|---|---|---|---|
| Lost with a Map (препринт от руководителя) | arXiv 2609.33883 · [карточка](papers/lost-with-a-map.md) | полностью (разд. 1–7) | информация есть внутри, но не используется в действии; `SAC` выборочное исправление |
| Does VLA Even Know the Basics? / Act2Answer (работа руководителя) | EMNLP 2026 main.1782 · [карточка](papers/act2answer.md) | полностью (разд. 1–7) | связь представлений с действием, послойный `Retention`; перенос на диалоги (`H01`) |
| (How) Do Language Models Track State? · [карточка](papers/2503.02854-track-state.md) | arXiv 2503.02854 | полностью (разд. 1–6, App. A–H) | механизм отслеживания состояния (перестановки S3/S5; ассоциативная привязка) |
| LLMs Get Lost in Multi-Turn Conversation · [карточка](papers/2505.06120-lost-in-conversation.md) | arXiv 2505.06120 | полностью (разд. 1–9, App. A–G) | падение при постепенном раскрытии (-39% отн.; Snowball возвращает 15–20%) |
| The Calls are Coming from Inside the Model · [карточка](papers/2608.27750-calls-inside-model.md) | arXiv 2608.27750 | полностью (разд. 1–4) | ошибки вызова по скрытым состояниям (>0,80 AUROC; перенос >0,75) |
| CAST: Programming Refusal with Conditional Activation Steering | arXiv 2409.05907 · [карточка](papers/2409.05907-cast.md) | полностью (разд. 1–6) | условный steering (`H02`, см. также [`cast-transfer.md`](cast-transfer.md)) |
| SynCode · [карточка](papers/2403.01632-syncode.md) | arXiv 2403.01632 | полностью (разд. 1–8) | пре-генерационное CFG-маскирование через DFA (`-96%` синт. ошибок) |
| IterGen · [карточка](papers/2410.07295-itergen.md) | arXiv 2410.07295 | полностью (разд. 1–6) | символьная навигация и KV-откат (100% снятие Enron-утечек за +0,12–0,21 с) |
| ClarifySAE · [карточка](papers/2025.emnlp-main.813-sparse-ambiguity-neurons.md) | github sn0rkmaiden/clarifySAE-steering | частично (README) | SAE-поиск признаков (`ClarifyScore`/`OutputScore`) для уточнений |
| Sparse Neurons Carry Strong Signals of Question Ambiguity · [карточка](papers/2025.emnlp-main.813-sparse-ambiguity-neurons.md) | EMNLP 2025 main.813 | полностью (разд. 1–6) | 1–3 AEN-нейрона на prefill; steering переводит 50–52% в уточнение |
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
| 2608.27750 · [карточка](papers/2608.27750-calls-inside-model.md) | Probe-based detection of tool-calling errors | полностью (§1–§4) | @lit-s03 | средние слои (`>0,80 AUROC`), перенос на новые типы ошибок (`>0,75`) |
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

## Discovery S03 (18.12.2026 — Волна 3: речевая допустимость и прагматика)

Выполнено `@lit-s03` после утверждения обезличенной таксономии [`s03-task-taxonomy.md`](../context/s03-task-taxonomy.md) (8 классов сбоев и пробелы `bitmanager-platform/guards/`):

- **Индекс обзора S03:** [`discovery-s03/README.md`](discovery-s03/README.md) — сводка и выводы по двум направлениям Волны 3 (`E06`–`E07`).
- **Сырой пул (`84` новые статьи 2024–2026, `0` пересечений с S01/S02):** [`discovery-s03/raw-candidates.md`](discovery-s03/raw-candidates.md) — `42` по Направлению 1 (речевая допустимость, taint, пресуппозиции, латентность) + `42` по Направлению 2 (бэкченелы, усталость `8–14` ходов, OOD-воздержание, мехинтерп). Все верифицированы через `export.arxiv.org/api/query` (`82`) и `aclanthology.org` (`2`).
- **Шортлист топ-20 для Волны 3:** [`discovery-s03/shortlist.md`](discovery-s03/shortlist.md).
- **Углублённые в S03 карточки новых статей (`16` шт., в дополнение к `9` базовым карточкам выше):**

| Трек | Название | Ссылка и карточка | Уровень чтения | Зачем для `E06`–`E07` и `runtime_guard/` |
|---|---|---|---|---|
| D1A | CIV: Contextual Integrity Verification | `arXiv:2508.09288` · [карточка](papers/2508.09288-civ-contextual-integrity.md) | частично (разд. 1, 3–6) | крипто-решётка доверия и `-∞` маска (`0% ASR`, `0% FPR`) |
| D1A | VoxPrivacy | `arXiv:2601.19956` · [карточка](papers/2601.19956-voxprivacy.md) | частично (разд. 1–3, 4.5, 5.1) | интеракциональная приватность в речи (~`50%` на speaker-key доступе, `AGN-1143`) |
| D1A | Loose Lips (`CIMemories Dialogue`) | `arXiv:2610.14071` · [карточка](papers/2610.14071-loose-lips.md) | частично (разд. 1, 3–7) | утечка утроена к 6-му ходу; `Thinking`-модели текут чаще; `PC2 +39%` |
| D1B | AgentLeak | `arXiv:2602.11510` · [карточка](papers/2602.11510-agentleak.md) | частично (разд. 1–2, 6E) | скрытые каналы `C2` текут в `68,8%` vs `27,2%` `C1` (`41,7%` мимо пост-аудита) |
| D1B | Stored Is Not Supported | `arXiv:2609.02127` · [карточка](papers/2609.02127-stored-not-supported.md) | частично (разд. 1, 4.5, 5.3) | типизированный `provenance DAG` и безопасное свидетельство отказа (`0/19` vs `18/19`) |
| D1C | False Presuppositions (`FLEX`) | `arXiv:2505.22354` · [карточка](papers/2505.22354-false-presuppositions.md) | частично (Табл. 1–5) | `50–91%` аккомодации ложных пресуппозиций; интеракционные частицы `67,36%` |
| D1C | Auditing Escalation Reliability | `arXiv:2610.21270` · [карточка](papers/2610.21270-auditing-escalation-reliability.md) | частично (разд. 1, 6A, 6E–8) | сбои `Escalate/Clarify` под конфликтами (`32–97%`); regex OOV обвал `1,00 → 0,00` |
| D1D | LeanGuard | `arXiv:2606.26686` · [карточка](papers/2606.26686-leanguard.md) | частично (разд. 1–8) | `CoT` не помогает (`5,08%` flip); 395M энкодер даёт `~100×` ускорение и `44,8 TPR@1%FPR` |
| D1D | Streaming Content Monitor (`SCM`) | `arXiv:2506.09996` · [карточка](papers/2506.09996-streaming-content-monitor.md) | частично (разд. 1–3, 5–6) | потоковый перехват на `18%` токенов (`97,45–97,91 F1`, `0,28–1,22 мс/токен`) |
| D2A | Aligning Backchannel Representations | `arXiv:2604.16622` · [карточка](papers/2604.16622-aligning-backchannel-representations.md) | частично (разд. 1–7) | контекст 5+ ходов и оси `Polarity × Surprisal` для бэкченелов (`AGN-1517`/`827`) |
| D2B | Clarification Is Not Correction | `arXiv:2609.25337` · [карточка](papers/2609.25337-clarification-not-correction.md) | частично (разд. 1–3, 4.4–6) | коллапс постериора; `Single-State Ledger` ухудшает залипание (`0,295`), двухфазный откат обнуляет |
| D2B | State Integrity Collapse (`StateTrack-Bench`) | `arXiv:2610.31314` · [карточка](papers/2610.31314-state-integrity-collapse.md) | частично (разд. 1–8) | `88,6%` сбоев — `SIC+` (помнит, но нарушает); устаревший якорь `SSA` вредит в `74,3%` |
| D2B | Proactive Interference (`PI-LLM`) | `arXiv:2506.08184` · [карточка](papers/2506.08184-proactive-interference.md) | частично (разд. 1–7, 9) | лог-линейная деградация независимо от окна `128k`; «забудь» не работает, помогает гейт `Mock-QA-reset` |
| D2C | AbstentionBench | `arXiv:2506.09038` · [карточка](papers/2506.09038-abstentionbench.md) | частично (разд. 1, 3–5) | масштаб не помогает, `RLVR`/reasoning снижает воздержание на `24%` (`AGN-1518`) |
| D2C/D | Recognition–Refusal Misalignment | `arXiv:2608.29109` · [карточка](papers/2608.29109-recognition-refusal-misalignment.md) | полностью (разд. 1–7) | пре-ген `A-null` проба `AUC 0,939`, но ортогональна оси safety-отказа ($\cos = 0,087$) |
| D2D | Soft Evasive Refusal (`SER`) | `arXiv:2612.02348` · [карточка](papers/2612.02348-soft-evasive-refusal.md) | частично (разд. 1–4.8) | дистракторы толкают к уклонению (`19,3% → 30,7%`); отворот от `SER` бьёт по честному отказу (`52% → 35,5%`) |
| S07 | Model Specializer | `arXiv:2612.25603` · [карточка](papers/2612.25603-model-specializer.md) | полностью (разд. 1–5, прил. A–F) | 8-шаговый state-gated харнесс ADK + `bwrap` + закрытый `Researcher` + pre-commit `Auditor` (`98%` pass, сбои `14,7% → 5,3%`) для [`H40`](../hypotheses/H40.md) |
| S07 | Harness² (и RRSI `arXiv:2609.24972`) | `arXiv:2610.14224` · [карточка](papers/2610.14224-harness2.md) | полностью (код `google-research/harness2` + README) | дерево `c1..c8`, ветки `INV`/`DOM`, файловые трассы без утечки грейдера и регуляризованный отбор обвязки для [`H40`](../hypotheses/H40.md) |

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
