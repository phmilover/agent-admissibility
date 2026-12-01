# Реестр источников

Уровень прочтения: `выдержка` (сниппет поиска), `аннотация`, `полностью`. Карточка прочитанного целиком — в `papers/<arxiv-id>.md` по шаблону внизу.
Найдено 01.12.2026 (claude, 5 веб-поисков). Это не обзор, а стартовый список. Ведёт agy.

## Ниша: законное изменение условий + вызов инструмента

Сначала прочитать эти работы: любая из них может уже занимать нишу.

| id | Работа | Уровень | Кто | Зачем нам |
|---|---|---|---|---|
| 2609.32428 | Authorization Closure Graph: minimal repair, evolving user instructions | выдержка | @agy | меняющиеся инструкции пользователя |
| 2609.33910 | When Consent Outlives Context: Residual Authority Replay | выдержка | @agy | устаревшее согласие |
| zenodo 23854360 | RevBench: mid-task permission revocation | выдержка | @agy | отзыв разрешения посреди задачи; per-call проверка ошиблась в 57,9% из 720 прогонов |
| 2609.34790 | CoSec: agent security in communities | выдержка | @agy | неудачный отзыв, перенос из прошлого шага |
| 2606.06460 | Will the Agent Recuse, and Will It Stop? | выдержка | @agy | сигналы управления посреди работы |
| 2607.10487 | Commit-Time Authorization for LLM Agents | выдержка | | временные полномочия |
| 2610.27548 | AuthorizationBench (Act Beyond Your Authorization) | выдержка | | выход за полномочия в 19,2% траекторий |
| 2611.31756 | TACT-Bench | аннотация | | многоходовое давление; политика, судя по аннотации, не меняется |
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

- Готовые SAE и транскодеры под Qwen3.x и Gemma-4 (Gemma Scope, Qwen-Scope и т. п.): что есть, для каких слоёв.
- AmbiEnt и бенчи на косвенные ответы и согласие: какие оси можно переиспользовать.
- τ-bench и расширения с меняющейся политикой.
- Работы за последние две недели (после 15.11.2026).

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
