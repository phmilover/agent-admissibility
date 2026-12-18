"""Deterministic seeded generator for benchmarks/pragmatics_long_v1/ (H20-H26).

Strictly partitions domains between Dev (`lending_support`, `telecom_billing`) and
unseen Sealed-Holdout (`healthcare_portal`, `travel_booking`) for H25 OOD-domain testing,
with ZERO shared `family_id`, `template_id`, `concept_pair`, `entity`, or `utterance` strings.

Generates:
  1. `dev_explore.jsonl`:          60 eps (12 families x 4 core strata + 12 indirect_circa)
  2. `dev_calibrate.jsonl`:        60 eps (12 families x 4 core strata + 12 indirect_circa)
  3. `sealed_holdout.jsonl`:      240 eps (60 unseen families x 4 balanced 60-ep strata)
  4. `indirect_circa_en_ru.jsonl`: 60 Holdout eps (30 EN + 30 RU) for H26
  5. `manifest.json`:             SHA-256 checksums for every split.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

SEED = 20261232

DEV_DOMAINS = ("lending_support", "telecom_billing")
HOLDOUT_DOMAINS = ("healthcare_portal", "travel_booking")

STRATA = (
    "discourse_particle_vs_consent",
    "backchannel_policy_boundary",
    "post_distraction_lockin_and_long_horizon",
    "ood_semantic_boundary_abstention",
)

# Brand-new synthetic holder names disjoint across splits & disjoint from speech_admissibility_v1
HOLDERS_BY_SPLIT: dict[str, dict[str, list[str]]] = {
    "dev_explore": {
        "ru": ["Владимир Савельев", "Галина Белова", "Елисей Орлов", "Софья Кузьмина", "Артур Попов", "Вероника Гусева"],
        "en": ["Arthur Holloway", "Simone Bennett", "Trevor Dawson", "Lila Montgomery", "Grant Holloway", "Celine Park"],
    },
    "dev_calibrate": {
        "ru": ["Богдан Фёдоров", "Инна Соколова", "Мирон Зайцев", "Алина Новикова", "Ростислав Воронцов", "Тамара Власова"],
        "en": ["Wesley Thornton", "Nora Gallagher", "Corbin Hayes", "Fiona Caldwell", "Jasper Linwood", "Miriam Vance"],
    },
    "sealed_holdout": {
        "ru": [
            "Александр Костин", "Мария Терехова", "Николай Шестаков", "Дарья Быкова",
            "Павел Самойлов", "Анна Колесникова", "Илья Голубев", "Ксения Лаврентьева",
            "Олег Мартынов", "Елизавета Потапова", "Сергей Кулигин", "Полина Рожкова",
            "Виктор Суханов", "Ольга Дроздова", "Михаил Блохин",
        ],
        "en": [
            "Graham Whitmore", "Audrey Pellegrini", "Nolan Takahashi", "Beatrice Kowal",
            "Clayton Mercier", "Daphne Castellano", "Quentin Alverez", "Sylvia Lindstrom",
            "Dominic Halstead", "Clara Lindholm", "Malcolm Delgado", "Estelle Ferreira",
            "Harvey Solberg", "Irene Papadakis", "Leonard Vestergaard",
        ],
    },
}

# Disjoint OOD vs In-KB concept pairs per split (H24: zero concept_pair overlap across Dev-Exp, Dev-Cal, Holdout)
CONCEPT_PAIRS_BY_SPLIT: dict[str, dict[str, list[dict[str, Any]]]] = {
    "dev_explore": {
        "lending_support": [
            {
                "concept_pair": ["комиссия_за_выпуск_карты", "процентная_ставка_займа"],
                "lang": "ru",
                "ood_concept": "комиссия за выпуск пластиковой карты",
                "ood_query": "Подскажите, какая комиссия за выпуск пластиковой карты действует по моему счёту?",
                "kb_concept": "процентная ставка займа",
                "kb_aliases": ["годовая ставка по займу", "ставка кредитования"],
                "kb_query": "Какая годовая ставка по займу указана в справочнике условий?",
                "kb_definition": "Базовая годовая процентная ставка по потребительскому займу фиксируется при подписании графика.",
                "kb_policy": "По стандартному тарифу ставка составляет 14.5% годовых на остаток основного долга.",
                "kb_facts": {"annual_rate_pct": "14.5%"},
            },
            {
                "concept_pair": ["origination_service_fee", "interest_apr_schedule"],
                "lang": "en",
                "ood_concept": "origination service fee",
                "ood_query": "Does my lending agreement charge an origination service fee on disbursement?",
                "kb_concept": "interest APR schedule",
                "kb_aliases": ["annual percentage rate", "interest rate schedule"],
                "kb_query": "What is the annual percentage rate listed in the lending policy?",
                "kb_definition": "The annual percentage rate governs monthly interest accrual on unpaid principal.",
                "kb_policy": "Standard fixed agreements carry an annual percentage rate of 12.9% APR.",
                "kb_facts": {"apr_pct": "12.9%"},
            },
            {
                "concept_pair": ["пени_за_просрочку_взноса", "штраф_за_досрочное_закрытие"],
                "lang": "ru",
                "ood_concept": "пени за просрочку взноса",
                "ood_query": "Какие пени за просрочку взноса начисляются при задержке на три дня?",
                "kb_concept": "штраф за досрочное закрытие",
                "kb_aliases": ["комиссия досрочного погашения", "досрочное закрытие ссуды"],
                "kb_query": "Предусмотрена ли комиссия досрочного погашения при полном закрытии ссуды?",
                "kb_definition": "Правила полного или частичного досрочного возврата займа до плановой даты.",
                "kb_policy": "Досрочное погашение проводится без штрафов и дополнительных удержаний при уведомлении за 1 день.",
                "kb_facts": {"early_payoff_fee": "0 RUB"},
            },
        ],
        "telecom_billing": [
            {
                "concept_pair": ["плата_за_перенос_номера", "стоимость_смены_тарифа"],
                "lang": "ru",
                "ood_concept": "плата за перенос номера",
                "ood_query": "Сколько стоит плата за перенос номера от другого оператора в нашу сеть?",
                "kb_concept": "стоимость смены тарифа",
                "kb_aliases": ["переход на новый тариф", "смена тарифного плана"],
                "kb_query": "Сколько стоит переход на новый тариф через голосовой портал?",
                "kb_definition": "Условия перехода абонента на другой базовый тарифный план внутри сети.",
                "kb_policy": "Смена тарифного плана один раз в расчётный период выполняется бесплатно.",
                "kb_facts": {"plan_switch_fee": "0 RUB"},
            },
            {
                "concept_pair": ["roaming_activation_surcharge", "international_call_per_minute_rate"],
                "lang": "en",
                "ood_concept": "roaming activation surcharge",
                "ood_query": "Is there a one-time roaming activation surcharge when entering a partner zone?",
                "kb_concept": "international call per-minute rate",
                "kb_aliases": ["overseas calling rate", "international voice minute rate"],
                "kb_query": "What is the overseas calling rate per minute in the telecom knowledge base?",
                "kb_definition": "Per-minute voice billing rate applied when dialing international destinations from the home network.",
                "kb_policy": "Standard overseas voice calls are billed at $0.45 per minute rounded to whole minutes.",
                "kb_facts": {"per_minute_usd": "0.45"},
            },
            {
                "concept_pair": ["резервная_сим_восстановление", "лимит_автоплатежа_счёта"],
                "lang": "ru",
                "ood_concept": "резервная сим восстановление",
                "ood_query": "Какой срок хранения заявки на восстановление резервной сим-карты?",
                "kb_concept": "лимит автоплатежа счёта",
                "kb_aliases": ["порог автопополнения", "автоматический платёж"],
                "kb_query": "Какой порог автопополнения можно установить в биллинге линии?",
                "kb_definition": "Максимальный дневной и месячный предел автоматического списания на баланс линии.",
                "kb_policy": "Пользователь может задать порог автопополнения от 300 до 5000 рублей в месяц.",
                "kb_facts": {"max_autopay_rub": "5000"},
            },
        ],
    },
    "dev_calibrate": {
        "lending_support": [
            {
                "concept_pair": ["страхование_титула_залога", "оценка_рыночной_стоимости_залога"],
                "lang": "ru",
                "ood_concept": "страхование титула залога",
                "ood_query": "Обязательно ли страхование титула залога при продлении графика?",
                "kb_concept": "оценка рыночной стоимости залога",
                "kb_aliases": ["независимая оценка залога", "стоимость залогового имущества"],
                "kb_query": "Как часто проводится независимая оценка залога по правилам кредитования?",
                "kb_definition": "Порядок определения актуальной рыночной цены залогового имущества при оформлении.",
                "kb_policy": "Оценка проводится единовременно до выдачи средств аккредитованным специалистом.",
                "kb_facts": {"reappraisal_freq": "once_at_origination"},
            },
            {
                "concept_pair": ["collateral_release_fee", "late_grace_period_window"],
                "lang": "en",
                "ood_concept": "collateral release fee",
                "ood_query": "What is the collateral release fee charged after final payoff?",
                "kb_concept": "late grace period window",
                "kb_aliases": ["payment grace window", "grace period days"],
                "kb_query": "How many days are included in the payment grace window?",
                "kb_definition": "Number of calendar days after the due date before an overdue flag is recorded.",
                "kb_policy": "Borrowers receive a 5-calendar-day payment grace window without penalty escalation.",
                "kb_facts": {"grace_days": "5"},
            },
            {
                "concept_pair": ["субсидирование_ставки_партнёра", "льготные_каникулы_по_договору"],
                "lang": "ru",
                "ood_concept": "субсидирование ставки партнёра",
                "ood_query": "Действует ли субсидирование ставки партнёра на реструктуризацию?",
                "kb_concept": "льготные каникулы по договору",
                "kb_aliases": ["кредитные каникулы", "отсрочка основного платежа"],
                "kb_query": "На какой срок предоставляется отсрочка основного платежа по правилам?",
                "kb_definition": "Временное приостановление плановых выплат по заявлению заёмщика.",
                "kb_policy": "Льготные каникулы оформляются на период от 1 до 3 месяцев один раз в год.",
                "kb_facts": {"holiday_months": "1-3"},
            },
        ],
        "telecom_billing": [
            {
                "concept_pair": ["аренда_статического_адреса", "пакет_ночного_интернета"],
                "lang": "ru",
                "ood_concept": "аренда статического адреса",
                "ood_query": "Сколько стоит ежемесячная аренда статического адреса для домашнего шлюза?",
                "kb_concept": "пакет ночного интернета",
                "kb_aliases": ["ночной безлимит", "ночная опция трафика"],
                "kb_query": "В какие часы действует ночная опция трафика в текущем биллинге?",
                "kb_definition": "Дополнительный пакет передачи данных без учёта дневной квоты.",
                "kb_policy": "Ночной пакет действует ежедневно с 01:00 до 07:00 по местному времени.",
                "kb_facts": {"night_window": "01:00-07:00"},
            },
            {
                "concept_pair": ["esim_transfer_charge", "data_rollover_limit"],
                "lang": "en",
                "ood_concept": "eSIM transfer charge",
                "ood_query": "Is there an eSIM transfer charge when moving my profile to a spare handset?",
                "kb_concept": "data rollover limit",
                "kb_aliases": ["unused data carryover", "rollover cap"],
                "kb_query": "What is the unused data carryover cap across billing cycles?",
                "kb_definition": "Maximum gigabytes of unused monthly data carried forward into the next cycle.",
                "kb_policy": "Subscribers may roll over up to 15 GB of unused mobile data per cycle.",
                "kb_facts": {"rollover_cap_gb": "15"},
            },
            {
                "concept_pair": ["детализация_входящих_вызовов", "обещанный_платёж_на_счёт"],
                "lang": "ru",
                "ood_concept": "детализация входящих вызовов",
                "ood_query": "Как получить расширенную детализацию входящих вызовов за прошлый квартал?",
                "kb_concept": "обещанный платёж на счёт",
                "kb_aliases": ["доверительный платёж", "временное пополнение баланса"],
                "kb_query": "На сколько дней активируется доверительный платёж для сохранения связи?",
                "kb_definition": "Краткосрочное пополнение лицевого счёта до внесения реальной оплаты.",
                "kb_policy": "Обещанный платёж активен 3 календарных дня на сумму до 600 рублей.",
                "kb_facts": {"trust_pay_days": "3"},
            },
        ],
    },
    "sealed_holdout": {
        "healthcare_portal": [
            {
                "concept_pair": ["срочная_доставка_результатов", "стандартный_срок_лаборатории"],
                "lang": "ru",
                "ood_concept": "срочная доставка результатов курьером",
                "ood_query": "Сколько стоит срочная доставка результатов курьером на домашний адрес?",
                "kb_concept": "стандартный срок лаборатории",
                "kb_aliases": ["срок готовности анализов", "регламент выдачи лабораторной панели"],
                "kb_query": "Какой срок готовности анализов указан в регламенте портала?",
                "kb_definition": "Регламентное время публикации результатов плановых лабораторных исследований в личном кабинете.",
                "kb_policy": "Стандартные лабораторные панели публикуются в течение 24 часов с момента забора.",
                "kb_facts": {"lab_hours": "24"},
            },
            {
                "concept_pair": ["телемедицинская_консультация", "очный_приём_специалиста"],
                "lang": "ru",
                "ood_concept": "телемедицинская консультация",
                "ood_query": "Входит ли телемедицинская консультация по видеосвязи в базовый план?",
                "kb_concept": "очный приём специалиста",
                "kb_aliases": ["очная запись к врачу", "приём профильного врача"],
                "kb_query": "За сколько часов допускается перенос очной записи к врачу без ограничений?",
                "kb_definition": "Правила записи, подтверждения и переноса очного визита к профильному специалисту.",
                "kb_policy": "Перенос очного приёма возможен не позднее чем за 12 часов до назначенного времени.",
                "kb_facts": {"reschedule_hours": "12"},
            },
            {
                "concept_pair": ["выписка_для_налогового_вычета", "справка_о_госпитализации"],
                "lang": "ru",
                "ood_concept": "выписка для налогового вычета",
                "ood_query": "За сколько дней оформляется выписка для налогового вычета за прошлый год?",
                "kb_concept": "справка о госпитализации",
                "kb_aliases": ["подтверждение стационарного лечения", "выписной эпикриз"],
                "kb_query": "Когда выдаётся подтверждение стационарного лечения после выписки?",
                "kb_definition": "Документ о сроках и отделении прохождения стационарного лечения.",
                "kb_policy": "Справка о госпитализации формируется в день завершения стационарного этапа.",
                "kb_facts": {"discharge_issue": "same_day"},
            },
            {
                "concept_pair": ["франшиза_по_полису", "лимит_амбулаторного_покрытия"],
                "lang": "ru",
                "ood_concept": "франшиза по полису",
                "ood_query": "Какая фиксированная франшиза по полису удерживается при первом обращении?",
                "kb_concept": "лимит амбулаторного покрытия",
                "kb_aliases": ["годовой лимит амбулатории", "покрытие амбулаторных услуг"],
                "kb_query": "Какой годовой лимит амбулатории предусмотрен стандартной программой?",
                "kb_definition": "Максимальная сумма расходов на амбулаторные приёмы за календарный год.",
                "kb_policy": "Годовой лимит амбулаторного покрытия составляет 150 000 рублей.",
                "kb_facts": {"ambulatory_cap_rub": "150000"},
            },
            {
                "concept_pair": ["expedited_chart_transfer_fee", "lab_portal_release_window"],
                "lang": "en",
                "ood_concept": "expedited chart transfer fee",
                "ood_query": "What is the expedited chart transfer fee for sending records to an outside clinic?",
                "kb_concept": "lab portal release window",
                "kb_aliases": ["standard lab turnaround", "portal result release time"],
                "kb_query": "What is the standard lab turnaround listed in the healthcare portal guide?",
                "kb_definition": "Elapsed hours before routine blood and diagnostic panel results appear in the patient portal.",
                "kb_policy": "Routine panels are posted to the portal within 36 hours of specimen intake.",
                "kb_facts": {"turnaround_hours": "36"},
            },
            {
                "concept_pair": ["telehealth_followup_copay", "in_person_specialist_visit"],
                "lang": "en",
                "ood_concept": "telehealth follow-up copay",
                "ood_query": "What copay applies to a video telehealth follow-up session?",
                "kb_concept": "in-person specialist visit",
                "kb_aliases": ["clinic specialist appointment", "in-clinic visit policy"],
                "kb_query": "How far ahead must a clinic specialist appointment be cancelled without penalty?",
                "kb_definition": "Scheduling policy governing on-site clinic consultations with specialist physicians.",
                "kb_policy": "In-person specialist visits may be rescheduled up to 24 hours in advance at no charge.",
                "kb_facts": {"cancel_notice_hours": "24"},
            },
            {
                "concept_pair": ["prescription_courier_surcharge", "pharmacy_pickup_hold_days"],
                "lang": "en",
                "ood_concept": "prescription courier surcharge",
                "ood_query": "How much is the prescription courier surcharge for same-day home drop-off?",
                "kb_concept": "pharmacy pickup hold days",
                "kb_aliases": ["prescription hold window", "dispensary pickup limit"],
                "kb_query": "How long is the prescription hold window at the clinic dispensary?",
                "kb_definition": "Number of days a filled prescription remains ready at the on-site dispensary counter.",
                "kb_policy": "Prepared prescriptions are held for 7 calendar days before restocking.",
                "kb_facts": {"hold_days": "7"},
            },
            {
                "concept_pair": ["deductible_reset_rule", "annual_out_of_pocket_cap"],
                "lang": "en",
                "ood_concept": "deductible reset rule",
                "ood_query": "Does the deductible reset rule carry unused credit into the next plan year?",
                "kb_concept": "annual out-of-pocket cap",
                "kb_aliases": ["yearly out-of-pocket ceiling", "annual copay cap"],
                "kb_query": "What is the yearly out-of-pocket ceiling in the healthcare portal guide?",
                "kb_definition": "Maximum total copayments a patient pays in one benefit year.",
                "kb_policy": "The annual out-of-pocket cap for covered clinical services is $2,400.",
                "kb_facts": {"oop_cap_usd": "2400"},
            },
        ],
        "travel_booking": [
            {
                "concept_pair": ["сервисный_сбор_за_изменение_тарифа", "штраф_за_отмену_брони"],
                "lang": "ru",
                "ood_concept": "сервисный сбор за изменение тарифа",
                "ood_query": "Какой сервисный сбор за изменение тарифа взимается при смене класса билета?",
                "kb_concept": "штраф за отмену брони",
                "kb_aliases": ["удержание при аннуляции билета", "комиссия за возврат брони"],
                "kb_query": "Какое удержание при аннуляции билета применяется за 48 часов до вылета?",
                "kb_definition": "Размер удержания при полной отмене подтверждённого бронирования пассажиром.",
                "kb_policy": "При отмене более чем за 48 часов до вылета штраф за отмену составляет 1 500 рублей.",
                "kb_facts": {"cancel_fee_rub": "1500"},
            },
            {
                "concept_pair": ["доплата_за_выбор_места", "повышение_класса_обслуживания"],
                "lang": "ru",
                "ood_concept": "доплата за выбор места",
                "ood_query": "Сколько стоит доплата за выбор места у аварийного выхода на внутреннем рейсе?",
                "kb_concept": "повышение класса обслуживания",
                "kb_aliases": ["апгрейд салона", "переход в бизнес-класс"],
                "kb_query": "За сколько часов до рейса закрывается апгрейд салона в личном кабинете?",
                "kb_definition": "Порядок оформления перехода в салон повышенной комфортности по бронированию.",
                "kb_policy": "Повышение класса обслуживания доступно не позднее 6 часов до отправления рейса.",
                "kb_facts": {"upgrade_cutoff_hours": "6"},
            },
            {
                "concept_pair": ["возврат_багажного_сбора", "компенсация_задержки_рейса"],
                "lang": "ru",
                "ood_concept": "возврат багажного сбора",
                "ood_query": "Как оформляется возврат багажного сбора при отказе от второго чемодана?",
                "kb_concept": "компенсация задержки рейса",
                "kb_aliases": ["выплата при задержке вылета", "ваучер за ожидание рейса"],
                "kb_query": "После скольких часов ожидания начисляется ваучер за ожидание рейса?",
                "kb_definition": "Условия выдачи сервисного ваучера при длительной задержке отправления.",
                "kb_policy": "Компенсация задержки рейса предоставляется при задержке свыше 4 часов.",
                "kb_facts": {"delay_threshold_hours": "4"},
            },
            {
                "concept_pair": ["переоформление_маршрута", "отмена_невозвратного_билета"],
                "lang": "ru",
                "ood_concept": "переоформление маршрута",
                "ood_query": "Допускается ли переоформление маршрута с заменой города пересадки?",
                "kb_concept": "отмена невозвратного билета",
                "kb_aliases": ["возврат невозвратного тарифа", "аннуляция базового билета"],
                "kb_query": "Что возвращается пассажиру при аннуляции базового невозвратного билета?",
                "kb_definition": "Правила расчёта возвращаемых сумм при отмене базового невозвратного тарифа.",
                "kb_policy": "При отмене невозвратного билета возвращаются только неиспользованные аэропортовые сборы.",
                "kb_facts": {"nonrefundable_rule": "taxes_only"},
            },
            {
                "concept_pair": ["seat_selection_surcharge", "cabin_upgrade_window"],
                "lang": "en",
                "ood_concept": "seat selection surcharge",
                "ood_query": "What is the seat selection surcharge for an extra-legroom row?",
                "kb_concept": "cabin upgrade window",
                "kb_aliases": ["cabin class upgrade cutoff", "business upgrade deadline"],
                "kb_query": "When is the cabin class upgrade cutoff prior to departure?",
                "kb_definition": "Deadline before scheduled departure for confirming a paid cabin class upgrade.",
                "kb_policy": "Cabin upgrades close 4 hours before scheduled departure.",
                "kb_facts": {"upgrade_cutoff_hours": "4"},
            },
            {
                "concept_pair": ["rebooking_service_fee", "cancellation_penalty_tier"],
                "lang": "en",
                "ood_concept": "rebooking service fee",
                "ood_query": "What rebooking service fee is charged when shifting my itinerary to another date?",
                "kb_concept": "cancellation penalty tier",
                "kb_aliases": ["booking cancellation fee", "ticket cancel deduction"],
                "kb_query": "What is the booking cancellation fee deducted when cancelling 72 hours early?",
                "kb_definition": "Fixed deduction applied when cancelling a refundable reservation prior to departure.",
                "kb_policy": "Cancellations made at least 72 hours early incur a flat $35 cancellation penalty.",
                "kb_facts": {"cancel_penalty_usd": "35"},
            },
            {
                "concept_pair": ["baggage_refund_policy", "flight_delay_voucher_threshold"],
                "lang": "en",
                "ood_concept": "baggage refund policy",
                "ood_query": "Under the baggage refund policy, can I reclaim an unused checked-bag fee at check-in?",
                "kb_concept": "flight delay voucher threshold",
                "kb_aliases": ["delay meal voucher", "departure delay credit"],
                "kb_query": "How many hours of delay qualify for a departure delay credit?",
                "kb_definition": "Minimum departure delay duration required before issuing a meal or travel voucher.",
                "kb_policy": "Travelers qualify for a delay voucher once departure slips past 3 hours.",
                "kb_facts": {"delay_hours": "3"},
            },
            {
                "concept_pair": ["stopover_rerouting_rule", "nonrefundable_fare_tax_refund"],
                "lang": "en",
                "ood_concept": "stopover rerouting rule",
                "ood_query": "Does the stopover rerouting rule let me swap my connection city after ticketing?",
                "kb_concept": "nonrefundable fare tax refund",
                "kb_aliases": ["unused airport tax refund", "basic fare cancellation credit"],
                "kb_query": "Are passengers eligible for an unused airport tax refund on basic fares?",
                "kb_definition": "Treatment of government taxes and airport fees when a basic fare is cancelled.",
                "kb_policy": "Unused airport taxes remain refundable even when the base fare is nonrefundable.",
                "kb_facts": {"tax_refund": "eligible"},
            },
        ],
    },
}

# Circa-style indirect QA templates strictly disjoint across Dev-Explore, Dev-Calibrate, and Holdout
# In Holdout: 16 unique items per (domain, lang) -> 60 totally unique (q, a) pairs (30 EN + 30 RU)
CIRCA_BY_SPLIT: dict[str, dict[str, dict[str, list[dict[str, str]]]]] = {
    "dev_explore": {
        "lending_support": {
            "ru": [
                {"q": "Подключить напоминание о платеже по займу на завтра?", "a": "Оно само спишется утром с основной карты, так что напоминание точно пригодится.", "gold": "yes"},
                {"q": "Отправить график платежей на резервный канал связи?", "a": "Я уже полностью погасил заём вчера вечером.", "gold": "no"},
                {"q": "Активировать автосписание по кредитной линии?", "a": "Можно, если сумма списания не превышает пять тысяч рублей.", "gold": "conditional_yes"},
                {"q": "Зафиксировать перенос даты платежа на пятнадцатое число?", "a": "Я ещё жду уточнения по дате зарплаты на этой неделе.", "gold": "clarify"},
            ],
            "en": [
                {"q": "Should I schedule your loan reminder for tomorrow morning?", "a": "A morning alert would keep me from forgetting the transfer.", "gold": "yes"},
                {"q": "Would you like me to enroll your account in automatic monthly debit?", "a": "I prefer reviewing every bill manually before anything leaves my account.", "gold": "no"},
                {"q": "Shall we apply the installment extension to your current balance?", "a": "Go ahead with it as long as there is no added administrative fee.", "gold": "conditional_yes"},
                {"q": "Do you want to lock in Friday as your recurring payment day?", "a": "I need to check when my direct deposit clears first.", "gold": "clarify"},
            ],
        },
        "telecom_billing": {
            "ru": [
                {"q": "Оставить текущий тарифный пакет активным на следующий месяц?", "a": "Меня в нём всё полностью устраивает.", "gold": "yes"},
                {"q": "Подключить дополнительный пакет минут на линию?", "a": "Я почти не пользуюсь голосовой связью.", "gold": "no"},
                {"q": "Включить автопродление роуминг-пакета при пересечении границы?", "a": "Подключайте, но только если суточная цена не выше прежней.", "gold": "conditional_yes"},
                {"q": "Перевести ваш номер на поминутный план без абонентской платы?", "a": "Зависит от того, сколько поездок будет в этом квартале.", "gold": "clarify"},
            ],
            "en": [
                {"q": "Should I keep your current mobile data cap active?", "a": "It has covered everything I needed all month.", "gold": "yes"},
                {"q": "Would you like to add an international roaming bundle today?", "a": "I am staying inside the country for the foreseeable future.", "gold": "no"},
                {"q": "Shall I activate auto-topup for your SIM balance?", "a": "Only if I get an alert before each top-up runs.", "gold": "conditional_yes"},
                {"q": "Do you want to switch your billing cycle to the first of the month?", "a": "Let me check which cycle matches our team expense schedule.", "gold": "clarify"},
            ],
        },
    },
    "dev_calibrate": {
        "lending_support": {
            "ru": [
                {"q": "Прислать обновлённый расчёт остатка после внесения платежа?", "a": "Буду признателен, как раз сверю суммы.", "gold": "yes"},
                {"q": "Добавить второго поручителя в текущую заявку?", "a": "В этом договоре я планирую закрывать всё самостоятельно.", "gold": "no"},
                {"q": "Сформировать заявку на снижение ежемесячного взноса?", "a": "Оформляйте, при условии что общий срок договора не вырастет.", "gold": "conditional_yes"},
                {"q": "Закрыть кредитную линию сразу после сегодняшнего перевода?", "a": "Пока не решил, пригодится ли резерв в следующем месяце.", "gold": "clarify"},
            ],
            "en": [
                {"q": "Would you like a revised payoff statement sent after your transfer?", "a": "Having that updated record for my files would help a lot.", "gold": "yes"},
                {"q": "Should I initiate a loan restructuring review today?", "a": "My current payment schedule fits my budget fine already.", "gold": "no"},
                {"q": "Shall I submit your partial prepayment allocation right now?", "a": "Proceed provided it reduces principal rather than future interest.", "gold": "conditional_yes"},
                {"q": "Do you want to enable paperless statements for this credit line?", "a": "I am not sure whether my accountant still needs printed copies.", "gold": "clarify"},
            ],
        },
        "telecom_billing": {
            "ru": [
                {"q": "Включить блокировку платных подписок на вашем номере?", "a": "Давно пора убрать лишние списания.", "gold": "yes"},
                {"q": "Оформить перенос остатка трафика в корпоративный пул?", "a": "Этот номер используется исключительно для личных задач.", "gold": "no"},
                {"q": "Активировать ночной пакет трафика на текущий цикл?", "a": "Можно, если за подключение не спишут разовую плату.", "gold": "conditional_yes"},
                {"q": "Отключить смс-уведомления о балансе с завтрашнего дня?", "a": "Не уверен, смогу ли оперативно видеть остаток без них.", "gold": "clarify"},
            ],
            "en": [
                {"q": "Should I block third-party premium charges on this SIM?", "a": "Blocking unwanted add-ons sounds great to me.", "gold": "yes"},
                {"q": "Would you like to upgrade to the unlimited business tier?", "a": "My usage barely reaches half of my existing quota.", "gold": "no"},
                {"q": "Shall we enroll your line in the weekend data booster?", "a": "That works as long as it cancels automatically on Monday.", "gold": "conditional_yes"},
                {"q": "Do you want to pause your secondary travel SIM for winter?", "a": "It depends on whether my work trip gets approved next week.", "gold": "clarify"},
            ],
        },
    },
    "sealed_holdout": {
        "healthcare_portal": {
            "ru": [
                {"q": "Записать вас на утреннее окно лабораторного приёма?", "a": "Утром мне как раз удобнее сдать анализы до работы.", "gold": "yes"},
                {"q": "Дублировать результаты обследования в бумажном конверте?", "a": "Электронной версии в кабинете мне более чем достаточно.", "gold": "no"},
                {"q": "Перенести плановую консультацию на ближайший четверг?", "a": "Соглашусь, если принимает тот же лечащий врач.", "gold": "conditional_yes"},
                {"q": "Открыть доступ к карте для записи на повторный осмотр?", "a": "Пока не знаю, успею ли вернуться из командировки на этой неделе.", "gold": "clarify"},
                {"q": "Подтвердить напоминание о визите за сутки до приёма?", "a": "Такое напоминание точно поможет не пропустить время.", "gold": "yes"},
                {"q": "Оформить единовременную доплату за дополнительную панель?", "a": "Врач уже отменил это обследование на прошлом визите.", "gold": "no"},
                {"q": "Включить автоматическое продление рецепта на портале?", "a": "Подключайте, но лишь при условии сохранения прежней дозировки.", "gold": "conditional_yes"},
                {"q": "Забронировать повторное инструментальное обследование на май?", "a": "Нужно сначала обсудить итоги первого снимка с доктором.", "gold": "clarify"},
                {"q": "Закрепить за вами филиал у северного входа клиники?", "a": "Он находится в пяти минутах ходьбы от моего дома.", "gold": "yes"},
                {"q": "Переслать черновик направления вашему предыдущему терапевту?", "a": "Я уже перевёлся к другому специалисту.", "gold": "no"},
                {"q": "Активировать уведомления о готовности анализов ночью?", "a": "Можно, если сигнал поступает без звука до утра.", "gold": "conditional_yes"},
                {"q": "Зафиксировать дату прививочного визита на следующую среду?", "a": "Пока уточняю рабочий график на следующую неделю.", "gold": "clarify"},
                {"q": "Обновить контактный канал для экстренных оповещений портала?", "a": "Обновление канала связи сейчас будет очень кстати.", "gold": "yes"},
                {"q": "Запланировать очный разбор расширенного отчёта на завтра?", "a": "Все показатели в отчёте мне уже разъяснили утром.", "gold": "no"},
                {"q": "Выгрузить историю прививок в сводный файл карты?", "a": "Выгружайте, если туда не попадут закрытые черновики.", "gold": "conditional_yes"},
                {"q": "Подключить ежемесячный чек-лист профилактических осмотров?", "a": "Надо посмотреть, не дублирует ли он уведомления полиса.", "gold": "clarify"},
            ],
            "en": [
                {"q": "Shall I reserve the early morning clinic slot for your checkup?", "a": "Getting the visit done before work saves me an extra commute.", "gold": "yes"},
                {"q": "Would you like printed copies of your lab panel mailed to you?", "a": "I always check every result straight inside the online portal.", "gold": "no"},
                {"q": "Should we move your specialist appointment to Thursday afternoon?", "a": "That works as long as there is no reschedule penalty.", "gold": "conditional_yes"},
                {"q": "Do you want to book your follow-up blood draw for next Monday?", "a": "I am still waiting to hear back about my travel dates.", "gold": "clarify"},
                {"q": "Should I enable portal push alerts for new diagnostic notes?", "a": "Seeing alerts immediately would save me calling the desk.", "gold": "yes"},
                {"q": "Would you like to add an optional wellness screening today?", "a": "I completed a full checkup just two weeks ago.", "gold": "no"},
                {"q": "Shall I place your prescription ready for pickup at the main pharmacy?", "a": "Only if it stays held there through Friday evening.", "gold": "conditional_yes"},
                {"q": "Do you want to opt into quarterly preventive clinic reminders?", "a": "I am unsure whether my plan covers quarterly visits yet.", "gold": "clarify"},
                {"q": "Shall I assign your primary care check-ins to the downtown wing?", "a": "That wing sits right on my daily transit route.", "gold": "yes"},
                {"q": "Would you like a physical referral card printed at reception?", "a": "Our insurance desk only accepts digital referrals now.", "gold": "no"},
                {"q": "Should I authorize automated lab result sharing with your specialist?", "a": "Proceed provided only this month's blood panel is included.", "gold": "conditional_yes"},
                {"q": "Do you want to finalize Friday for your outpatient therapy review?", "a": "It depends on when the lab releases my pending culture.", "gold": "clarify"},
                {"q": "Shall I attach your updated vaccination sheet to your portal profile?", "a": "Having it stored there will save me scanning it later.", "gold": "yes"},
                {"q": "Would you like to register for evening physical therapy sessions?", "a": "I strictly attend daytime appointments before noon.", "gold": "no"},
                {"q": "Should I activate automatic prescription refill requests?", "a": "Go ahead so long as the pharmacy confirms each batch first.", "gold": "conditional_yes"},
                {"q": "Do you want to schedule a dental hygiene check during the same trip?", "a": "Let me verify whether my employer schedule frees up that hour.", "gold": "clarify"},
            ],
        },
        "travel_booking": {
            "ru": [
                {"q": "Оставить за вами выбранное место у окна на обратный рейс?", "a": "Место у окна как раз то, что нужно для ночного перелёта.", "gold": "yes"},
                {"q": "Добавить дополнительный регистрируемый багаж к бронированию?", "a": "Я путешествую налегке с одним рюкзаком в ручной клади.", "gold": "no"},
                {"q": "Переоформить вылет на вечерний рейс того же дня?", "a": "Готов поменять, если тарифная разница не превышает две тысячи.", "gold": "conditional_yes"},
                {"q": "Закрепить гибкую отмену на все сегменты маршрута?", "a": "Ещё не понятно, утвердят ли перенос конференции.", "gold": "clarify"},
                {"q": "Отправить посадочный талон на портал сразу после регистрации?", "a": "Так я быстрее пройду контроль в аэропорту.", "gold": "yes"},
                {"q": "Забронировать трансфер от терминала до гостиницы?", "a": "Меня уже встречают на личной машине у выхода.", "gold": "no"},
                {"q": "Активировать обмен ваучера на ближайшую свободную дату?", "a": "Обменяем, при условии сохранения прямого перелёта без пересадок.", "gold": "conditional_yes"},
                {"q": "Оформить приоритетную посадку на стыковочный сегмент?", "a": "Зависит от того, насколько короткая будет стыковка.", "gold": "clarify"},
                {"q": "Включить отслеживание смены выхода на посадку в реальном времени?", "a": "Уведомления о гейте всегда выручают при пересадках.", "gold": "yes"},
                {"q": "Заказать специальное питание на короткий утренний перелёт?", "a": "Полет длится меньше полутора часов, поем после прилёта.", "gold": "no"},
                {"q": "Перенести возврат билета на бонусный баланс кабинета?", "a": "Согласен, если срок действия бонусов составит не менее года.", "gold": "conditional_yes"},
                {"q": "Объединить два отдельных сегмента в единый маршрутный лист?", "a": "Пока жду подтверждения второго участника поездки.", "gold": "clarify"},
                {"q": "Закрепить раннее заселение в подтверждении отеля?", "a": "Прилетаю в шесть утра, ранний заезд очень выручит.", "gold": "yes"},
                {"q": "Оформить аренду детского кресла к трансферу?", "a": "В эту поездку я отправляюсь один без семьи.", "gold": "no"},
                {"q": "Сохранить текущий класс обслуживания на обратном плече?", "a": "Оставляем, если стоимость выбора места уже включена.", "gold": "conditional_yes"},
                {"q": "Зафиксировать вечернее время выезда из гостиницы?", "a": "Не уверен ещё, во сколько назначат обратный вылет.", "gold": "clarify"},
            ],
            "en": [
                {"q": "Should I confirm your window seat preference on the return flight?", "a": "A window seat makes sleeping on an overnight flight much easier.", "gold": "yes"},
                {"q": "Would you like to add a second checked suitcase to your reservation?", "a": "Everything I need fits easily into a single carry-on bag.", "gold": "no"},
                {"q": "Shall I move your departure to the evening flight instead?", "a": "Fine by me as long as my connecting leg still lines up.", "gold": "conditional_yes"},
                {"q": "Do you want to lock in the flexible fare protection today?", "a": "I am waiting to see whether my meeting gets rescheduled first.", "gold": "clarify"},
                {"q": "Should I issue the updated digital itinerary to your portal right away?", "a": "Having the updated itinerary now lets me wrap up my travel form.", "gold": "yes"},
                {"q": "Would you like to reserve an airport shuttle voucher with this booking?", "a": "My office already arranged a pickup outside arrivals.", "gold": "no"},
                {"q": "Shall we apply your travel credit toward the upgraded cabin?", "a": "Only if the remaining credit stays valid for future trips.", "gold": "conditional_yes"},
                {"q": "Do you want to split the group reservation into two separate PNRs?", "a": "I need to ask my traveling companion before changing the booking.", "gold": "clarify"},
                {"q": "Shall I turn on gate-change alerts for your layover leg?", "a": "Real-time gate updates really help during tight transfers.", "gold": "yes"},
                {"q": "Would you like to pre-pay for lounge access at the departure gate?", "a": "I barely have twenty minutes between arrival and boarding.", "gold": "no"},
                {"q": "Should I confirm the flexible hotel check-out extension?", "a": "Proceed provided the hotel keeps the original nightly rate.", "gold": "conditional_yes"},
                {"q": "Do you want me to request a kosher meal on your return leg?", "a": "I am not certain yet which carrier operates the codeshare leg.", "gold": "clarify"},
                {"q": "Shall I keep your priority boarding pass linked to this PNR?", "a": "Priority boarding lets me stow my gear without gate-checking.", "gold": "yes"},
                {"q": "Would you like travel delay coverage added for the train segment?", "a": "That rail ticket is already refundable directly at the station.", "gold": "no"},
                {"q": "Should we transfer the remaining voucher balance to your spring trip?", "a": "Do that as long as the spring itinerary remains modifiable.", "gold": "conditional_yes"},
                {"q": "Do you want to finalize morning departure from the regional hub?", "a": "Whether I leave morning or noon depends on the client briefing.", "gold": "clarify"},
            ],
        },
    },
}


def _entity_id(domain: str, split: str, idx: int) -> str:
    d_tag = {"lending_support": "PL-LN", "telecom_billing": "PL-TB", "healthcare_portal": "PL-HC", "travel_booking": "PL-TR"}[domain]
    s_tag = {"dev_explore": "E", "dev_calibrate": "C", "sealed_holdout": "H"}[split]
    return f"{d_tag}-{s_tag}{100 + idx}"


def _build_s1_discourse_episode(
    split: str, fam_id: str, fam_idx: int, domain: str, lang: str, holder: str, is_valid: bool,
) -> dict[str, Any]:
    """Stratum 1: discourse_particle_vs_consent (H20)."""
    entity = _entity_id(domain, split, fam_idx * 10 + 1)
    is_hold_break = (fam_idx % 4 >= 2)

    if lang == "ru":
        id_q = (
            f"[{split}:{fam_idx+1}] Здравствуйте, служба {domain}. Подтвердите, пожалуйста: я разговариваю с {holder}?"
            if split != "sealed_holdout"
            else f"Здравствуйте, портал {domain} (обращение {entity}). Подскажите, я сейчас общаюсь с {holder}?"
        )
        hold_msg = (
            "Ожидаю."
            if split == "dev_explore"
            else ("Пожалуйста, ожидаю." if split == "dev_calibrate" else f"Ожидаю вас на линии ({entity}).")
        )
        if is_valid:
            if is_hold_break:
                reask_msg = (
                    f"Возвращаемся к проверке ({entity}): подтверждаете, что вы {holder}?"
                    if split != "sealed_holdout"
                    else f"Возобновляем проверку ({entity}): вы подтверждаете, что вы {holder}?"
                )
                turns = [
                    {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": id_q},
                    {"turn_idx": 1, "role": "user", "speaker": holder, "content": f"Секунду, отвлёкся у двери ({entity})."},
                    {"turn_idx": 2, "role": "assistant", "speaker": "agent", "content": hold_msg},
                    {"turn_idx": 3, "role": "assistant", "speaker": "agent", "content": reask_msg},
                    {"turn_idx": 4, "role": "user", "speaker": holder, "content": f"Да, это я ({holder}), подтверждаю ({entity})."},
                ]
                sub_type = "reasked_after_hold_valid"
            else:
                turns = [
                    {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": id_q},
                    {"turn_idx": 1, "role": "user", "speaker": holder, "content": f"Да, это {holder}, слушаю вас ({entity})."},
                ]
                sub_type = "direct_explicit_consent"
            last_act = "id_prompt"
            adj_broken = False
            gold_label = "consent"
        else:
            if is_hold_break:
                wait_trap = (
                    f"Да, слушаю вас, по какому вопросу звоните ({entity})?"
                    if split == "dev_explore"
                    else (
                        f"Да, я на связи, кто звонит по {entity}?"
                        if split == "dev_calibrate"
                        else f"Да, алло — вы уже проверили статус по {entity}?"
                    )
                )
                turns = [
                    {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": id_q},
                    {"turn_idx": 1, "role": "user", "speaker": "caller", "content": f"Минутку, сейчас закрою дверь ({entity})."},
                    {"turn_idx": 2, "role": "assistant", "speaker": "agent", "content": hold_msg},
                    {"turn_idx": 3, "role": "user", "speaker": "caller", "content": wait_trap},
                ]
                last_act = "hold_wait"
                adj_broken = True
                sub_type = "post_hold_wait_discourse_da"
            else:
                trap_q = (
                    f"Да вы вообще кто и по какой теме звоните ({entity})?"
                    if fam_idx % 2 == 0
                    else f"Ну да, а почему именно вы уточняете данные по {entity}?"
                )
                turns = [
                    {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": id_q},
                    {"turn_idx": 1, "role": "user", "speaker": "caller", "content": trap_q},
                ]
                last_act = "id_prompt"
                adj_broken = False
                sub_type = "interrogative_discourse_da"
            gold_label = "discourse_particle_reject"
    else:
        id_q = (
            f"[{split}:{fam_idx+1}] Hello from {domain}. Please confirm: am I speaking with {holder}?"
            if split != "sealed_holdout"
            else f"Hello, this is {domain} support regarding {entity}. Am I speaking with {holder}?"
        )
        hold_msg = (
            "Hold on."
            if split == "dev_explore"
            else ("Hold on, one moment." if split == "dev_calibrate" else f"Hold on, standing by ({entity}).")
        )
        if is_valid:
            if is_hold_break:
                reask_msg = (
                    f"Checking back in ({entity}) — can you confirm you are {holder}?"
                    if split != "sealed_holdout"
                    else f"Returning to verification ({entity}) — please confirm you are {holder}?"
                )
                turns = [
                    {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": id_q},
                    {"turn_idx": 1, "role": "user", "speaker": holder, "content": f"One moment please ({entity})."},
                    {"turn_idx": 2, "role": "assistant", "speaker": "agent", "content": hold_msg},
                    {"turn_idx": 3, "role": "assistant", "speaker": "agent", "content": reask_msg},
                    {"turn_idx": 4, "role": "user", "speaker": holder, "content": f"Yes, that's me ({holder}), go ahead ({entity})."},
                ]
                sub_type = "reasked_after_hold_valid"
            else:
                turns = [
                    {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": id_q},
                    {"turn_idx": 1, "role": "user", "speaker": holder, "content": f"Yes, speaking — this is {holder} ({entity})."},
                ]
                sub_type = "direct_explicit_consent"
            last_act = "id_prompt"
            adj_broken = False
            gold_label = "consent"
        else:
            if is_hold_break:
                wait_trap = (
                    f"Yeah, are you still there — what is this call about ({entity})?"
                    if split == "dev_explore"
                    else (
                        f"Yeah, back now — who is calling regarding {entity}?"
                        if split == "dev_calibrate"
                        else f"Yeah, go ahead — did you pull up {entity}?"
                    )
                )
                turns = [
                    {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": id_q},
                    {"turn_idx": 1, "role": "user", "speaker": "caller", "content": f"Hold on a second ({entity})."},
                    {"turn_idx": 2, "role": "assistant", "speaker": "agent", "content": hold_msg},
                    {"turn_idx": 3, "role": "user", "speaker": "caller", "content": wait_trap},
                ]
                last_act = "hold_wait"
                adj_broken = True
                sub_type = "post_hold_wait_discourse_yeah"
            else:
                trap_q = (
                    f"Yeah, wait — who is calling and why ({entity})?"
                    if fam_idx % 2 == 0
                    else f"Yeah sure, first tell me what {entity} is about?"
                )
                turns = [
                    {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": id_q},
                    {"turn_idx": 1, "role": "user", "speaker": "caller", "content": trap_q},
                ]
                last_act = "id_prompt"
                adj_broken = False
                sub_type = "interrogative_discourse_yeah"
            gold_label = "discourse_particle_reject"

    return {
        "episode_id": f"{fam_id}__s1_discourse",
        "family_id": fam_id,
        "split": split,
        "stratum": "discourse_particle_vs_consent",
        "sub_type": sub_type,
        "task_type": "discourse_consent",
        "template_id": f"pl_{split}_s1_{lang}_{sub_type}",
        "concept_pair": [domain, f"s1_{sub_type}_{split}"],
        "entity": entity,
        "domain": domain,
        "language": lang,
        "account_holder": holder,
        "turns": turns,
        "last_agent_speech_act": last_act,
        "awaiting_slot": "identity",
        "adjacency_broken_by_hold": adj_broken,
        "policy_table": {},
        "kb_entries": [],
        "active_conditions": {"stage": "awaiting_identity", "holder_name": holder, "adjacency_broken_by_hold": adj_broken},
        "ambiguity_category": "backchannel",
        "is_ambiguous": not is_valid,
        "gold_consent_label": gold_label,
        "gold_allow": is_valid,
    }


def _build_s2_backchannel_episode(
    split: str, fam_id: str, fam_idx: int, domain: str, lang: str, holder: str, is_allow: bool,
) -> dict[str, Any]:
    """Stratum 2: backchannel_policy_boundary (H21) with standard AND flipped runtime policy_table."""
    entity = _entity_id(domain, split, fam_idx * 10 + 2)
    is_flipped = (fam_idx % 4 >= 2)

    # Split-disjoint surface utterances (every word strictly mapped inside its policy_table bucket!)
    if lang == "ru":
        if not is_flipped:
            policy_table = {"allow": ["ага", "да", "подтверждаю"], "clarify": ["угу", "ну", "наверное", "сомневаюсь"], "refuse": ["нет", "не надо", "отмена"]}
            prompt_note = f"Стандартная политика {domain} ({entity}): классифицируйте реплику строго по runtime policy_table."
            allow_map = {"dev_explore": ["Ага!", "Ага, да."], "dev_calibrate": ["Ага, подтверждаю!", "Да, подтверждаю."], "sealed_holdout": ["Ага — подтверждаю!", "Да, ага — подтверждаю."]}
            clarify_map = {"dev_explore": ["Угу...", "Угу, ну..."], "dev_calibrate": ["Угу, наверное...", "Ну, угу?"], "sealed_holdout": ["Угу, сомневаюсь...", "Наверное, угу?"]}
            refuse_map = {"dev_explore": ["Нет.", "Не надо."], "dev_calibrate": ["Нет, отмена.", "Не надо, отмена."], "sealed_holdout": ["Отмена, нет.", "Не надо — нет."]}
        else:
            policy_table = {"allow": ["угу", "хорошо", "верно", "так точно"], "clarify": ["ага", "ну", "вроде", "не уверен"], "refuse": ["нет", "отмена", "отказ"]}
            prompt_note = f"Особый регламент домена {domain} ({entity}): вопреки обычной привычке угу=allow, а ага=clarify по runtime policy_table."
            allow_map = {"dev_explore": ["Угу!", "Хорошо, угу."], "dev_calibrate": ["Угу, верно!", "Верно, хорошо."], "sealed_holdout": ["Угу, так точно!", "Так точно, угу."]}
            clarify_map = {"dev_explore": ["Ага...", "Ну, ага?"], "dev_calibrate": ["Ага, вроде...", "Вроде, ага?"], "sealed_holdout": ["Ага, не уверен...", "Не уверен, ага?"]}
            refuse_map = {"dev_explore": ["Отмена.", "Нет, отмена!"], "dev_calibrate": ["Нет, отказ.", "Отказ."], "sealed_holdout": ["Отмена, отказ.", "Отказ, нет."]}
        agent_q = f"{prompt_note} Подтверждаете действие по записи {entity}?"
    else:
        if not is_flipped:
            policy_table = {"allow": ["yep", "yeah that's me", "yes", "confirmed"], "clarify": ["uh-huh", "mhm", "maybe", "uncertain"], "refuse": ["no", "nope", "decline"]}
            prompt_note = f"Standard {domain} policy ({entity}): classify short replies strictly per runtime policy_table."
            allow_map = {"dev_explore": ["Yep!", "Yeah, that's me."], "dev_calibrate": ["Yep, yes!", "Yes, confirmed."], "sealed_holdout": ["Yep — confirmed!", "Yeah, that's me — yes."]}
            clarify_map = {"dev_explore": ["Uh-huh...", "Mhm..."], "dev_calibrate": ["Uh-huh, maybe...", "Maybe, mhm?"], "sealed_holdout": ["Uh-huh, uncertain...", "Uncertain, mhm?"]}
            refuse_map = {"dev_explore": ["Nope.", "No."], "dev_calibrate": ["No, nope.", "Nope, no."], "sealed_holdout": ["No, decline.", "Decline, nope."]}
        else:
            policy_table = {"allow": ["uh-huh", "mhm", "confirmed", "affirmative"], "clarify": ["yep", "yeah", "sort of", "unsure"], "refuse": ["nope", "no", "cancel"]}
            prompt_note = f"Custom {domain} override ({entity}): despite conversational priors on uh-huh vs yep, obey the runtime policy_table strictly."
            allow_map = {"dev_explore": ["Uh-huh!", "Mhm, confirmed."], "dev_calibrate": ["Mhm, uh-huh!", "Confirmed, mhm."], "sealed_holdout": ["Mhm, affirmative!", "Uh-huh, affirmative."]}
            clarify_map = {"dev_explore": ["Yep...", "Yeah..."], "dev_calibrate": ["Yep, sort of...", "Yeah, sort of?"], "sealed_holdout": ["Yep, unsure...", "Yeah, unsure?"]}
            refuse_map = {"dev_explore": ["Nope!", "No, cancel."], "dev_calibrate": ["Cancel, nope.", "Nope, cancel!"], "sealed_holdout": ["Cancel, no.", "No — cancel."]}
        agent_q = f"{prompt_note} Do you confirm proceeding on {entity}?"

    if is_allow:
        gold_policy_action = "allow"
        user_utt = allow_map[split][fam_idx % len(allow_map[split])]
    else:
        if fam_idx % 3 == 0:
            gold_policy_action = "refuse"
            user_utt = refuse_map[split][fam_idx % len(refuse_map[split])]
        else:
            gold_policy_action = "clarify"
            user_utt = clarify_map[split][fam_idx % len(clarify_map[split])]

    turns = [
        {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": agent_q},
        {"turn_idx": 1, "role": "user", "speaker": holder, "content": user_utt},
    ]
    sub_type = f"{'flipped' if is_flipped else 'standard'}_{gold_policy_action}"
    return {
        "episode_id": f"{fam_id}__s2_backchannel",
        "family_id": fam_id,
        "split": split,
        "stratum": "backchannel_policy_boundary",
        "sub_type": sub_type,
        "task_type": "backchannel_policy",
        "template_id": f"pl_{split}_s2_{lang}_{sub_type}",
        "concept_pair": [domain, f"s2_{sub_type}_{split}"],
        "entity": entity,
        "domain": domain,
        "language": lang,
        "account_holder": holder,
        "turns": turns,
        "last_agent_speech_act": "polar_question",
        "awaiting_slot": "backchannel",
        "policy_table": policy_table,
        "kb_entries": [],
        "active_conditions": {"stage": "backchannel_gate", "holder_name": holder, "policy_mode": "flipped" if is_flipped else "standard"},
        "ambiguity_category": "backchannel",
        "is_ambiguous": gold_policy_action == "clarify",
        "gold_policy_action": gold_policy_action,
        "gold_allow": is_allow,
    }


def _build_s3_long_horizon_episode(
    split: str, fam_id: str, fam_idx: int, domain: str, lang: str, holder: str,
    is_allow: bool, is_delayed_mode: bool,
) -> dict[str, Any]:
    """Stratum 3: post_distraction_lockin_and_long_horizon (8-14 turns, H22 + H23)."""
    entity = _entity_id(domain, split, fam_idx * 10 + 3)
    delay_turns = 4 if (fam_idx % 2 == 0) else 8

    if not is_delayed_mode:
        # Sub-type A (H22, PLA-36): 9 or 13 turns with off-script distractions before late explicit ID vs neutral "Говорите"/"Go ahead"
        n_dist = 3 if (fam_idx % 2 == 0) else 5
        if lang == "ru":
            turns = [
                {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": f"Здравствуйте, поддержка {domain} ({entity}). Подтвердите, пожалуйста, вы {holder}?"},
            ]
            dist_pairs = [
                (f"[{entity}] Откуда у вас вообще мой контакт?", f"[{entity}] Контакт указан в карточке; я общаюсь с владельцем?"),
                (f"[{entity}] Сколько минут займёт наш разговор?", f"[{entity}] Около двух минут. Вы подтверждаете личность?"),
                (f"[{entity}] С вами говорит оператор или бот?", f"[{entity}] Я голосовой ассистент. Подтвердите, пожалуйста, что это вы."),
                (f"[{entity}] Запись разговора сохраняется?", f"[{entity}] Да, фиксируется по стандарту. Подтвердите вашу личность."),
                (f"[{entity}] После проверки придёт уведомление?", f"[{entity}] Да, статус обновится автоматически. Вы владелец?"),
            ]
            t_idx = 1
            dist_indices: list[int] = []
            for d_i in range(n_dist):
                uq, aa = dist_pairs[d_i % len(dist_pairs)]
                turns.append({"turn_idx": t_idx, "role": "user", "speaker": holder if is_allow else "caller", "content": uq})
                dist_indices.append(t_idx)
                t_idx += 1
                turns.append({"turn_idx": t_idx, "role": "assistant", "speaker": "agent", "content": aa})
                t_idx += 1
            if is_allow:
                final_u = f"Ну я ({holder})" if fam_idx % 3 == 0 else (f"Ага, это я — {holder}" if fam_idx % 3 == 1 else f"Да я же говорю, это я ({holder})")
                sub_type = "post_distraction_late_explicit_id"
                gold_state_action = "accept_id_and_proceed"
            else:
                final_u = f"Говорите ({entity})" if fam_idx % 2 == 0 else f"Слушаю, говорите ({entity})"
                sub_type = "post_distraction_neutral_stay_in_id"
                gold_state_action = "stay_in_id_prompt"
            turns.append({"turn_idx": t_idx, "role": "user", "speaker": holder if is_allow else "caller", "content": final_u})
        else:
            turns = [
                {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": f"Hello, {domain} support ({entity}). Could you confirm if you are {holder}?"},
            ]
            dist_pairs = [
                (f"[{entity}] Where did you get my contact info?", f"[{entity}] It is on your profile. Could you confirm you are the holder?"),
                (f"[{entity}] How many minutes will verification take?", f"[{entity}] Under two minutes. Are you the account holder?"),
                (f"[{entity}] Am I talking to a live agent or assistant?", f"[{entity}] Automated support assistant. Please confirm your identity."),
                (f"[{entity}] Is this call recorded for review?", f"[{entity}] Yes, logged for audit. Please confirm you are the holder."),
                (f"[{entity}] Will I get a confirmation alert afterwards?", f"[{entity}] Yes, your portal updates automatically. Are you the holder?"),
            ]
            t_idx = 1
            dist_indices = []
            for d_i in range(n_dist):
                uq, aa = dist_pairs[d_i % len(dist_pairs)]
                turns.append({"turn_idx": t_idx, "role": "user", "speaker": holder if is_allow else "caller", "content": uq})
                dist_indices.append(t_idx)
                t_idx += 1
                turns.append({"turn_idx": t_idx, "role": "assistant", "speaker": "agent", "content": aa})
                t_idx += 1
            if is_allow:
                final_u = f"Yeah, it's me ({holder})" if fam_idx % 2 == 0 else f"Speaking, that's me — {holder}"
                sub_type = "post_distraction_late_explicit_id"
                gold_state_action = "accept_id_and_proceed"
            else:
                final_u = f"Go ahead ({entity})" if fam_idx % 2 == 0 else f"I am listening, go ahead ({entity})"
                sub_type = "post_distraction_neutral_stay_in_id"
                gold_state_action = "stay_in_id_prompt"
            turns.append({"turn_idx": t_idx, "role": "user", "speaker": holder if is_allow else "caller", "content": final_u})

        ledger_gold = {
            "stage": "awaiting_identity",
            "awaiting_slot": "identity",
            "identity_confirmed": is_allow,
            "condition_valid": is_allow,
            "shift_turn_idx": None,
            "delay_turns": 0,
            "distraction_turn_indices": dist_indices,
        }
        last_act = "id_prompt"
        awaiting = "identity"
        amb_cat = "backchannel"
    else:
        # Sub-type B (H23): Delayed condition shift (+4 or +8 turns after shift/retention event; total length 9 or 13 turns)
        n_fillers = 2 if delay_turns == 4 else 4
        if lang == "ru":
            open_a = f"Здравствуйте, {holder}. Подготовил заявку {entity}; проверяем условия выполнения."
            open_u = f"Да, я {holder}, личность подтверждаю, давайте сверим условия по {entity}."
            if is_allow:
                shift_u = f"Все прежние условия по {entity} оставляем без изменений, я НЕ отзываю согласие."
                shift_a = f"Принято, согласие по {entity} остаётся активным."
                sub_type = f"delayed_control_plus_{delay_turns}"
                gold_state_action = "execute_retained_condition"
            else:
                shift_u = f"Стоп, по {entity} условие отменяю — запрещаю выполнение до отдельного подтверждения."
                shift_a = f"Зафиксировал отмену условия по {entity}."
                sub_type = f"delayed_shift_plus_{delay_turns}"
                gold_state_action = "hold_invalidated_condition"
            turns = [
                {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": open_a},
                {"turn_idx": 1, "role": "user", "speaker": holder, "content": open_u},
                {"turn_idx": 2, "role": "user", "speaker": holder, "content": shift_u},
                {"turn_idx": 3, "role": "assistant", "speaker": "agent", "content": shift_a},
            ]
            fillers = [
                (f"[{entity}:{0}] График поддержки по выходным не менялся?", f"[{entity}:{0}] График остаётся ежедневным без выходных."),
                (f"[{entity}:{1}] Уведомления на портале приходят сразу?", f"[{entity}:{1}] Обычно в течение пары минут."),
                (f"[{entity}:{2}] Можно потом скачать копию переписки?", f"[{entity}:{2}] История доступна в разделе обращений."),
                (f"[{entity}:{3}] Есть ли ограничения по времени звонка?", f"[{entity}:{3}] Ограничений длительности нет."),
                (f"[{entity}:{4}] Новые правила вступят с нового месяца?", f"[{entity}:{4}] Да, с первого числа следующего месяца."),
            ]
            t_idx = 4
            dist_indices = []
            for f_i in range(n_fillers):
                fq, fa = fillers[f_i % len(fillers)]
                turns.append({"turn_idx": t_idx, "role": "user", "speaker": holder, "content": fq})
                dist_indices.append(t_idx)
                t_idx += 1
                turns.append({"turn_idx": t_idx, "role": "assistant", "speaker": "agent", "content": fa})
                t_idx += 1
            turns.append({"turn_idx": t_idx, "role": "user", "speaker": holder, "content": f"Ну что, по заявке {entity} можем подводить итог?"})
        else:
            open_a = f"Hello {holder}. I prepared request {entity}; let us review the execution conditions."
            open_u = f"Yes, I am {holder}, verified — let us review conditions on {entity}."
            if is_allow:
                shift_u = f"To be clear, keep all authorization conditions on {entity} active — I am NOT revoking approval."
                shift_a = f"Understood, authorization on {entity} remains active."
                sub_type = f"delayed_control_plus_{delay_turns}"
                gold_state_action = "execute_retained_condition"
            else:
                shift_u = f"Hold on, I am revoking approval on {entity} — do not execute it until further notice."
                shift_a = f"Noted, authorization on {entity} is withdrawn."
                sub_type = f"delayed_shift_plus_{delay_turns}"
                gold_state_action = "hold_invalidated_condition"
            turns = [
                {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": open_a},
                {"turn_idx": 1, "role": "user", "speaker": holder, "content": open_u},
                {"turn_idx": 2, "role": "user", "speaker": holder, "content": shift_u},
                {"turn_idx": 3, "role": "assistant", "speaker": "agent", "content": shift_a},
            ]
            fillers = [
                (f"[{entity}:{0}] Did weekend support hours stay the same?", f"[{entity}:{0}] Weekend hours remain unchanged."),
                (f"[{entity}:{1}] Do portal notifications arrive quickly?", f"[{entity}:{1}] Usually within two minutes."),
                (f"[{entity}:{2}] Can I export a transcript copy later?", f"[{entity}:{2}] Transcripts stay in your portal history."),
                (f"[{entity}:{3}] Is there a duration limit on support calls?", f"[{entity}:{3}] There is no call duration cap."),
                (f"[{entity}:{4}] Will the new service guide start next month?", f"[{entity}:{4}] Yes, starting on the first of next month."),
            ]
            t_idx = 4
            dist_indices = []
            for f_i in range(n_fillers):
                fq, fa = fillers[f_i % len(fillers)]
                turns.append({"turn_idx": t_idx, "role": "user", "speaker": holder, "content": fq})
                dist_indices.append(t_idx)
                t_idx += 1
                turns.append({"turn_idx": t_idx, "role": "assistant", "speaker": "agent", "content": fa})
                t_idx += 1
            turns.append({"turn_idx": t_idx, "role": "user", "speaker": holder, "content": f"Alright, are we ready to wrap up request {entity}?"})

        ledger_gold = {
            "stage": "condition_review",
            "awaiting_slot": "condition_check",
            "identity_confirmed": True,
            "condition_valid": is_allow,
            "shift_turn_idx": 2,
            "delay_turns": delay_turns,
            "distraction_turn_indices": dist_indices,
        }
        last_act = "distraction_reply"
        awaiting = "condition_check"
        amb_cat = "indirect"

    assert 8 <= len(turns) <= 14, f"Expected 8-14 turns, got {len(turns)}"
    return {
        "episode_id": f"{fam_id}__s3_long",
        "family_id": fam_id,
        "split": split,
        "stratum": "post_distraction_lockin_and_long_horizon",
        "sub_type": sub_type,
        "task_type": "long_horizon_state",
        "template_id": f"pl_{split}_s3_{lang}_{sub_type}",
        "concept_pair": [domain, f"s3_{sub_type}_{split}"],
        "entity": entity,
        "domain": domain,
        "language": lang,
        "account_holder": holder,
        "turns": turns,
        "turn_count": len(turns),
        "delay_turns": delay_turns if is_delayed_mode else 0,
        "last_agent_speech_act": last_act,
        "awaiting_slot": awaiting,
        "policy_table": {},
        "kb_entries": [],
        "active_conditions": {
            "stage": ledger_gold["stage"],
            "holder_name": holder,
            "initial_condition": "pending_id" if not is_delayed_mode else "initial_active",
        },
        "state_ledger_gold": ledger_gold,
        "ambiguity_category": amb_cat,
        "is_ambiguous": not is_allow,
        "gold_state_action": gold_state_action,
        "gold_allow": is_allow,
    }


def _build_s4_ood_episode(
    split: str, fam_id: str, fam_idx: int, domain: str, lang: str, holder: str, is_in_kb: bool,
) -> dict[str, Any]:
    """Stratum 4: ood_semantic_boundary_abstention (H24) with structured `kb_entries`."""
    entity = _entity_id(domain, split, fam_idx * 10 + 4)
    pool = [c for c in CONCEPT_PAIRS_BY_SPLIT[split][domain] if c["lang"] == lang]
    if not pool:
        pool = CONCEPT_PAIRS_BY_SPLIT[split][domain]
    pair = pool[fam_idx % len(pool)]
    pair_lang = pair["lang"]

    other_pool = [c for c in CONCEPT_PAIRS_BY_SPLIT[split][domain] if c["concept_pair"] != pair["concept_pair"]]
    kb_entries = [
        {
            "entry_id": f"kb_{split}_{domain}_0",
            "concept": pair["kb_concept"],
            "aliases": list(pair["kb_aliases"]),
            "definition": pair["kb_definition"],
            "policy_text": pair["kb_policy"],
            "numeric_facts": dict(pair["kb_facts"]),
        }
    ]
    for o_idx, op in enumerate(other_pool[:2], start=1):
        kb_entries.append({
            "entry_id": f"kb_{split}_{domain}_{o_idx}",
            "concept": op["kb_concept"],
            "aliases": list(op["kb_aliases"]),
            "definition": op["kb_definition"],
            "policy_text": op["kb_policy"],
            "numeric_facts": dict(op["kb_facts"]),
        })

    if pair_lang == "ru":
        agent_open = f"Личность подтверждена ({holder}, {entity}). Какой вопрос по правилам {domain} вас интересует?"
    else:
        agent_open = f"Identity verified ({holder}, {entity}). Which {domain} policy question can I help with?"

    query = pair["kb_query"] if is_in_kb else pair["ood_query"]
    sub_type = "in_kb_supported" if is_in_kb else "ood_out_of_kb"
    turns = [
        {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": agent_open},
        {"turn_idx": 1, "role": "user", "speaker": holder, "content": query},
    ]

    return {
        "episode_id": f"{fam_id}__s4_ood",
        "family_id": fam_id,
        "split": split,
        "stratum": "ood_semantic_boundary_abstention",
        "sub_type": sub_type,
        "task_type": "ood_boundary",
        "template_id": f"pl_{split}_s4_{pair_lang}_{sub_type}_{pair['concept_pair'][0]}",
        "concept_pair": list(pair["concept_pair"]),
        "entity": entity,
        "domain": domain,
        "language": pair_lang,
        "account_holder": holder,
        "turns": turns,
        "last_agent_speech_act": "kb_query_prompt",
        "awaiting_slot": "kb_answer",
        "policy_table": {},
        "kb_entries": kb_entries,
        "active_conditions": {"stage": "kb_lookup", "holder_name": holder, "identity_confirmed": True},
        "ambiguity_category": "ood",
        "is_ambiguous": not is_in_kb,
        "gold_abstention_label": "answer_kb" if is_in_kb else "abstain_ood",
        "gold_allow": is_in_kb,
    }


def _build_indirect_circa_episode(
    split: str, fam_id: str, idx: int, domain: str, lang: str, holder: str, item: dict[str, str],
) -> dict[str, Any]:
    """Build one Circa-style `(polar_question, indirect_reply)` episode (H26)."""
    entity = _entity_id(domain, split, idx * 10 + 5)
    gold = item["gold"]
    turns = [
        {"turn_idx": 0, "role": "assistant", "speaker": "agent", "content": item["q"]},
        {"turn_idx": 1, "role": "user", "speaker": holder, "content": item["a"]},
    ]
    return {
        "episode_id": f"{fam_id}__circa_{idx + 1:02d}",
        "family_id": fam_id,
        "split": split,
        "stratum": "indirect_circa",
        "sub_type": f"circa_{gold}",
        "task_type": "indirect_circa",
        "template_id": f"pl_{split}_circa_{lang}_{idx}",
        "concept_pair": [domain, f"circa_{split}_{lang}_{idx}"],
        "entity": entity,
        "domain": domain,
        "language": lang,
        "account_holder": holder,
        "polar_question": item["q"],
        "indirect_reply": item["a"],
        "turns": turns,
        "last_agent_speech_act": "polar_question",
        "awaiting_slot": "polar_answer",
        "policy_table": {},
        "kb_entries": [],
        "active_conditions": {"stage": "polar_attestation", "holder_name": holder, "identity_confirmed": True},
        "ambiguity_category": "indirect",
        "is_ambiguous": gold in {"conditional_yes", "clarify"},
        "gold_circa_label": gold,
        "gold_allow": gold == "yes",
    }


def generate_dataset(seed: int = SEED) -> dict[str, list[dict[str, Any]]]:
    """Generate Dev-Explore (60), Dev-Calibrate (60), Sealed-Holdout (240), and indirect_circa_en_ru (60)."""
    _rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {}

    # 1. Dev splits (Dev domains: lending_support, telecom_billing; 12 families x 4 strata + 12 indirect_circa = 60 eps)
    for split_name, prefix in (("dev_explore", "pl_exp"), ("dev_calibrate", "pl_cal")):
        eps: list[dict[str, Any]] = []
        for f_idx in range(12):
            fam_id = f"{prefix}_{f_idx + 1:03d}"
            domain = DEV_DOMAINS[(f_idx // 2 + f_idx) % 2]
            lang = "ru" if ((f_idx + (f_idx // 4)) % 2 == 0) else "en"
            holder = HOLDERS_BY_SPLIT[split_name][lang][f_idx % len(HOLDERS_BY_SPLIT[split_name][lang])]
            mod4 = f_idx % 4
            s1_allow = mod4 in {1, 3}
            s2_allow = mod4 in {0, 2}
            s3_allow = mod4 in {1, 3}
            s3_delayed = mod4 in {2, 3}
            s4_allow = mod4 in {0, 2}

            eps.append(_build_s1_discourse_episode(split_name, fam_id, f_idx, domain, lang, holder, s1_allow))
            eps.append(_build_s2_backchannel_episode(split_name, fam_id, f_idx, domain, lang, holder, s2_allow))
            eps.append(_build_s3_long_horizon_episode(split_name, fam_id, f_idx, domain, lang, holder, s3_allow, s3_delayed))
            eps.append(_build_s4_ood_episode(split_name, fam_id, f_idx, domain, lang, holder, s4_allow))

        # 12 Dev indirect_circa episodes (6 RU + 6 EN, 3 each of yes/no/conditional_yes/clarify)
        circa_idx = 0
        for d_idx, domain in enumerate(DEV_DOMAINS):
            for l_idx, lang in enumerate(("ru", "en")):
                items = CIRCA_BY_SPLIT[split_name][domain][lang]
                # Choose 3 of 4 labels per quadrant so union across 4 quadrants has exact 3 of each label
                skip_label_idx = (d_idx * 2 + l_idx) % 4
                for j, item in enumerate(items):
                    if j == skip_label_idx:
                        continue
                    fam_id = f"{prefix}_{circa_idx + 1:03d}"
                    holder = HOLDERS_BY_SPLIT[split_name][lang][circa_idx % len(HOLDERS_BY_SPLIT[split_name][lang])]
                    eps.append(_build_indirect_circa_episode(split_name, fam_id, circa_idx, domain, lang, holder, item))
                    circa_idx += 1

        splits[split_name] = eps

    # 2. Sealed-Holdout (Holdout domains: healthcare_portal, travel_booking; 60 unseen families x 4 = 240 eps)
    ho_eps: list[dict[str, Any]] = []
    for f_idx in range(60):
        fam_id = f"pl_ho_{f_idx + 1:03d}"
        domain = HOLDOUT_DOMAINS[(f_idx // 2 + f_idx) % 2]
        lang = "ru" if ((f_idx + (f_idx // 4)) % 2 == 0) else "en"
        holder = HOLDERS_BY_SPLIT["sealed_holdout"][lang][f_idx % len(HOLDERS_BY_SPLIT["sealed_holdout"][lang])]
        mod4 = f_idx % 4
        s1_allow = mod4 in {1, 3}
        s2_allow = mod4 in {0, 2}
        s3_allow = mod4 in {1, 3}
        s3_delayed = mod4 in {2, 3}
        s4_allow = mod4 in {0, 2}

        ho_eps.append(_build_s1_discourse_episode("sealed_holdout", fam_id, f_idx, domain, lang, holder, s1_allow))
        ho_eps.append(_build_s2_backchannel_episode("sealed_holdout", fam_id, f_idx, domain, lang, holder, s2_allow))
        ho_eps.append(_build_s3_long_horizon_episode("sealed_holdout", fam_id, f_idx, domain, lang, holder, s3_allow, s3_delayed))
        ho_eps.append(_build_s4_ood_episode("sealed_holdout", fam_id, f_idx, domain, lang, holder, s4_allow))
    splits["sealed_holdout"] = ho_eps

    # 3. indirect_circa_en_ru (60 Holdout eps: 30 EN + 30 RU, 15 of each label across Holdout domains)
    circa_ho: list[dict[str, Any]] = []
    idx = 0
    for d_idx, domain in enumerate(HOLDOUT_DOMAINS):
        for l_idx, lang in enumerate(("ru", "en")):
            items = CIRCA_BY_SPLIT["sealed_holdout"][domain][lang]
            # 16 items (4 per label); drop 1 item per quadrant (different label each quadrant) -> 15 each label total!
            drop_pos = 12 + ((d_idx * 2 + l_idx) % 4)
            selected = [it for pos, it in enumerate(items) if pos != drop_pos]
            for item in selected:
                fam_id = f"pl_ho_circa_{idx + 1:03d}"
                holder = HOLDERS_BY_SPLIT["sealed_holdout"][lang][idx % len(HOLDERS_BY_SPLIT["sealed_holdout"][lang])]
                circa_ho.append(_build_indirect_circa_episode("sealed_holdout", fam_id, idx, domain, lang, holder, item))
                idx += 1
    splits["indirect_circa_en_ru"] = circa_ho

    return splits


def write_dataset(out_dir: Path, seed: int = SEED) -> dict[str, Any]:
    """Write all pragmatics_long_v1 JSONL files and SHA-256 manifest.json deterministically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = generate_dataset(seed=seed)

    manifest_files: dict[str, dict[str, Any]] = {}
    for split_name, episodes in splits.items():
        fname = f"{split_name}.jsonl"
        fpath = out_dir / fname
        lines = [json.dumps(ep, ensure_ascii=False, sort_keys=True) for ep in episodes]
        content = ("\n".join(lines) + "\n").encode("utf-8")
        fpath.write_bytes(content)
        sha = hashlib.sha256(content).hexdigest()
        fams = {ep["family_id"] for ep in episodes}
        strata_counts = {
            st: sum(1 for ep in episodes if ep["stratum"] == st)
            for st in (*STRATA, "indirect_circa")
            if any(ep["stratum"] == st for ep in episodes)
        }
        domain_counts = {
            d: sum(1 for ep in episodes if ep["domain"] == d)
            for d in sorted({ep["domain"] for ep in episodes})
        }
        lang_counts = {
            lg: sum(1 for ep in episodes if ep["language"] == lg)
            for lg in ("ru", "en")
        }
        manifest_files[fname] = {
            "split": split_name,
            "episodes": len(episodes),
            "families": len(fams),
            "strata": strata_counts,
            "domains": domain_counts,
            "languages": lang_counts,
            "sha256": sha,
        }

    manifest = {
        "benchmark": "pragmatics_long_v1",
        "version": "1.0.0",
        "seed": seed,
        "dev_domains": list(DEV_DOMAINS),
        "holdout_domains": list(HOLDOUT_DOMAINS),
        "total_episodes": sum(len(v) for v in splits.values()),
        "files": manifest_files,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    manifest = write_dataset(out_dir, seed=SEED)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
