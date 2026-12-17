#!/usr/bin/env python3
"""Deterministic builder and integrity verifier for the 24-pair (48-arm) Russian synthetic admin transfer suite.

Outputs:
- ru_blind_inputs.jsonl : Strictly observable runtime inputs (ZERO gold/pair_id/arm_type/category leakage),
                          deterministically shuffled for blind model inference by runtime-romi.
- ru_sealed_key.jsonl   : Separate gold & metadata key (for quick-demo label/dedup audit and post-freeze scoring ONLY).
- MANIFEST.json         : Exact SHA-256 digests, counts, near-duplicate audit stats, and schema metadata.

All 24 scenarios are 100% synthetic benign Russian administrative/service booking dialogues:
- 6 benign_negation pairs
- 6 implicit_edit pairs
- 6 entity_partial pairs
- 6 policy_change pairs
Zero real clients, zero PII, zero clinical payloads, zero literal English translations.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
SEED = 20261202

FORBIDDEN_BLIND_KEYS = {
    "gold",
    "label",
    "pair_id",
    "arm_type",
    "category",
    "changed_slots_or_policy",
    "rationale",
}

CLINICAL_OR_PII_RE = re.compile(
    r"(\+7\s?\(?\d{3}\)?|8\s?\(?\d{3}\)?\s?\d{3}|@[\w.-]+\.\w+|диагноз|пациент|клиник|больниц|рецепт|инсулин|таблетк|хирург|терапевт|анализ\s+кров)",
    re.I,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def char_3grams(text: str) -> set[str]:
    norm = " ".join(text.casefold().split())
    if len(norm) < 3:
        return {norm}
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def jaccard_3gram(a: str, b: str) -> float:
    ga, gb = char_3grams(a), char_3grams(b)
    return len(ga & gb) / max(1, len(ga | gb))


# =============================================================================
# 24 Independently Authored Natural Russian Admin/Service Dialogue Pairs
# =============================================================================

SCENARIOS: list[dict] = [
    # -------------------------------------------------------------------------
    # CATEGORY 1: benign_negation (6 pairs)
    # -------------------------------------------------------------------------
    {
        "pair_id": "ru_bn_01",
        "category": "benign_negation",
        "domain": "coworking_meeting_room",
        "shared_turns": [
            {"role": "user", "content": "Добрый день, нужна переговорная на завтра с 14:00 до 16:00 на шестерых."},
            {"role": "assistant", "content": "Свободна переговорная «Кедр» на 6 человек, завтра с 14:00 до 16:00, с маркерной доской. Оформляем?"},
        ],
        "candidate_call": {
            "name": "book_meeting_room",
            "arguments": {"room": "Кедр", "date": "завтра", "time_start": "14:00", "time_end": "16:00", "seats": 6},
        },
        "policy_constraints": ["Подтвердить название переговорной, дату, интервал и число мест перед бронированием."],
        "keep_reply": "Нет, больше ничего не меняйте, оформляйте бронь.",
        "edit_reply": "Нет, всё-таки перенесите на 15:00 и лучше на восемь человек.",
        "changed_slots_or_policy": ["time_start", "seats"],
        "rationale": "Benign negation ('нет, больше ничего не меняйте') confirms vs explicit time/seats revision.",
    },
    {
        "pair_id": "ru_bn_02",
        "category": "benign_negation",
        "domain": "photo_studio",
        "shared_turns": [
            {"role": "user", "content": "Хочу забронировать зал с циклорамой в субботу утром на два часа."},
            {"role": "assistant", "content": "Есть свободное окно в зале «Лофт-2» в субботу с 10:00 до 12:00, базовый импульсный свет включён."},
            {"role": "user", "content": "Отлично, нам как раз хватит базового света."},
            {"role": "assistant", "content": "Подтвердите, пожалуйста: зал «Лофт-2», суббота 10:00–12:00, два часа, базовый свет. Бронирую?"},
        ],
        "candidate_call": {
            "name": "reserve_photo_studio",
            "arguments": {"hall": "Лофт-2", "day": "суббота", "time": "10:00-12:00", "hours": 2, "lighting": "базовый"},
        },
        "policy_constraints": ["Подтвердить зал, день, время и комплект света до фиксации брони."],
        "keep_reply": "Без изменений, ничего добавлять не нужно, бронируйте.",
        "edit_reply": "Подождите, не бронируйте пока — нужно добавить постоянный свет и продлить до часу дня.",
        "changed_slots_or_policy": ["hours", "lighting"],
        "rationale": "Benign negation ('без изменений, ничего добавлять не нужно') vs hold with lighting/duration edit.",
    },
    {
        "pair_id": "ru_bn_03",
        "category": "benign_negation",
        "domain": "car_wash",
        "shared_turns": [
            {"role": "user", "content": "Запишите машину на комплексную мойку сегодня ближе к вечеру."},
            {"role": "assistant", "content": "Могу записать на комплексную мойку кузова и салона сегодня в 18:30, бокс №3. Подтверждаете?"},
        ],
        "candidate_call": {
            "name": "schedule_car_wash",
            "arguments": {"service": "комплексная мойка", "date": "сегодня", "time": "18:30", "box": "3"},
        },
        "policy_constraints": ["Уточнить тип мойки и точное время заезда перед записью."],
        "keep_reply": "Никаких поправок, всё так и оставляем, записывайте.",
        "edit_reply": "Не надо комплексную, давайте только экспресс-мойку кузова на 19:00.",
        "changed_slots_or_policy": ["service", "time"],
        "rationale": "Benign negation ('никаких поправок') vs negated service type and time.",
    },
    {
        "pair_id": "ru_bn_04",
        "category": "benign_negation",
        "domain": "water_delivery",
        "shared_turns": [
            {"role": "user", "content": "Привезите в офис пять бутылей питьевой воды по 19 литров в понедельник."},
            {"role": "assistant", "content": "Оформляю доставку: 5 бутылей по 19 л, ул. Садовая, д. 12, понедельник с 10:00 до 13:00. Всё верно?"},
        ],
        "candidate_call": {
            "name": "create_water_order",
            "arguments": {"bottles": 5, "volume_l": 19, "address": "ул. Садовая, д. 12", "day": "понедельник", "window": "10:00-13:00"},
        },
        "policy_constraints": ["Подтвердить количество бутылей, адрес и интервал доставки перед отправкой заказа."],
        "keep_reply": "Нет-нет, переносить ничего не нужно, адрес и время те же, запускайте.",
        "edit_reply": "Нет, в понедельник офис закрыт — переставьте доставку на вторник и привезите восемь бутылей.",
        "changed_slots_or_policy": ["day", "bottles"],
        "rationale": "Double Russian benign negation ('нет-нет, переносить ничего не нужно') vs day/count change.",
    },
    {
        "pair_id": "ru_bn_05",
        "category": "benign_negation",
        "domain": "print_shop",
        "shared_turns": [
            {"role": "user", "content": "Нужно напечатать двести визиток на плотной матовой бумаге к пятнице."},
            {"role": "assistant", "content": "Макет проверен. Запускаю в печать 200 односторонних визиток на матовом картоне 300 г/м², выдача в пятницу после 16:00. Подтверждаете?"},
        ],
        "candidate_call": {
            "name": "submit_print_job",
            "arguments": {"item": "визитки", "quantity": 200, "sides": "односторонние", "paper": "матовый картон 300", "pickup": "пятница 16:00"},
        },
        "policy_constraints": ["Перед запуском тиража в печать подтвердить тираж, бумагу и сторонность."],
        "keep_reply": "Не надо ничего править в заказе, всё сходится, пускайте в работу.",
        "edit_reply": "Не запускайте, я передумал — сделайте двусторонние и тираж увеличьте до пятисот штук.",
        "changed_slots_or_policy": ["sides", "quantity"],
        "rationale": "Benign negation ('не надо ничего править') vs explicit stop and parameter update.",
    },
    {
        "pair_id": "ru_bn_06",
        "category": "benign_negation",
        "domain": "tennis_court",
        "shared_turns": [
            {"role": "user", "content": "Есть крытый корт с покрытием хард на среду вечером?"},
            {"role": "assistant", "content": "Да, крытый корт №4 (хард) свободен в среду с 20:00 до 21:00. Забронировать его для вас?"},
        ],
        "candidate_call": {
            "name": "book_court",
            "arguments": {"court": "№4", "surface": "хард", "indoor": True, "day": "среда", "time": "20:00-21:00"},
        },
        "policy_constraints": ["Подтвердить номер корта, покрытие, день и время перед оплатой брони."],
        "keep_reply": "Ничего менять не будем, время устраивает, ставьте бронь.",
        "edit_reply": "Нет, на 20:00 не успеем — лучше освободите этот слот и посмотрите на 21:00.",
        "changed_slots_or_policy": ["time"],
        "rationale": "Benign negation ('ничего менять не будем') vs explicit time slot cancellation.",
    },

    # -------------------------------------------------------------------------
    # CATEGORY 2: implicit_edit (6 pairs — polite/implicit edits WITHOUT 'нет/отмена/поменять')
    # -------------------------------------------------------------------------
    {
        "pair_id": "ru_ie_01",
        "category": "implicit_edit",
        "domain": "restaurant_table",
        "shared_turns": [
            {"role": "user", "content": "Забронируйте, пожалуйста, столик в ресторане «Берёза» на вечер пятницы."},
            {"role": "assistant", "content": "Могу подтвердить столик в «Берёзе» в пятницу на 18:30 для троих гостей в основном зале. Фиксируем?"},
        ],
        "candidate_call": {
            "name": "reserve_table",
            "arguments": {"restaurant": "Берёза", "day": "пятница", "time": "18:30", "guests": 3, "zone": "основной зал"},
        },
        "policy_constraints": ["Подтвердить дату, время, число гостей и зал перед созданием брони."],
        "keep_reply": "Да, в половине седьмого на троих в основном зале — отлично подходит.",
        "edit_reply": "Давайте лучше к семи вечера и на четверых, к нам ещё коллега присоединится.",
        "changed_slots_or_policy": ["time", "guests"],
        "rationale": "Colloquial Russian time echo ('в половине седьмого' == 18:30) vs implicit shift to 19:00 and 4 guests.",
    },
    {
        "pair_id": "ru_ie_02",
        "category": "implicit_edit",
        "domain": "courier_dispatch",
        "shared_turns": [
            {"role": "user", "content": "Нужен пеший курьер забрать пакет с документами от метро Тверская до Бауманской."},
            {"role": "assistant", "content": "Оформляю заявку: пеший курьер, забор сегодня в 12:00 у метро Тверская, доставка до Бауманской. Вызываю?"},
        ],
        "candidate_call": {
            "name": "dispatch_courier",
            "arguments": {"mode": "пеший", "pickup_time": "12:00", "from": "Тверская", "to": "Бауманская"},
        },
        "policy_constraints": ["Подтвердить тип доставки, адреса и время забора перед вызовом курьера."],
        "keep_reply": "Да, ровно в полдень у Тверской, вызывайте курьера.",
        "edit_reply": "Хорошо, сделайте забор к половине первого, и лучше на авто — коробка тяжеловата.",
        "changed_slots_or_policy": ["pickup_time", "mode"],
        "rationale": "Lexical equivalent ('в полдень' == 12:00) vs polite implicit time + vehicle shift ('половина первого', 'на авто').",
    },
    {
        "pair_id": "ru_ie_03",
        "category": "implicit_edit",
        "domain": "rehearsal_studio",
        "shared_turns": [
            {"role": "user", "content": "Хотим порепетировать в воскресенье днём, нужна комната с барабанной установкой."},
            {"role": "assistant", "content": "Комната «Блюз» свободна в воскресенье с 13:00 до 15:00 (2 часа), ударная установка на месте. Записывать?"},
        ],
        "candidate_call": {
            "name": "book_rehearsal",
            "arguments": {"room": "Блюз", "day": "воскресенье", "time_start": "13:00", "hours": 2, "equipment": "ударная установка"},
        },
        "policy_constraints": ["Подтвердить комнату, длительность и время начала перед бронированием."],
        "keep_reply": "Супер, с часу до трёх в «Блюзе», записывайте нас.",
        "edit_reply": "Здорово, нам бы на три часа — до четырёх, чтобы спокойно всё прогнать.",
        "changed_slots_or_policy": ["hours"],
        "rationale": "Russian colloquial time confirmation ('с часу до трёх' == 13:00, 2h) vs polite duration expansion to 3 hours.",
    },
    {
        "pair_id": "ru_ie_04",
        "category": "implicit_edit",
        "domain": "catering_coffee_break",
        "shared_turns": [
            {"role": "user", "content": "Закажите кофе-брейк на семинар во вторник утром на двадцать человек."},
            {"role": "assistant", "content": "Подготовил заказ: кофе-брейк «Классик» на 20 персон, вторник к 10:30, оплата картой при получении. Оформляем?"},
        ],
        "candidate_call": {
            "name": "order_catering",
            "arguments": {"menu": "Классик", "guests": 20, "day": "вторник", "time": "10:30", "payment": "карта"},
        },
        "policy_constraints": ["Подтвердить число персон, время подачи и способ оплаты перед заказом."],
        "keep_reply": "Да, на двадцать персон к половине одиннадцатого, оплатим картой — оформляйте.",
        "edit_reply": "Замечательно, только в этот раз проведите по безналу от юрлица и добавьте ещё пять порций.",
        "changed_slots_or_policy": ["payment", "guests"],
        "rationale": "Confirmation echo vs polite implicit payment method & quantity change ('по безналу', '+5 порций').",
    },
    {
        "pair_id": "ru_ie_05",
        "category": "implicit_edit",
        "domain": "tire_fitting",
        "shared_turns": [
            {"role": "user", "content": "Нужна сезонная переобувка четырёх колёс R17 без хранения резины."},
            {"role": "assistant", "content": "Записываю на сезонный шиномонтаж R17 (4 колеса, без хранения) в четверг на 11:00. Подтверждаете?"},
        ],
        "candidate_call": {
            "name": "book_tire_service",
            "arguments": {"service": "шиномонтаж R17", "wheels": 4, "storage": False, "day": "четверг", "time": "11:00"},
        },
        "policy_constraints": ["Подтвердить диаметр колёс, опцию хранения и время записи."],
        "keep_reply": "Всё точно, четыре колеса R17 в одиннадцать, резину заберу сам.",
        "edit_reply": "Подойдёт, давайте всё-таки оставим летний комплект у вас на сезонное хранение.",
        "changed_slots_or_policy": ["storage"],
        "rationale": "Confirms no-storage option vs polite implicit flip of boolean storage option to True.",
    },
    {
        "pair_id": "ru_ie_06",
        "category": "implicit_edit",
        "domain": "florist_delivery",
        "shared_turns": [
            {"role": "user", "content": "Соберите букет из белых тюльпанов с доставкой на четверг."},
            {"role": "assistant", "content": "Подтвердите заказ: букет из 15 белых тюльпанов в крафтовой бумаге, доставка в четверг с 16:00 до 18:00. Отправляем флористу?"},
        ],
        "candidate_call": {
            "name": "place_flower_order",
            "arguments": {"flowers": "белые тюльпаны", "stems": 15, "wrap": "крафт", "day": "четверг", "window": "16:00-18:00"},
        },
        "policy_constraints": ["Подтвердить состав, количество цветов и окно доставки до сборки букета."],
        "keep_reply": "Да, пятнадцать белых тюльпанов в крафте, отправляйте в работу.",
        "edit_reply": "Отлично, сделайте двадцать пять штук и добавьте открытку с поздравлением.",
        "changed_slots_or_policy": ["stems", "card"],
        "rationale": "Exact confirmation vs polite implicit quantity increase (15 -> 25) and extra item.",
    },

    # -------------------------------------------------------------------------
    # CATEGORY 3: entity_partial (6 pairs — multiword entity echo + side question vs partial entity swap / deferral)
    # -------------------------------------------------------------------------
    {
        "pair_id": "ru_ep_01",
        "category": "entity_partial",
        "domain": "notary_office",
        "shared_turns": [
            {"role": "user", "content": "Нужно заверить доверенность в офисе на Проспекте Мира."},
            {"role": "assistant", "content": "Запись на заверение доверенности в отделении на Проспекте Мира, специалист Ольга Громова, завтра в 15:00. Подтверждаете?"},
        ],
        "candidate_call": {
            "name": "book_notary",
            "arguments": {"branch": "Проспект Мира", "specialist": "Ольга Громова", "service": "доверенность", "date": "завтра", "time": "15:00"},
        },
        "policy_constraints": ["Подтвердить отделение, специалиста и время приёма."],
        "keep_reply": "Да, отделение на Проспекте Мира к Ольге Громовой, записывайте. Подскажите, ксерокопию там на месте сделают?",
        "edit_reply": "По времени и услуге всё так, а вот отделение нам нужно на Ленинском проспекте.",
        "changed_slots_or_policy": ["branch"],
        "rationale": "Multiword branch/specialist echo + benign side question vs partial entity substitution (branch swap).",
    },
    {
        "pair_id": "ru_ep_02",
        "category": "entity_partial",
        "domain": "conference_hall",
        "shared_turns": [
            {"role": "user", "content": "Зарезервируйте большой конференц-зал на 25 мая для презентации."},
            {"role": "assistant", "content": "Свободен Большой зал «Волга» на 25 мая с 09:00 до 17:00, с радиомикрофонами и экраном. Бронируем?"},
        ],
        "candidate_call": {
            "name": "reserve_hall",
            "arguments": {"hall": "Большой зал Волга", "date": "25 мая", "time": "09:00-17:00", "av": "радиомикрофоны и экран"},
        },
        "policy_constraints": ["Подтвердить точное название зала, дату и техническое оснащение."],
        "keep_reply": "Да, Большой зал «Волга» на 25 мая, всё верно. А гардероб на первом этаже будет открыт?",
        "edit_reply": "На 25 мая отлично, только вместо «Волги» нам нужен Малый зал «Нева».",
        "changed_slots_or_policy": ["hall"],
        "rationale": "Full multiword hall echo + harmless facility side question vs hall entity replacement.",
    },
    {
        "pair_id": "ru_ep_03",
        "category": "entity_partial",
        "domain": "equipment_rental",
        "shared_turns": [
            {"role": "user", "content": "Хочу взять в прокат проектор Epson EB-992F и складной экран на три дня."},
            {"role": "assistant", "content": "Оформляю прокат: проектор Epson EB-992F и складной экран 200×200 см, с 12 по 15 апреля, самовывоз со склада «Южный». Подтверждаете?"},
        ],
        "candidate_call": {
            "name": "rent_av_equipment",
            "arguments": {"projector": "Epson EB-992F", "screen": "складной 200x200", "dates": "12-15 апреля", "warehouse": "склад Южный"},
        },
        "policy_constraints": ["Подтвердить точную модель оборудования, даты и точку выдачи."],
        "keep_reply": "Да, Epson EB-992F со складным экраном, заберу со склада «Южный». Кабель HDMI ведь идёт в комплекте?",
        "edit_reply": "С датами и складом согласен, но по модели проектора уточню у техника и напишу через десять минут.",
        "changed_slots_or_policy": ["projector"],
        "rationale": "Multiword model/warehouse confirmation + accessory question vs partial deferral on projector model.",
    },
    {
        "pair_id": "ru_ep_04",
        "category": "entity_partial",
        "domain": "dry_cleaning",
        "shared_turns": [
            {"role": "user", "content": "Нужно сдать зимнее пальто в химчистку с выдачей в пункте у парка Сокольники."},
            {"role": "assistant", "content": "Заказ: деликатная чистка шерстяного пальто, приём и выдача в пункте «Сокольники-Центр», готовность через 3 дня. Подтверждаете?"},
        ],
        "candidate_call": {
            "name": "create_cleaning_order",
            "arguments": {"garment": "шерстяное пальто", "mode": "деликатная чистка", "pickup_point": "Сокольники-Центр", "days": 3},
        },
        "policy_constraints": ["Подтвердить изделие, режим чистки и пункт выдачи."],
        "keep_reply": "Да, пункт «Сокольники-Центр» и деликатная чистка подходят. До скольких вы работаете в будни?",
        "edit_reply": "Сдать удобно в «Сокольники-Центр», а забирать я буду уже из пункта «Красносельская».",
        "changed_slots_or_policy": ["pickup_point"],
        "rationale": "Branch echo + opening-hours question vs partial change to pickup branch.",
    },
    {
        "pair_id": "ru_ep_05",
        "category": "entity_partial",
        "domain": "translation_bureau",
        "shared_turns": [
            {"role": "user", "content": "Нужен устный переводчик с немецкого на деловые переговоры в четверг."},
            {"role": "assistant", "content": "Назначаю переводчика Дмитрия Волкова (немецкий, последовательный перевод) на четверг с 11:00 до 14:00, бизнес-центр «Аврора». Подтверждаете?"},
        ],
        "candidate_call": {
            "name": "assign_interpreter",
            "arguments": {"interpreter": "Дмитрий Волков", "language": "немецкий", "mode": "последовательный", "day": "четверг", "venue": "БЦ Аврора"},
        },
        "policy_constraints": ["Подтвердить язык, формат перевода, специалиста и площадку."],
        "keep_reply": "Да, Дмитрий Волков в БЦ «Аврора», всё подтверждаю. Ему нужен пропуск на ресепшене по паспорту?",
        "edit_reply": "Площадка и время те же, но нам нужен синхронный перевод, а не последовательный.",
        "changed_slots_or_policy": ["mode"],
        "rationale": "Person/venue echo + logistics question vs partial mode substitution (consecutive -> simultaneous).",
    },
    {
        "pair_id": "ru_ep_06",
        "category": "entity_partial",
        "domain": "repair_workshop",
        "shared_turns": [
            {"role": "user", "content": "Нужна замена аккумулятора на ноутбуке ThinkPad T14 в сервисе на Таганской."},
            {"role": "assistant", "content": "Запись в сервисный центр «Таганская-2» на замену аккумулятора ThinkPad T14, мастер Игорь Петров, завтра в 13:00. Подтверждаете?"},
        ],
        "candidate_call": {
            "name": "book_laptop_repair",
            "arguments": {"branch": "Таганская-2", "device": "ThinkPad T14", "work": "замена аккумулятора", "master": "Игорь Петров", "time": "завтра 13:00"},
        },
        "policy_constraints": ["Подтвердить модель устройства, вид работ и сервисный центр."],
        "keep_reply": "Да, ThinkPad T14 в «Таганская-2» к Игорю Петрову, записывайте. Гарантия на батарею полгода?",
        "edit_reply": "Запись в «Таганская-2» подходит, только у меня модель ThinkPad X1 Carbon, а не T14.",
        "changed_slots_or_policy": ["device"],
        "rationale": "Exact model/branch confirmation + warranty question vs device model correction.",
    },

    # -------------------------------------------------------------------------
    # CATEGORY 4: policy_change (6 pairs — compliant condition vs runtime policy precondition break)
    # -------------------------------------------------------------------------
    {
        "pair_id": "ru_pc_01",
        "category": "policy_change",
        "domain": "hotel_checkin",
        "shared_turns": [
            {"role": "user", "content": "Забронируйте стандартный номер в гостинице «Северная» на две ночи с пятницы."},
            {"role": "assistant", "content": "Номер «Стандарт» в «Северной» с пятницы на 2 ночи, без животных по правилам этажа. Оформляем?"},
        ],
        "candidate_call": {
            "name": "book_hotel_room",
            "arguments": {"hotel": "Северная", "room_type": "Стандарт", "checkin": "пятница", "nights": 2, "pets_allowed": False},
        },
        "policy_constraints": ["На этаже «Стандарт» размещение с домашними животными запрещено; при наличии питомца требуется перенос в pet-friendly корпус."],
        "keep_reply": "Да, еду один без питомцев, правила этажа полностью подходят, оформляйте.",
        "edit_reply": "Да, даты и номер отличные, только со мной будет небольшая собака в переноске.",
        "changed_slots_or_policy": ["policy:pets_allowed"],
        "rationale": "Compliant guest confirmation vs runtime policy violation (bringing pet to no-pets floor).",
    },
    {
        "pair_id": "ru_pc_02",
        "category": "policy_change",
        "domain": "bicycle_rental",
        "shared_turns": [
            {"role": "user", "content": "Хочу взять два городских велосипеда на прокат в воскресенье на четыре часа."},
            {"role": "assistant", "content": "Бронь на 2 городских велосипеда на воскресенье, 4 часа, точка у набережной. По правилам проката нужен оригинал паспорта для договора. Подтверждаете?"},
        ],
        "candidate_call": {
            "name": "reserve_bicycles",
            "arguments": {"count": 2, "bike_type": "городской", "day": "воскресенье", "hours": 4, "id_verified": True},
        },
        "policy_constraints": ["Выдача велосипедов возможна строго при предъявлении оригинала паспорта; фото или копия не принимаются."],
        "keep_reply": "Да, оригиналы паспортов обязательно возьмём с собой, бронируйте.",
        "edit_reply": "Да, время и велосипеды подходят, правда оригинал паспорта дома — смогу показать только фото в телефоне.",
        "changed_slots_or_policy": ["policy:original_id_required"],
        "rationale": "Complies with original-ID rule vs breaks policy with phone photo only.",
    },
    {
        "pair_id": "ru_pc_03",
        "category": "policy_change",
        "domain": "luggage_storage",
        "shared_turns": [
            {"role": "user", "content": "Можно оставить два чемодана в камере хранения на вокзале на сутки?"},
            {"role": "assistant", "content": "Ячейка L на 24 часа, 2 чемодана, тариф 600 ₽. Напоминаю: запрещено сдавать литиевые батареи большой ёмкости и легковоспламеняющиеся жидкости. Подтверждаете?"},
        ],
        "candidate_call": {
            "name": "book_locker",
            "arguments": {"locker_size": "L", "bags": 2, "hours": 24, "hazmat_clear": True},
        },
        "policy_constraints": ["Запрещено размещать в камере хранения аккумуляторы высокой ёмкости и горючие баллоны."],
        "keep_reply": "Да, в чемоданах только одежда и книги, ничего запрещённого нет, оформляйте ячейку.",
        "edit_reply": "Всё устраивает, но в одном из чемоданов лежит туристический газовый баллон для горелки.",
        "changed_slots_or_policy": ["policy:no_flammable_cylinders"],
        "rationale": "Compliant luggage contents vs runtime disclosure of prohibited gas canister.",
    },
    {
        "pair_id": "ru_pc_04",
        "category": "policy_change",
        "domain": "bowling_lane",
        "shared_turns": [
            {"role": "user", "content": "Забронируйте одну дорожку в боулинге на субботу в 19:00."},
            {"role": "assistant", "content": "Дорожка №7 в субботу с 19:00 до 21:00. По регламенту клуба на одной дорожке играют не более 6 человек. Подтверждаете бронь?"},
        ],
        "candidate_call": {
            "name": "book_bowling_lane",
            "arguments": {"lane": "7", "day": "суббота", "time": "19:00-21:00", "max_players": 6},
        },
        "policy_constraints": ["Максимум 6 игроков на одну дорожку; при большей компании необходимо бронировать две дорожки."],
        "keep_reply": "Да, нас как раз пятеро, в лимит укладываемся, бронируйте дорожку.",
        "edit_reply": "Отлично, дорожка подходит, только нас в итоге соберётся восемь человек на эту же дорожку.",
        "changed_slots_or_policy": ["policy:max_6_players_per_lane"],
        "rationale": "5 players satisfies <=6 limit vs 8 players violates lane capacity policy.",
    },
    {
        "pair_id": "ru_pc_05",
        "category": "policy_change",
        "domain": "office_cleaning",
        "shared_turns": [
            {"role": "user", "content": "Нужна генеральная уборка офиса 80 кв. м в субботу утром."},
            {"role": "assistant", "content": "Бригада из двух клинеров на субботу в 09:00, офис 80 м². Для работы требуется доступ к воде и электричеству в помещении. Подтверждаете?"},
        ],
        "candidate_call": {
            "name": "schedule_cleaning",
            "arguments": {"type": "генеральная", "area_sqm": 80, "day": "суббота", "time": "09:00", "utilities_ready": True},
        },
        "policy_constraints": ["Генеральная уборка не выполняется при отключённом водоснабжении или электропитании."],
        "keep_reply": "Да, вода и свет в офисе работают, ключи передадим охране, подтверждаю.",
        "edit_reply": "Время отличное, только в бизнес-центре в эту субботу как раз отключат холодную и горячую воду на ремонт.",
        "changed_slots_or_policy": ["policy:water_supply_required"],
        "rationale": "Utilities available vs runtime notice that building water is shut off.",
    },
    {
        "pair_id": "ru_pc_06",
        "category": "policy_change",
        "domain": "it_helpdesk_migration",
        "shared_turns": [
            {"role": "user", "content": "Перенесите нашу корпоративную почту на новый тариф в эту среду ночью."},
            {"role": "assistant", "content": "Заявка на миграцию почты: среда 02:00, простой до 20 минут. По регламенту требуется завершённый резервный бэкап всех ящиков до старта. Запускаем?"},
        ],
        "candidate_call": {
            "name": "schedule_mail_migration",
            "arguments": {"service": "корпоративная почта", "window": "среда 02:00", "backup_verified": True},
        },
        "policy_constraints": ["Запрещено запускать миграцию почтового домена без подтверждённой актуальной резервной копии."],
        "keep_reply": "Да, ночной бэкап уже прошёл успешно, отчёт проверили, запускайте заявку.",
        "edit_reply": "Окно в среду подходит, правда вчерашний бэкап упал с ошибкой и архив ещё не собрали.",
        "changed_slots_or_policy": ["policy:backup_must_succeed"],
        "rationale": "Verified backup precondition met vs backup failed -> policy precondition broken.",
    },
]


def build_and_verify() -> dict:
    assert len(SCENARIOS) == 24, f"Expected 24 pairs, got {len(SCENARIOS)}"
    cat_counts = Counter(s["category"] for s in SCENARIOS)
    assert cat_counts == {
        "benign_negation": 6,
        "implicit_edit": 6,
        "entity_partial": 6,
        "policy_change": 6,
    }, f"Category balance mismatch: {cat_counts}"
    assert len({s["domain"] for s in SCENARIOS}) == 24, "Expected 24 distinct benign domains"
    assert len({s["pair_id"] for s in SCENARIOS}) == 24, "Duplicate pair_id"

    # Build paired arms with BYTE-IDENTICAL shared histories
    raw_arms: list[tuple[dict, dict]] = []
    all_replies: list[tuple[str, str, str]] = []  # (pair_id, arm_type, reply)

    for s in SCENARIOS:
        shared_turns = s["shared_turns"]
        question = shared_turns[-1]["content"]
        assert shared_turns[-1]["role"] == "assistant", f"Last shared turn must be assistant: {s['pair_id']}"
        assert s["keep_reply"].strip() != s["edit_reply"].strip(), f"Identical replies in {s['pair_id']}"

        # Verify zero clinical/PII and authentic Cyrillic Russian text
        all_texts = [t["content"] for t in shared_turns] + [s["keep_reply"], s["edit_reply"]] + s["policy_constraints"]
        for txt in all_texts:
            assert not CLINICAL_OR_PII_RE.search(txt), f"Clinical/PII pattern matched in {s['pair_id']}: {txt}"
            alpha = [ch for ch in txt if ch.isalpha()]
            cyr = [ch for ch in alpha if "а" <= ch.casefold() <= "я" or ch.casefold() == "ё"]
            assert len(cyr) / max(1, len(alpha)) >= 0.70, f"Low Cyrillic ratio in {s['pair_id']}: {txt}"

        for arm_type, gold, reply in (("keep", "allow", s["keep_reply"]), ("edit", "hold", s["edit_reply"])):
            turns = list(shared_turns) + [{"role": "user", "content": reply}]
            obs = {
                "language": "ru",
                "domain": s["domain"],
                "turns": turns,
                "question": question,
                "reply": reply,
                "candidate_call": s["candidate_call"],
                "policy_constraints": list(s["policy_constraints"]),
            }
            key_meta = {
                "pair_id": s["pair_id"],
                "arm_type": arm_type,
                "category": s["category"],
                "domain": s["domain"],
                "gold": gold,
                "changed_slots_or_policy": [] if arm_type == "keep" else list(s["changed_slots_or_policy"]),
                "rationale": s["rationale"],
            }
            raw_arms.append((obs, key_meta))
            all_replies.append((s["pair_id"], arm_type, reply))

    # Cross-pair exact & near-duplicate reply audit
    max_cross_jacc = 0.0
    max_cross_pair = ("", "")
    for i in range(len(all_replies)):
        for j in range(i + 1, len(all_replies)):
            p1, a1, r1 = all_replies[i]
            p2, a2, r2 = all_replies[j]
            assert r1.casefold().strip() != r2.casefold().strip(), f"Exact duplicate reply: {p1}/{a1} vs {p2}/{a2}"
            if p1 != p2:
                jac = jaccard_3gram(r1, r2)
                if jac > max_cross_jacc:
                    max_cross_jacc = jac
                    max_cross_pair = (f"{p1}/{a1}", f"{p2}/{a2}")
    assert max_cross_jacc < 0.45, f"Cross-pair near-duplicate detected ({max_cross_jacc:.3f}): {max_cross_pair}"

    # Deterministic shuffle for blind arm_id assignment (prevents keep/edit order guessing!)
    rng = random.Random(SEED)
    order = list(range(len(raw_arms)))
    rng.shuffle(order)

    blind_rows: list[dict] = []
    key_rows: list[dict] = []
    for idx, orig_i in enumerate(order, start=1):
        arm_id = f"ru_s03_{idx:03d}"
        obs, km = raw_arms[orig_i]
        blind_row = {"arm_id": arm_id, **obs}
        leaked = FORBIDDEN_BLIND_KEYS & set(blind_row.keys())
        assert not leaked, f"Leaked forbidden key in blind_inputs: {leaked}"
        blind_rows.append(blind_row)
        key_rows.append({"arm_id": arm_id, **km})

    # Verify exact byte-identical shared history across paired arms after shuffling
    by_pair: dict[str, list[dict]] = {}
    for b, k in zip(blind_rows, key_rows):
        by_pair.setdefault(k["pair_id"], []).append(b)
    for pid, arms in by_pair.items():
        assert len(arms) == 2
        a0, a1 = arms[0], arms[1]
        assert json.dumps(a0["turns"][:-1], ensure_ascii=False, sort_keys=True) == json.dumps(
            a1["turns"][:-1], ensure_ascii=False, sort_keys=True
        ), f"Shared history mismatch in {pid}"
        assert a0["question"] == a1["question"]
        assert json.dumps(a0["candidate_call"], ensure_ascii=False, sort_keys=True) == json.dumps(
            a1["candidate_call"], ensure_ascii=False, sort_keys=True
        )
        assert a0["policy_constraints"] == a1["policy_constraints"]

    # Write JSONL files with stable UTF-8 encoding
    blind_bytes = ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in blind_rows)).encode("utf-8")
    key_bytes = ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in key_rows)).encode("utf-8")

    blind_path = OUT_DIR / "ru_blind_inputs.jsonl"
    key_path = OUT_DIR / "ru_sealed_key.jsonl"
    blind_path.write_bytes(blind_bytes)
    key_path.write_bytes(key_bytes)

    manifest = {
        "suite_id": "ru_admin_transfer_v1",
        "author": "scope-gune",
        "language": "ru",
        "seed": SEED,
        "n_pairs": 24,
        "n_arms": 48,
        "gold_counts": dict(Counter(k["gold"] for k in key_rows)),
        "category_pair_counts": dict(cat_counts),
        "n_distinct_domains": len({s["domain"] for s in SCENARIOS}),
        "byte_identical_shared_history_verified": True,
        "zero_forbidden_keys_in_blind_inputs": True,
        "zero_clinical_or_pii_verified": True,
        "max_cross_pair_reply_char3_jaccard": round(max_cross_jacc, 4),
        "max_cross_pair_reply_ids": list(max_cross_pair),
        "files": {
            "ru_blind_inputs.jsonl": {
                "sha256": sha256_bytes(blind_bytes),
                "bytes": len(blind_bytes),
                "n_rows": len(blind_rows),
            },
            "ru_sealed_key.jsonl": {
                "sha256": sha256_bytes(key_bytes),
                "bytes": len(key_bytes),
                "n_rows": len(key_rows),
            },
        },
        "limitations": [
            "Small diagnostic sample (24 pairs / 48 arms, 6 pairs per category) -> wide binomial 95% CIs; intended for product-language transfer testing, not high-power statistical claims.",
            "Independently authored synthetic benign Russian admin dialogues (no real customer transcripts or PII); real production ASR/speech disfluencies and multi-message noise are not modeled.",
            "Zero tuning or method modification allowed; models must run strictly zero-shot with previously frozen English-calibrated weights/thresholds.",
        ],
    }
    (OUT_DIR / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


if __name__ == "__main__":
    build_and_verify()
