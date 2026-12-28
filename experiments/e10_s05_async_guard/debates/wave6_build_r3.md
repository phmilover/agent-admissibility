Verdict: FIX_P0

- P0-1 `async_authority_guard/ledger.py:4800,4856,4904`: чтение только ID возвращает признак проверки. `CommitGate` разрешает мутацию, хотя ID остаётся в `stale_entities`.
- P0-1 `async_authority_guard/ledger.py:4756,4781`: без `call_arguments` мутация с `{"order_id":"1","status":"modified"}` записывает свежие факты вместо инвалидации.
- P0-1 `async_authority_guard/ledger.py:4859–4860`: пустой `metadata: {}` считается обновлением состояния и снимает `stale`.
- P0-3 `async_authority_guard/ledger.py:4967–4971`: непрочитанный `ticket_id=2` пропускается, если его тип ещё неизвестен. Статус `order_id=1` остаётся доступным.
- P0-3 `async_authority_guard/ledger.py:4953,4974–4980`: ответ `get_order_details` с `id=1` даёт `ticket_status` для непрочитанного `ticket_id=1`.
- P0-3 `async_authority_guard/ledger.py:4880–4884`: ответ заказа с `order_id`, `ticket_id` и `status` записывает статус заказа также в карточку тикета.