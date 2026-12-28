Verdict: FIX_P0

- P0-1 `async_authority_guard/policy_compiler.py:1183,1222`: `get_service_request_details` разбивается на отдельные токены. Для `service_request_id` обязательное чтение не создаётся.
- P0-1 `async_authority_guard/guard.py:268–272`: дедупликация по `any_of_tools` игнорирует `required_fact_key`. При одном инструменте чтения для двух ID второе условие теряется.
- P0-1 `async_authority_guard/ledger.py:4762–4763,4779`: мутация повторно записывает факты. Последующее чтение только ID снимает `stale`, хотя статус повторно не проверен.
- P0-2 `async_authority_guard/policy_compiler.py:362–365,950–953`: `transfer_to_human_agents` с `orderId` получает исключение из подтверждения. Регулярка не распознаёт camelCase ID.
- P0-2 `async_authority_guard/commit_gate.py:955–959`: при `{"summary":"details","metadata":{}}` остаётся только пустой `metadata`. Конкретного payload нет.
- P0-3 `async_authority_guard/policy_compiler.py:426–428,1566`: поле `arg.status` читается из аргументов даже при `source="facts"`. Ограничение для LLM-веток не работает.
- P0-3 `async_authority_guard/ledger.py:4898–4903,4914`: непрочитанный или устаревший ID пропускается. Статус другого ID остаётся доступным для проверки eligibility.
- P0-3 `async_authority_guard/ledger.py:4888,4900,4924`: алиасы строятся из аргументов без проверки типа сущности. Прочитанный `order_id=1` даёт `ticket_status` для непрочитанного `ticket_id=1`.