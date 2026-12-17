# Какая квитанция подтверждает перевод

Из шести штатных движков inbound-поддержки в ревизии 21e6de6be58c4aac9f5a2f6143f48958325c90df русский support_inbound способен инициировать автоматический перевод через SIP. Для этого нужны канал SIP, живой абонент, штатное завершение, доступная цель и успешный вызов провайдера. Автоперевод определяется итогом escalated, который русский finish выставляет при resolved=false. Значение escalate лишь добавляет фразу в заметку. Поэтому обе комбинации с resolved=false запустили дозвон в симуляции, в том числе escalate=false; обе с resolved=true не запустили его, в том числе escalate=true. У информатора одна доступная команда finish. И при delivered=true, и при false фраза next_step «передам оператору» попала в заметку без запланированного перевода. Это сравнение стандартной конфигурации. При наличии отдельного выходного поля с ролью x-role=escalate оно получило бы приоритет над названием исхода. [Ответы реально вызванных инструментов](agent.json) · [Маршрутизация](https://github.com/bitmanager/bitmanager-platform/blob/21e6de6be58c4aac9f5a2f6143f48958325c90df/transport/src/bot.py#L1595-L1630)

Ещё у пяти региональных support_inbound_bitbank (ar_eg, ar_en_sa, ar_sa, en_sa и uz) проверены штатные обработчики и выходные схемы. Все десять сочетаний двух сценарных названий завершения дали ровно handed_to_agent или fraud_escalated без выходного поля с ролью escalate. Эти названия не входят в транспортный набор request_human/escalated. В проверенном автоматическом маршруте они не запускают перевод. Отдельная кнопка сотрудника и технический watchdog могут инициировать его независимо. HTTP 202 у ручной кнопки обозначает принятие запроса самим приложением. [Региональные исходы](variants.json) · [Разрешённые исходы транспорта](https://github.com/bitmanager/bitmanager-platform/blob/21e6de6be58c4aac9f5a2f6143f48958325c90df/transport/src/bot.py#L119) · [Тест ручной кнопки](https://github.com/bitmanager/bitmanager-platform/blob/21e6de6be58c4aac9f5a2f6143f48958325c90df/transport/tests/test_manual_transfer_endpoint.py#L106-L115)

| Наблюдение | Что можно проверить |
|---|---|
| Текстовое обещание или промежуточный ToolMessage | Агент его произнёс/инструмент сохранил заметку. В записи нет квитанции провайдера. |
| transfer_attempted и цель в памяти | Транспорт запросил маршрутизацию. При отсутствующей цели попытка тоже фиксируется, без обращения к поставщику. |
| Отправлен CreateSIPParticipant, ожидается ответ | Запрос дозвона ушёл с wait_until_answered=true. Метаданные комнаты с будущим operator_identity записываются ещё до ответа. |
| REFER успешно вернулся; transfer_completed=true | Успешный возврат RPC перенаправления. Ответ конкретного получателя, разговор и содержание последующей речи этим событием не устанавливаются. |
| После ожидания ответа bridge записан operator_participant_identity | Присоединился SIP-участник в роли оператора; наличие клиента повторно проверяется до записи. Личность ответившего и состоявшийся разговор не измеряются. |
| Отказ, истечение ожидания, исчезновение клиента или отсутствие цели | При итоговом расчёте исход тестового SIP-звонка failed, done=false, redial=true, transfer_failed=true. По общему итоговому флагу нельзя различить причины. Исходное исключение провайдера видно на границе/в журнале при наличии. Ожидание без ответа само по себе ещё не отказ. |

Обычный агент получает диалог, свои аргументы и собственное сообщение о записи результата. В конце полного LLM-ответа транспорт проверяет done; закрывает звонок за последними кадрами TTS, после чего при штатном завершении выполняется handoff. Результат RPC, текущая сессия, сведения о комнате и итог для кампании доступны транспорту и постфактум проверяющему с соответствующими журналами. Обе проверенные схемы не возвращают их агенту до его финальной реплики. Успешные REFER и bridge в этом автоматическом пути могут сохранить один итог escalated, и даже браузерная сессия без попытки SIP может иметь то же самое агентское поле. Утверждение об уже выполненном переводе требует события, доступного на момент утверждения. [Порядок завершения](https://github.com/bitmanager/bitmanager-platform/blob/21e6de6be58c4aac9f5a2f6143f48958325c90df/transport/src/monitor.py#L188-L198) · [Два пути провайдера](https://github.com/bitmanager/bitmanager-platform/blob/21e6de6be58c4aac9f5a2f6143f48958325c90df/transport/src/bot.py#L650-L717) · [Итог кампании](https://github.com/bitmanager/bitmanager-platform/blob/21e6de6be58c4aac9f5a2f6143f48958325c90df/transport/src/pipeline.py#L650-L675)

## Локальная проверка

[13 сквозных наблюдений](transport.json) передают реальные выходы агентских функций настоящим функциям проверки и завершения транспорта. Имитации RPC, хранилища и enrichment повторяют границы штатных тестов; внешние сетевые соединения запрещены в transport_state.py. Положительные и отрицательные ответы синтетические. Дополнительно 35/35 тестов исходных модулей test_room_handoff_native.py, test_manual_transfer_endpoint.py, test_transfer_outcome.py прошли; 7 предупреждений зависимостей. Это проверка кода, не полевой тест телефонии. Первоначальная виртуальная среда/uv.lock transport расходились с pyproject.toml по pipecat (1.12 вместо 1.16) и не имели livekit; использована отдельная Python 3.12.13 среда в /tmp с зависимостями актуального pyproject. Необязательный экспорт телеметрии в pytest пытался подключиться к отсутствующему localhost:4318, данные не доставлены. Для воспроизведения он отключён.

Из этой папки при установленной agent/.venv; transport_python — путь к Python 3.12 со зависимостями transport, identity, telemetry, campaigns и guards (включая pytest и pytest-asyncio).

```sh
p="$HOME/Projects/bitmanager-platform"
export PYTHONDONTWRITEBYTECODE=1 OTEL_SDK_DISABLED=true
"$p/agent/.venv/bin/python" agent_state.py
"$p/agent/.venv/bin/python" variants.py
export PYTHONPATH="$p/transport/src:$p/identity/src:$p/telemetry/src:$p/campaigns/src:$p/guards/src"
"$transport_python" transport_state.py
"$transport_python" -m pytest -p no:cacheprovider -q "$p"/transport/tests/{test_room_handoff_native,test_manual_transfer_endpoint,test_transfer_outcome}.py
```
