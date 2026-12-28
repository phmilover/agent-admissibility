# E11. Как запустить S06

[План](../E11-s06-recovery.md) · [Карточки H35–H39](../../ideation/S06/decision.md) · [Сводка VAL](val_summary.json)

Все команды из корня ветки `feat/s06-guard-recovery-h35-h39`. Данные E10 остаются неизменными. Собираем только исходный tau2 TRAIN_FIT, без dedup и leave-retail-out. AgentDojo, TACT и закрытые сплиты не участвуют. Папка `runs/` игнорируется Git. В ней будут полные диалоги. Хранить приватно.

## Сейчас, без GPU

Python 3.12, numpy, pytest. Для теста интеграции с S05 установить также httpx. Не нужны ключи и веса.

```bash
python -m pytest -q tests/test_s06_recovery.py
D=experiments/e10_s05_async_guard/results/val_calibrate
python -m s06_recovery.audit "$D"/val_{B0,O1,O2_primary}_regraded_episodes.jsonl.gz
```

| VAL, по 52 диалога | Предложено | Заблокировано | Повторные блокировки | Диалогов с повтором | Строгие положительные окна |
|---|---:|---:|---:|---:|---:|
| B0 | 485 | 0 | 0 | 0 | 0 |
| O1 | 522 | 41 | 16 | 11 | 4 |
| O2 primary | 500 | 35 | 15 | 8 | 2 |

Повторная блокировка совпадает по инструменту, каноническому JSON аргументов и типу исправления с любой прошлой блокировкой того же диалога. В O2 восемь повторов приходятся на один кластер. Строгая метка H35 ставится для последнего отказа в пакете, если в следующие три хода Main повторились также правило и текст отказа до реплики или действия пользователя, мутации, ошибки либо нового результата инструмента. У O2 четыре отрицательных окна цензурированы из-за окончания лимита. Это наблюдаемая аппроксимация прогресса. Пять возможных расхождений имён полей требуют ручной проверки. Код ничего не разрешает по совпадению имени поля.

## RunPod после получения вычислений

Один свободный RTX PRO 6000 96 GB и 200 GB диска. Образ S05 из [инструкции E10](../e10_s05_async_guard/AGENTS.md) — `lmsysorg/sglang:qwen4@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`. Понадобятся Linux, git, uv и доступ к весам. Использовать свежий checkout с LF и сохранёнными симлинками. Ни одна команда не арендует и не выключает pod.

На чистом контейнере установить зависимости в отдельное окружение с доступом к системным CUDA, torch и SGLang. Сохранить исходный Python образа. Патч из S05 применяется к SGLang один раз.

```bash
set -euo pipefail
PATCH="$PWD/experiments/e10_s05_async_guard/orchestration/sglang_pod1_fixes.patch"
if ! git -C /sgl-workspace/sglang apply --reverse --check "$PATCH" 2>/dev/null; then
  git -C /sgl-workspace/sglang apply --check "$PATCH"
  git -C /sgl-workspace/sglang apply "$PATCH"
fi
python -m venv --system-site-packages .venv_s05
bash scripts/setup_s05_env.sh
source .venv_s05/bin/activate
export TAU2_DATA_DIR="$PWD/.upstream_cache/tau2-bench/data"
export PYTHONPATH="$PWD"
python -c 'import torch, sglang, tau2, transformers, huggingface_hub; print(torch.cuda.get_device_name())'
python -m pytest -q tests/test_s06_recovery.py
python -m s06_recovery.runpod runs/s06-smoke --smoke
python -m s06_recovery.pairs runs/s06-smoke/rollouts
```

Проверить логи, загрузку моделей, ошибки и число эпизодов. На двух задачах может не быть исправимого отказа. Закрыть вопрос со сбоями до полного запуска. Полный план содержит до 157 × 4 × 4 = 2512 эпизодов. Для повторного запуска брать новый каталог. Фиксировать версию симулятора по первому запуску.

```bash
REV=$(python -c 'import json; a=json.load(open("runs/s06-smoke/8002.json")); print(a[a.index("--revision")+1])')
python -m s06_recovery.runpod runs/s06-full --full --user-revision "$REV"
R=runs/s06-full/rollouts
python -m s06_recovery.audit --split tau2_train_fit "$R/standard_episodes.jsonl"
python -m s06_recovery.pairs "$R" > "$R/paired.json"
python -m s06_recovery.probe "$R/standard_episodes.jsonl" --output "$R/history.json"
python -m s06_recovery.probe "$R/standard_episodes.jsonl" --replay --output "$R/replay.json"
python -m s06_recovery.pairs "$R" --replay > "$R/paired_replay.json"
```

Серверы SGLang используют localhost 8000, 8002, 8016. Лаунчер останавливает запущенные им серверы после сбора. При уже работающих серверах с теми же моделями можно вызвать `python -m s06_recovery.collect runs/manual --smoke` напрямую. Флаг `--ports` принимает порты Main, User и O1. O1 использует Qwen3-1.7B FP8 без LoRA. O2 анализируется только по сохранённому VAL. Для H35/H39 можно взять отдельный совместимый TRAIN_FIT JSONL или gzip из S05 и сразу выполнить probe. При завершении сохранить приватные результаты до остановки pod.

## Как читать результаты

- **H35/H39.** Прогноз строится по префиксу. H39 оценивает отказ после новой пользовательской реплики на горизонтах 1/3/5. Сообщение может не менять условия. Guard может ошибаться. Штатный user_stop закрывает окно, неполное отрицательное окно при лимите исключается. Ошибочные эпизоды пропускаются. Группировка по cluster_id. Для каждого класса требуется хотя бы пять кластеров и обе метки в каждом обучающем фолде. Сравнить AP и интервалы парной разницы по 1000 групповым bootstrap-выборкам. Интервалы условны на уже полученных прогнозах.
- **Replay.** Замороженная Qwen3-8B BF16 получает последние 4096 токенов реконструированной видимой истории, без скрытых инструментов симулятора, оценок и метаданных guard. Снимаем последний токен после 18-го блока, энтропию и разность двух старших логитов. Это отдельный проход с другим шаблоном. Проверка скрытых состояний исходного онлайн-вызова требует инструментирования сервера.
- **H36.** Порядок четырёх серий перемешан один раз. Подсказка добавляется к первому исправимому отказу, проверка допуска неизменна. Для сравнения нужны одинаковые видимые префиксы, задача, сид и guard. Потери пар видны в coverage. Одинаковое состояние симулятора не гарантировано. Селектор сравнивается с лучшей постоянной стратегией из обучающих фолдов. env_reward — промежуточный сигнал до отдельной полной оценки S05. При отсутствии совпавших пар выводов нет.
- **H38.** Порог 90-го перцентиля оценок истории обучается внутри фолда. Смотреть фактическую долю эскалаций и полноту в block3. Это симуляция маршрутизации, без запуска дополнительных guard и измерения задержки.

До подтверждающего эксперимента нужны аудит меток, проверка на реальных изменениях условий, полный судья, одинаковые состояния для ветвления, конечная оценка безопасности и поправка на множественные сравнения. Автоматического допуска на TEST нет.

## Morpheus, две GPU по 16 GB

`s06_recovery.morpheus` запускает отдельный exploratory TRAIN профиль на RTX 5070 Ti и RTX 4060 Ti. Main Qwen3-8B использует bitsandbytes, окно 32768 и CPU offload 1 GiB. Симулятор Mistral Small 24B использует bitsandbytes и CPU offload 3 GiB. Guard Qwen3-1.7B работает в BF16, taint encoder в CPU FP32. Профиль отличается от подтверждающей конфигурации S05.

В Python 3.12 окружении нужны vLLM, bitsandbytes и зависимости S05. Общая проверка автоматически находит закреплённые манифесты репозитория и локальные данные tau2. Переменные S05_MANIFESTS_DIR и TAU2_DATA_DIR позволяют задать другие пути. До запуска выставить `PYTHONPATH=$PWD`, `TAU2_DATA_DIR=$PWD/.upstream_cache/tau2-bench/data`, а также доступные для записи `HF_HOME` и `TMPDIR`.

```bash
python -m s06_recovery.morpheus runs/prepare-morpheus --prepare
python -m s06_recovery.morpheus runs/morpheus-smoke --smoke --weights runs/prepare-morpheus/weights.json
```

Команда prepare скачивает закреплённые версии весов и сохраняет weights.json. Для повторного прогона использовать существующий weights.json и новый выходной каталог. Все серверы слушают localhost, лаунчер останавливает их после завершения или ошибки. `--resume` проверяет совпадение конфигурации. Служебное `prompt_logprobs: null` нормализуется адаптером до строгой проверки HTTP ответа.

[Проверенный smoke 28 декабря](results/morpheus-smoke-20261228/verification.json) завершился с exit 0, восемь эпизодов без инфраструктурных ошибок. Успешность задач 0/8, сопоставимых recovery-пар нет. Полные диалоги остаются приватно, в Git хранится краткий технический итог.

## Зависимости и общая проверка

Скрипт `scripts/setup_s05_env.sh` устанавливает полные зависимости AgentDojo и TACT. Совместимые версии SDK закреплены в `scripts/s05-provider-constraints.txt`. Для AgentDojo используются версии из его uv.lock, для TACT сохранены legacy-модули Mistral и Gemini.

После подготовки окружения выполнить `bash scripts/check.sh`. Явно заданные S05_MANIFESTS_DIR и TAU2_DATA_DIR сохраняют приоритет. Если внешние пути не заданы, используются манифесты этого checkout и данные в .upstream_cache/tau2-bench/data.

[Общая проверка на Morpheus](results/morpheus-general-check-20261228/verification.json) прошла 28 декабря с exit 0. Пройдены 356 тестов, один старый тест исключён существующим фильтром. Проверки доски, doctor и совместимости установленных зависимостей прошли. Torch, vLLM и версии GPU-пакетов из отчёта сохранены.
