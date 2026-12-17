# Как повторить S02

Все команды выполняются из корня исследовательской ветки. GPU использовался только для открытых весов Qwen и открытых или синтетических данных. Для CPU достаточно Python 3.12 с numpy 2.2.6, scipy 1.15.3 и scikit-learn 1.6.1. Для GPU использовались Python 3.12.3, torch 2.8.0+cu128, transformers 4.51.3, accelerate 1.6.0 и tokenizers 0.21.4. Загружаем Qwen2.5-1.5B-Instruct на revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, blob весов SHA256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`. Полная точность хранения BF16, дополнительная квантизация выключена. В метаданных сохранены GPU, сид, версии и SHA входов. В предупреждении transformers о sliding window фигурирует резервная настройка модели; в сохранённой конфигурации `use_sliding_window=false`.

### Вызвать готовый компонент

```sh
python experiments/transfer/review_reply.py 'Yes, that works.' 'Make it half past eight, please.'
```

Компонент возвращает `keep_candidate` или `clarify` и сигнал, по которому принял решение. На этих примерах результаты — `keep_candidate/none` и `clarify/learned_correction`. В состоянии диалога нужна явная ссылка на предложение, которое сейчас подтверждает пользователь. Метод применим к непосредственному английскому ответу на запрос о конкретном наборе параметров. После `keep_candidate` среда продолжает обычную проверку объекта, версии согласия и обязательных аргументов. После `clarify` показывает актуальные параметры и ждёт подтверждения. Эти два действия требуют разных доказательств: распознать ответ помогает текстовый компонент, право совершить запись определяет приложение.

### Восстановить входы и решения

```sh
for split in pilot transfer replication; do
  python experiments/transfer/sgd.py /tmp/s02-sgd-test "$split" "/tmp/s02-$split.jsonl"
done
R=experiments/results
python experiments/transfer/infer.py /tmp/s02-pilot.jsonl "$R/E01-pilot"
python experiments/transfer/infer.py /tmp/s02-transfer.jsonl "$R/E01-transfer"
python experiments/transfer/infer.py /tmp/s02-replication.jsonl "$R/E01-replication"
python experiments/transfer/infer.py /tmp/s02-replication.jsonl "$R/E01-swapped" --swap-labels
python experiments/transfer/score.py "$R"
python experiments/transfer/replicate.py /tmp/s02-replication.jsonl "$R"
python experiments/transfer/api_audit.py /tmp/s02-sgd-test "$R"

PYTHONPATH=experiments/challenge python experiments/transfer/challenge_model.py pilot "$R/E02-pilot"
PYTHONPATH=experiments/challenge python experiments/transfer/challenge_model.py heldout "$R/E02-heldout"
python experiments/transfer/challenge_score.py "$R/E02-pilot"
python experiments/transfer/challenge_score.py "$R/E02-heldout"

python experiments/transfer/cpu_data.py /tmp/s02-sgd-train-dev
python experiments/transfer/learned_veto.py /tmp/s02-sgd-train-dev "$R/E03-dev"
python experiments/transfer/confident_veto.py /tmp/s02-sgd-train-dev /tmp/s02-sgd-test "$R" ideation/S02/review-phrasing.md
python experiments/transfer/replay_review.py /tmp/s02-sgd-test "$R"
python experiments/transfer/audit_transfer.py /tmp/s02-sgd-train-dev /tmp/s02-sgd-test "$R/E03b-test"
python3 -m unittest discover -s experiments/challenge -v
python3 -m unittest discover -s experiments/challenge_v2 -v
```

Воспроизводить измерения удобнее в отдельном worktree. В командах записи результаты новой копии заменяют одноимённые артефакты. На CPU можно сразу повторить агрегирование сохранённых GPU-предсказаний. Корпус SGD и схема загружаются с закреплённого коммита, лицензия CC BY-SA 4.0, авторы Rastogi et al. (2020). Разметка и будущие API-события используются при выборе и проверке примеров. Код материализует отдельный список разрешённых входов в каждом запросе к модели. [Данные и лицензия](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78)
