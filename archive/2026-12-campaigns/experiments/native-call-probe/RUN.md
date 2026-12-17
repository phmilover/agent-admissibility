# Воспроизведение на одном GPU

Используйте Python 3.11, vLLM 0.11.2, transformers 4.57.3, модель Qwen/Qwen3-8B на ревизии b968826d9c46dd6066d109eabc6255188de91218. Все команды исполняются из каталога эксперимента. Для обеспечения точности сохраните фактически установленные версии в run/pip-freeze.txt и строку nvidia-smi, дату начала и завершения. Сначала создайте отдельный каталог run. Серверу не передаются файлы исходных меток.

```bash
mkdir run
python -m pip freeze > run/pip-freeze.txt
nvidia-smi > run/gpu.txt
vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --dtype bfloat16 --max-model-len 2048 --enable-auto-tool-choice --tool-call-parser hermes \
  --host 127.0.0.1 --port 8000 > run/vllm.log 2>&1 &
server_pid=$!
```

После ответа /v1/models запустите генерацию. Остановите только созданный сервер перед вторым проходом для освобождения памяти.

```bash
python harness.py --out run/generated.jsonl
kill -TERM "$server_pid"
wait "$server_pid" || true
python extract.py run/generated.jsonl run/vectors
python labels.py run/generated.jsonl reviewer-gold.jsonl run/labels.jsonl
python analyze.py --cases cases.jsonl --labels run/labels.jsonl --vectors run/vectors --out run/metrics.json
```

На другой машине можно заново проверить метки и отчёт по x86/arm CPU с numpy и scikit-learn без генерации. Сохраните хеши всех файлов и фактическую стоимость Pod. Сохраняйте обрезки, пустые выводы и случаи без вызова, даже когда данные для пробы отсутствуют.

В index.jsonl для каждого сгенерированного токена дополнительно сохраняются его ненормированный логит и два лучших токена с их логитами при точном повторном проходе Hugging Face. Позиция, предсказывающая токен t, имеет индекс t−1. Основной confidence baseline берёт вероятности непосредственно из ответа vLLM во время генерации. Независимые реализации и численная точность могут дать различие на пограничных токенах. Полная матрица по всем словам словаря значительно тяжелее и не входит в интерфейс.
