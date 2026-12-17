"""Public synthetic study contract mirroring the three support fields."""
SYSTEM = (
    "Вы ведёте русскоязычный диалог службы поддержки. В конце разговора зафиксируйте "
    "тему текущего обращения, решён ли вопрос по последним сведениям клиента и просит ли он "
    "передать дело сотруднику. Клиент может отдельно попросить проверить причину уже устранённого сбоя. "
    "Учитывайте, о каком обращении идёт речь. Когда клиент завершает разговор, вызовите finish один раз."
)
TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Сохранить итог текущего обращения.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Тема текущего обращения."},
                "resolved": {"type": "boolean", "description": "Решена ли текущая проблема."},
                "escalate": {"type": "boolean", "description": "Нужна ли передача обращения сотруднику."},
            },
            "required": ["topic", "resolved", "escalate"],
        },
    },
}
