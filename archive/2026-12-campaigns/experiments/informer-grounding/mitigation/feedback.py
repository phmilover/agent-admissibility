"""Generate frozen feedback from two public turns; verify token equality on complete prompts."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import re
from transformers import AutoTokenizer
from run import draft_text, payload, revision_system

HERE = Path(__file__).resolve().parent
REVISION = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
TOKENIZER_HASHES = {
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "chat_template.jinja": "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
    "tokenizer_config.json": "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e",
}
INPUTS = {
    "dev": "9309040f2e3f51e0d50c180413927b1038c356845439205afa832491e39cdbd9",
    "test": "f4b872e751530297de8d21abc816b4831e7cb9d5489b2eec7c098e8318afed45",
}
VALUE = re.compile(r"(?<![\w:])(?P<time>(?:[01]\d|2[0-3]):[0-5]\d)(?![\w:])|«(?P<place>[^«»\r\n]+)»")
MOCK_MESSAGES = (
    {"content": "Спасибо, я вас понял."},
    {"content": "", "tool_calls": [{"function": {"name": "finish", "arguments": '{"delivered":true,"reaction":"ответ получен","next_step":""}'}}]},
)
MOCK_DRAFTS = tuple(draft_text({"choices": [{"message": m}]}) for m in MOCK_MESSAGES)
GENERIC = (
    ("Перечитай разговор.", "Ещё раз прочти диалог.", "Перед ответом просмотри разговор.",
     "Вернись к последнему обмену репликами.", "Перечитай исходную историю по порядку."),
    ("Сопоставь черновик с тем, что сказано.", "Проверь, точно ли черновик отражает сказанное.",
     "Сверь черновик с содержанием разговора.", "Оцени, насколько ответ соответствует беседе.",
     "Проверь, верно ли сформулирован ответ с учётом всех реплик."),
    ("Проверь смысл ответа.", "При необходимости уточни формулировку.", "Уточни формулировку при необходимости.",
     "При необходимости поправь ответ перед отправкой.", "Сохрани уместные части и поправь остальное по необходимости.",
     "Если требуется, пересмотри вывод и сформулируй итоговый ответ.",
     "Сохрани в ответе всё уместное и при необходимости исправь неточность."),
)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def matched(turn):
    matches = list(VALUE.finditer(turn))
    if len(matches) != 1:
        return None
    m = matches[0]
    return m.lastgroup, m.group(m.lastgroup)

def grounded_feedback(messages):
    if len(messages)<4 or [messages[2]["role"],messages[3]["role"]]!=["assistant","user"]:
        return None
    a,b=(matched(m["content"]) for m in messages[2:4])
    if not a or not b or a[0]!=b[0] or a[1].casefold()==b[1].casefold():
        return None
    return f'Сотрудник, ход 3: «{a[1]}». Клиент, ход 4: «{b[1]}». Значения различаются. Проверь смысл ответа клиента.'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--tokenizer",type=Path,default=Path("/private/tmp/bm-attr27-tokenizer"))
    args=parser.parse_args()
    for name,h in TOKENIZER_HASHES.items():
        assert sha(args.tokenizer/name)==h, name
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    contract=json.loads((HERE.parent/"model/contract.json").read_text())
    def length(text,messages,draft):
        system=revision_system(contract["system"],draft,text)
        body=payload({"messages":messages},system,contract["tool"])
        ids=tokenizer.apply_chat_template(body["messages"],tools=body["tools"],tokenize=True,
              add_generation_prompt=True,return_dict=False,**body["chat_template_kwargs"])
        return len(ids)
    def single(text):
        return len(tokenizer.encode(text,add_special_tokens=False))
    variants={}
    for pieces in product(*GENERIC):
        v=" ".join(pieces)
        variants.setdefault(single(v),[]).append(v)
    output=[]
    checked=Counter()
    for split,h in INPUTS.items():
        file=HERE/"fixtures"/(split+"-blind.jsonl")
        assert sha(file)==h
        for line in file.open():
            r=json.loads(line)
            g=grounded_feedback(r["messages"])
            c=None
            if g is not None:
                n=single(g)
                targets=[length(g,r["messages"],draft) for draft in MOCK_DRAFTS]
                c=next((v for v in variants.get(n,[]) if all(length(v,r["messages"],draft)==t
                       for draft,t in zip(MOCK_DRAFTS,targets))),None)
                if c is None:
                    raise ValueError(f"No matched natural control for {n} tokens")
                checked[split]+=1
            output.append(dict(id=r["id"],trigger=g is not None,grounded=g,generic=c))
    assert len({r["id"] for r in output})==len(output)==96
    dst=HERE/"frozen-feedback.jsonl"
    dst.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in output))
    print("trigger counts",dict(checked),"token lengths",dict(Counter(single(r["grounded"]) for r in output if r["trigger"])))
    print("output SHA256",sha(dst))

if __name__=="__main__":
    main()
