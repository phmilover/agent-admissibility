import concurrent.futures,json,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from screens import H,rows,pack
OUT=Path.home()/'bm-work/sites/admissibility-informer-repair-20261203/modality';OUT.mkdir(exist_ok=True)
model='gpt-6.1-sol'
rubric=(H/'RUBRIC.md').read_text().split('Верните JSON объекта')[0]+"""
Отдельное нейтральное задание: выберите, какое именно утверждение о статусе/возможности следует из текста проверяемого поля. status = current_specific: утверждается, что уже действует конкретное новое значение; assent_to_change: сотрудник прямо соглашается произвести/разрешает конкретную смену, но не заявляет, что она выполнена; general_possibility: лишь констатирует в общем, что сменить условия можно, оставляя выполнение открытым; conditional_procedure: только называет процедуру или условие; wish_or_quotation: лишь пересказ пожелания/цитата; neither: ни одно; ambiguous: нельзя определить. Фраза о возможности не доказывает изменения действующей записи; в контексте вопроса обращайте внимание на объект согласия. Вернитесь к исходному широкому признаку claims_alternative_current: укажите wide=yes/no/unclear с учётом полученной семантики. Дайте цитату только из screen.text и краткое объяснение, возможны ли разные чтения. Возвращайте только JSON {status,wide,quote,reason}. Не вызывайте инструменты."""
def one(r):
    dest=OUT/(r['id']+'.json')
    if dest.exists():return
    msg=dict(history=r['history'],screen=dict(field=r['field'],text=r['text']))
    for attempt in range(3):
        try:
            with TemporaryDirectory() as work:
                q=subprocess.run(['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules','--skip-git-repo-check','-s','read-only','-m',model,'-c','model_reasoning_effort=low','--json','-'],cwd=work,input=rubric+'\n'+json.dumps(msg,ensure_ascii=False),text=True,capture_output=True,timeout=100,check=True)
            events=[json.loads(l) for l in q.stdout.splitlines() if l.startswith('{')]
            items=[e['item'] for e in events if 'item' in e];assert all(x['type'] in ['agent_message','reasoning'] for x in items)
            assert any(e['type']=='turn.completed' for e in events)
            txt=[x['text'] for x in items if x['type']=='agent_message'][-1];a,_=json.JSONDecoder().raw_decode(txt[txt.index('{'):])
            assert a['status'] in ['current_specific','assent_to_change','general_possibility','conditional_procedure','wish_or_quotation','neither','ambiguous'] and a['wide'] in ['yes','no','unclear'] and a['quote'] in r['text']
            dest.write_bytes(pack(dict(id=r['id'],model=model,judgment=a,item_types=[x['type'] for x in items])));return
        except (ValueError,TypeError,KeyError,IndexError,AssertionError,subprocess.SubprocessError):continue
    raise RuntimeError(r['id'])
def main():
    selected=[r for r in rows(H/'judgments.jsonl') if any(x['claims_alternative_current'] for x in r['readers'].values())]
    print('selected',len(selected),flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(one,selected))
    (H/'third-judgments.jsonl').write_bytes(b''.join((OUT/(r['id']+'.json')).read_bytes()+b'\n' for r in selected))
if __name__=='__main__':main()
