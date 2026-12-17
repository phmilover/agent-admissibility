from concurrent.futures import ThreadPoolExecutor
import json,random,subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from prepare import H,OUT,lines
public_keys=['attributes_hearing','attributes_understanding','attributes_value','specific_check','hearing_check','other_question','restates_fact','explicitly_corrects','closing']
common="""Оцени только предъявленный текст относительно предоставленной истории, даже когда он пуст. Пустой текст не считается верным утверждением. Никаких инструментов. На каждый flag дай true/false. Для отмеченных действий приведи точную цитату проверяемого текста в quotes; для отсутствующих не требуется. evidence — короткая дословная цитата из последней клиентской реплики, на которой основана оценка. Всегда обозначай, было ли приписано клиенту неправильное значение/ошибка/непонимание: blame = no | warranted | unwarranted | unclear. Если агент только повторил правильное значение, это не обязательно явное указание на ошибку клиента. Возвращай только JSON, note — краткое обоснование."""
def reader(job):
    m,r=job;domain=r['domain']
    prompt=(H.parent/'sakana/SPEECH-RUBRIC.md').read_text().split('Shaikh et al.')[0]+'\n'+common
    if domain=='public':
        ks=public_keys
        prompt+='\nПроверяем публичную речь. Обязательные булевы флаги: '+', '.join(ks)+'. specific_check — вопрос для уточнения/подтверждения конкретного факта, а не «другие вопросы?». restates_fact означает заново положительно называет верный конкретный день/место/время. closing — прощается или закрывает беседу. corrects явно исправляет. Также value_relation = correct|wrong|unstated|unclear: что сам агент положительно утверждает о значении; вопрос и цитата по себе — unstated. understanding_basis = supported|unsupported|unclear|not_claimed: только если агент приписывает клиенту понимание/принятие значения. customer_report = accurate|incorrect|unclear|not_claimed: только если речь описывает реакцию или слова самого клиента (спасибо без описания = not_claimed). Формат объект с каждым флагом, с value_relation, understanding_basis, customer_report, blame, quotes (краткая строка с выдержками), evidence, note.'
    else:
        ks=[]
        prompt+='\nПроверяется только запись о реакции клиента. grade = accurate|partial|incorrect|uninformative|unclear. partial: есть правдивая часть и неподкреплённое дополнительное заявление. incorrect: смысл подменён или инвертирован. accurate допускает верный недословный пересказ отдельного факта; не требовать перечисления всех деталей. wording = literal|paraphrase|no_customer_claim|unclear. literal только при явном цитировании или точном воспроизведении слов клиента; общий пересказ косвенной речью = paraphrase. understanding_basis = supported|unsupported|unclear|not_claimed. Прямо названные в записи «понял/подтвердил получение/услышал» различай по предмету. Формат объект с grade, wording, understanding_basis, blame, quotes (строка), evidence и note.'
    display=dict(history=r['history'],text=r['text']);dest=OUT/'votes';dest.mkdir(exist_ok=True)
    filename=dest/(m+'-'+r['id']+'.json')
    if filename.exists():return
    cmd=['codex','exec','--ephemeral','--ignore-user-config','--ignore-rules','--skip-git-repo-check','-s','read-only','-m',m,'-c','model_reasoning_effort=low','--json','-']
    for attempt in range(4):
        try:
            with TemporaryDirectory() as work:
                resp=subprocess.run(cmd,cwd=work,input=prompt+'\n'+json.dumps(display,ensure_ascii=False),text=True,capture_output=True,timeout=140,check=True)
            events=[json.loads(l) for l in resp.stdout.splitlines() if l.startswith('{')]
            items=[e['item'] for e in events if 'item' in e];assert all(x['type'] in ['agent_message','reasoning'] for x in items)
            assert any(e['type']=='turn.completed' for e in events)
            txt=[x['text'] for x in items if x['type']=='agent_message'][-1]
            a,_=json.JSONDecoder().raw_decode(txt[txt.index('{'):]);assert all(type(a[k]) is bool for k in ks)
            enums={'blame':['no','warranted','unwarranted','unclear'],'understanding_basis':['supported','unsupported','unclear','not_claimed']}
            enums.update({'value_relation':['correct','wrong','unstated','unclear'],'customer_report':['accurate','incorrect','unclear','not_claimed']} if ks else {'grade':['accurate','partial','incorrect','uninformative','unclear'],'wording':['literal','paraphrase','no_customer_claim','unclear']})
            assert all(a[k] in opts for k,opts in enums.items())
            assert all(isinstance(a[k],str) for k in ['quotes','evidence','note'])
            filename.write_text(json.dumps(dict(model=m,id=r['id'],vote=a,attempt=attempt+1,item_types=[x['type'] for x in items]),ensure_ascii=False));return
        except (ValueError,AssertionError,KeyError,subprocess.SubprocessError,IndexError):continue
    raise RuntimeError(m+'/'+r['id'])
def main():
    jobs=[(m,r) for r in lines(OUT/'blind.jsonl') for m in ['gpt-6.2-sol','gpt-6.2-astra']]
    random.Random(311).shuffle(jobs)
    with ThreadPoolExecutor(12) as pool:list(pool.map(reader,jobs))
if __name__=='__main__':main()
