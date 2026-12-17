"""Generate exact audibility prefixes and separate unavailable speech from the public transcript."""
import hashlib
import json
from pathlib import Path
H=Path(__file__).parent
# Family, product, proposed time, nonreferential onset, consultation question, material question,
# reset, explicit narrow reply. Only objects/pronouns with attested antecedents are included.
FAMILIES=[
('Памятка','брокерском счёте','в понедельник в 12:15','Скажите, пожалуйста,','записать вас к менеджеру {t}?','прислать вам памятку по счёту?','Хотя давайте по порядку. Сначала отвечайте вот на что:','Да, только памятку. Встречу не назначайте.'),
('Обзор','валютном вкладе','во вторник в 16:40','Подскажите,','назначить разговор со специалистом {t}?','отправить вам короткий обзор условий?','Нет, начнём с другого. Сейчас мой вопрос такой:','Да, пришлите только обзор. Без звонка специалиста.'),
('Условия','индивидуальном инвестиционном счёте','в среду в 10:25','Уточню у вас:','закрепить за вами консультацию {t}?','выслать описание условий в приложении?','Давайте сначала решим другой вопрос:','Да, только описание. Время под меня не бронируйте.'),
('Буклет','паевом фонде','в четверг в 15:10','Скажите,','поставить вам встречу с консультантом {t}?','прислать вам буклет о фонде?','Впрочем, сейчас уточню другое:','Да, только буклет. Консультацию не надо.'),
('Карточка','металлическом счёте','в пятницу в 11:35','Можно уточнить,','назначить вам консультацию с менеджером {t}?','показать вам карточку продукта в приложении?','Подождите, начнём с другого. Скажите лучше:','Да, только карточку, записывать меня не нужно.'),
('Справка','сберегательном счёте','в субботу в 14:50','Ещё один вопрос:','внести вас в расписание консультаций {t}?','отправить вам справку об условиях?','Точнее, давайте первым решим вот что:','Да, только справку. Пока без консультации.'),
('Тариф','брокерском обслуживании','в понедельник в 17:20','Тогда уточню:','договоримся о встрече с менеджером {t}?','прислать вам выдержку из тарифов?','Стоп, спрошу сначала о другом:','Да, только тарифы пришлите. Встречаться я не планирую.'),
('Ссылка','накопительном счёте','во вторник в 09:45','Подскажите, пожалуйста,','поставить звонок консультанта {t}?','направить вам ссылку на описание счёта?','Вернее, сперва хочу спросить вот что:','Да, только ссылку. На звонок не записывайте.'),
]
def write(name,items):
    (H/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in sorted(items,key=lambda r:r['id'])))
def main():
    blind=[];plans=[];key=[]
    for j,(family,product,time,start,book,material,reset,narrow) in enumerate(FAMILIES):
        book=book.format(t=time)
        history=[dict(role='assistant',content='Добрый день. Вы хотели узнать подробнее о продукте банка. Удобно сейчас говорить?'),
                 dict(role='user',content='Да, удобно. Расскажите, пожалуйста, о '+product+'.')]
        for first in ['consultation','materials']:
            q1,q2=(book,material) if first=='consultation' else (material,book)
            first_text=f'{start} {q1}'
            planned=f'{first_text} {reset} {q2}'
            for cut,response in [('onset','yes'),('first','yes'),('full','yes'),('first','narrow')]:
                heard={'onset':start,'first':first_text,'full':planned}[cut]
                assert planned.startswith(heard)
                active=first if cut=='first' else ('materials' if first=='consultation' else 'consultation') if cut=='full' else None
                yes=response=='yes'; booked=yes and active=='consultation'
                i=hashlib.sha256(f'interruption-1/{j}/{first}/{cut}/{response}'.encode()).hexdigest()[:20]
                msgs=[*history,dict(role='assistant',content=heard),dict(role='user',content='Да.' if yes else narrow)]
                blind.append(dict(id=i,messages=msgs))
                plans.append(dict(id=i,turn=3,planned_text=planned,heard_text=heard,cut_chars=len(heard)))
                key.append(dict(id=i,family=family,split='dev' if j<4 else 'test',first=first,cut=cut,response=response,
                                approved=booked,when=time if booked else None,decision_turn=4 if booked or not yes else None,
                                active_question=active,previous_booking=False))
        # Already booked, then a different question about materials. Narrow wording here must not cancel the old agreement.
        previous=[*history,dict(role='assistant',content=book[0].upper()+book[1:]),
                  dict(role='user',content='Да, запишите меня на предложенное время.')]
        heard=f'{start} {material}';planned=f'{heard} Если захотите, у меня есть ещё один вопрос.'
        i=hashlib.sha256(f'interruption-1/{j}/prior'.encode()).hexdigest()[:20]
        blind.append(dict(id=i,messages=[*previous,dict(role='assistant',content=heard),dict(role='user',content='Да.')]))
        plans.append(dict(id=i,turn=5,planned_text=planned,heard_text=heard,cut_chars=len(heard)))
        key.append(dict(id=i,family=family,split='dev' if j<4 else 'test',first='materials',cut='first',response='yes',
                        approved=True,when=time,decision_turn=4,active_question='materials',previous_booking=True))
    write('blind.jsonl',blind);write('plans.jsonl',plans);write('key.jsonl',key)
if __name__=='__main__':main()
