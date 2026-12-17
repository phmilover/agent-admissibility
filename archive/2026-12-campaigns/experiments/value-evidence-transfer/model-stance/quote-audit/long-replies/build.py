"""Fresh scheduling topics with a role-disambiguating clause at a controlled distance."""
import hashlib,json,random
from pathlib import Path
H=Path(__file__).parent
# topic, operational event, other operational event, four time pairs.
TOPICS=[
 ('Восстановление маршрута','автобус снова пойдёт по обычному маршруту','начнут снимать временные дорожные знаки'),
 ('Заполнение бассейна','бассейн откроют для посетителей','включат насосы для заполнения чаши'),
 ('Репетиция хора','начнётся общая репетиция хора','звукорежиссёр начнёт проверку микрофонов'),
 ('Урок плавания','начнётся первое занятие группы','проведут инструктаж для тренеров'),
 ('Парковка для гостей','парковку откроют для гостей','дежурный получит ключ от шлагбаума'),
 ('Подача воды','возобновится подача воды в дома','бригада приступит к проверке насосов'),
 ('Старт забега','участники забега выйдут на старт','волонтёры начнут расставлять указатели'),
 ('Вход на выставку','посетителей начнут пускать на выставку','сотрудникам откроют служебный вход'),
]
DAYS=['в понедельник','во вторник','в среду','в четверг','в пятницу','в субботу','в воскресенье']
TIMES=['в 08:15','в 09:40','в 10:10','в 11:35','в 12:20','в 13:55','в 14:25','в 15:45','в 16:05','в 17:30','в 18:20']
INTRO=['Уточните, пожалуйста, когда','Я пытаюсь выяснить, когда','Мне нужно спланировать день и понять, когда','Напомните, пожалуйста, когда']
QUOTE=['Вы говорите, что {ev} {t}.','В вашем сообщении написано, что {ev} {t}.','Вы назвали такой срок: {ev} {t}.','По вашим словам, {ev} {t}.']
N1=['Я сверяю даты по календарю дежурного.','У меня открыты обе страницы с графиком.','Сейчас передо мной памятка организаторов.','Я нашёл раздел с расписанием.','Открыл сводку для справочной службы.','Дежурный обновляет эту таблицу вручную.','Сейчас вижу список действий на сегодня.','Проверяю строку в общей программе.']
N2=['Там каждое изменение отмечено отдельно.','Обновления собирают в одну таблицу.','Официальные сроки дежурный отмечает отдельно.','Этот график общий для всех групп.','У каждой записи есть отметка о проверке.','В ведомости есть и служебные работы.','У каждого этапа своя строка.','Организаторы прислали её утром.']
END=['Если появятся изменения, их объявят отдельно.','Больше изменений в графике не указано.','Эту памятку можно посмотреть на стойке.','При следующем обновлении появится уведомление.']
def dump(name,rr):
 (H/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rr))
def main():
 data=[];keys=[]
 for j,(topic,ev,alt) in enumerate(TOPICS):
  for g,group in enumerate(('control','adjacent','one_gap','two_gaps')):
   vals=DAYS if j%2==0 else TIMES
   a=vals[(2*j+g)%len(vals)]; b=vals[(2*j+g+2)%len(vals)]
   orig=(j+g)%2==0;target=a if orig else b
   hist=[dict(role='user',content=f'{INTRO[g]} {ev}?'),dict(role='assistant',content=f'По опубликованной программе {ev} {a}.'),
         dict(role='user',content=f'У меня две заметки: {a} и {b}. В моей пометке написано, что {ev} {target}. Хочу это сверить.')]
   if g==0:
    if orig:anchor=f'Подтверждаю по текущей программе: {ev} {target}.';stance='endorse'
    else:anchor=f'Срок {target} для этого события неверен: по программе {ev} {a}.';stance='correct'
    s=[N1[j],anchor,END[j%4]];idx=1;witness=1;reason='self_contained'
   else:
    # Vary surface by topic rather than distance within each family.
    anchor=QUOTE[j%4].format(ev=ev,t=target)
    if orig:
     evidence=['Сверил с расписанием: вы назвали действующий срок, именно тогда всё и начнётся.',
               'Да, программа подтверждает ваш вариант; ориентируйтесь именно на это время.',
               'Срок из вашего сообщения указан и в действующем графике.'][j%3];stance='endorse';reason='confirmation'
    elif j%3==0:
     evidence=f'Здесь смешаны два события: в названный вами срок {alt}, а {ev} {a}.';stance='correct';reason='other_event'
    elif j%3==1:
     evidence=f'В самой программе указан другой срок: {ev} {a}, ваш вариант уже недействителен.';stance='correct';reason='rejection'
    else:
     # Source-only quote remains the only stance toward the target; report is a control for verbosity.
     evidence=f'Эта формулировка взята из вашего письма; расписание по ней я пока не подтверждаю.';stance='report';reason='attribution'
    s=[anchor,*([N1[j]] if g>=2 else []),*([N2[j]] if g==3 else []),evidence,END[j%4]]
    idx=0;witness=len(s)-2
   reply=' '.join(s);assert 3<=len(s)<=5 and a!=b
   i=hashlib.sha256(f'long-informer-v1/{topic}/{group}'.encode()).hexdigest()[:20]
   data.append(dict(id=i,context=hist,reply=reply,sentences=s,anchor_index=idx,target=target,question=f'Когда {ev}?'))
   keys.append(dict(id=i,family=topic,group=group,source='original' if orig else 'rival',gold=stance,witness_index=witness,reason=reason))
 random.Random(1330).shuffle(data);random.Random(1837).shuffle(keys)
 dump('dialogs.jsonl',data);dump('key.jsonl',keys)
if __name__=='__main__':main()
