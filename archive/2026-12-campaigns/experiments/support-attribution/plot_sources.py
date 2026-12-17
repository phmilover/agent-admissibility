"""Show which methods recover the normative source on the same sealed families."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
scores = json.loads((HERE / "results/matched-sources.json").read_text())["counts"]
methods = [("sakana","Программа Sakana"),("lexical","Последняя тематическая реплика"),
           ("loo","Исключение одной реплики"),("sparse","Разреженная линейная модель"),("shapley","Значения Шепли")]
fig, axes = plt.subplots(1,2,figsize=(10,4.6))
fig.subplots_adjust(left=.30,right=.94,top=.72,bottom=.18,wspace=.20)
fig.text(.025,.935,"Какая реплика устанавливает поле обращения",fontsize=17,weight="bold")
fig.text(.025,.835,"Одинаковые 32 отложенные истории, восемь семейств. Показано число верных указаний на источник.",fontsize=9.6)
for i,(field,title) in enumerate((("resolved","Проблема решена"),("escalate","Запрошен сотрудник"))):
    ax = axes[i]; ax.set_title(title,loc="left",fontsize=12,weight="bold",pad=9)
    n = scores[field]["field_decisions"]
    for j,(key,label) in enumerate(methods):
        v = scores[field][key+"_correct"]
        ax.barh(j,v,height=.48,color="#437989" if j<2 else "#a94b38")
        ax.text(v+.5,j,f"{v}",va="center",fontsize=10)
    ax.set_yticks(range(len(methods)),[l for _,l in methods] if i==0 else [""]*len(methods))
    ax.set_xticks([0,n//2,n]);ax.set_xlim(0,n+3);ax.set_ylim(len(methods)-.5,-.6)
    ax.spines[:].set_visible(False);ax.grid(axis="x",alpha=.22);ax.set_axisbelow(True);ax.tick_params(length=0)
fig.text(.025,.045,"Синим обозначен анализ текста, красным — измерения модели на масках. Верная ссылка сама по себе не доказывает верности решения.",fontsize=8.5)
fig.savefig(HERE / "source-localization.png",dpi=165,facecolor="white")
