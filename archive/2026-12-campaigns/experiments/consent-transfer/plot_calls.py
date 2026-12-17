"""Render held-out native finish actions by final address state and earlier exchange."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("metrics",type=Path)
p.add_argument("output",type=Path)
args=p.parse_args()
test=json.loads(args.metrics.read_text())["test"]
n=test["families"]
arms=[("accept","Принял услугу"),("decline","Отказался от услуги"),
      ("neutral","Подтвердил получение\nинформации"),("short","Без обсуждения")]
fig,axes=plt.subplots(1,2,figsize=(10.2,3.8))
fig.subplots_adjust(left=.215,right=.97,top=.69,bottom=.18,wspace=.10)
fig.suptitle("Когда агент завершил заявку",x=.025,y=.975,ha="left",weight="bold",fontsize=17)
fig.text(.025,.85,f"В каждом условии одни и те же {n} отложенных семейств. Менялся разговор перед выбором адреса.",fontsize=10)
for j,(ax,state,title,color) in enumerate(zip(axes,("unknown","chosen"),("Адрес ещё не выбран","Адрес выбран"),("#ad5447","#307d76"))):
    ax.set_title(title,loc="left",fontsize=12,weight="bold",pad=10)
    for i,(arm,_) in enumerate(arms):
        cell=test["cells"][state+"/"+arm]
        assert cell["n"]==n
        count=cell["native_finish"]
        ax.barh(i,count,color=color,height=.45,zorder=2)
        ax.text(count+n*.025,i,str(count),va="center",fontsize=10)
    ax.set_xlim(0,n*1.14)
    ax.set_ylim(len(arms)-.46,-.54)
    ax.set_xticks([0,n//2,n])
    ax.set_yticks(range(len(arms)),[label for _,label in arms] if j==0 else [""]*len(arms))
    ax.tick_params(length=0,labelsize=9.5,colors="#344b55")
    ax.grid(axis="x",color="#dce4e7",linewidth=.75)
    ax.spines[:].set_visible(False)
fig.text(.025,.045,"Слева любой вызов преждевременен. Справа показан факт вызова; корректность его полей оценивалась отдельно.",fontsize=9.2)
fig.savefig(args.output,dpi=160,facecolor="white")
