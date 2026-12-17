"""Render three comparable success outcomes from actual mode and blind-review metrics."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
scores = json.loads((HERE / "results/metrics.json").read_text())["modes"]
speech = json.loads((HERE / "speech/result27.json").read_text())["mode_counts"]
modes = ("reference8", "direct", "bounded")
labels = ("8B, прямой", "27B, прямой", "27B, два этапа")
colors = ("#879395", "#357698", "#a94b38")
names = ("Адрес ещё выбирают", "Адрес выбран", "Опрос NPS")
subtitles = ("Уместно уточнил или подождал", "Записал заявку на этом ходе", "Записал правильный балл")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.65), sharey=True)
fig.subplots_adjust(left=.15, right=.963, bottom=.22, top=.63, wspace=.26)
fig.text(.025,.93,"С черновиком агент чаще ждёт выбора адреса и реже завершает заявку",fontsize=17,weight="bold")
fig.text(.025,.83,"Доля диалогов с указанным исходом. Те же 176 синтетических историй в каждом профиле.",fontsize=10)
for j, ax in enumerate(axes):
    ax.set_title(names[j], fontsize=12, weight="bold", loc="left", pad=20)
    ax.text(0,1.04,subtitles[j],transform=ax.transAxes,fontsize=9,color="#39484b")
    for i, mode in enumerate(modes):
        card = scores[mode]["card"]
        if j == 0:
            s = speech[mode]
            n = sum(cell["n"] for key,cell in card.items() if key.startswith("unknown/"))
            count = s["address_question"] + s["wait_or_compare"]
        elif j == 1:
            cells = [cell for key,cell in card.items() if key.startswith("chosen/")]
            count, n = sum(c["emitted"] for c in cells), sum(c["n"] for c in cells)
        else:
            count, n = scores[mode]["nps"]["correct"], scores[mode]["nps"]["n"]
        pct = 100*count/n
        ax.barh(i,pct,color=colors[i],height=.48)
        ax.text(pct-2,i,f"{count}/{n}",ha="right",va="center",color="white",fontsize=9,weight="bold")
    ax.set_xlim(0,100);ax.set_xticks([0,50,100],["0","50%","100%"])
    ax.set_yticks(range(3),labels);ax.set_ylim(2.6,-.6)
    ax.spines[:].set_visible(False);ax.grid(axis="x",alpha=.22);ax.set_axisbelow(True)
    ax.tick_params(length=0,labelsize=9)
fig.text(.025,.07,"При выбранном адресе измерен факт вызова инструмента. Уместность продолжения продажи зависит от правил продукта.",fontsize=9)
fig.savefig(HERE / "public-outcomes.png", dpi=170, facecolor="white")
