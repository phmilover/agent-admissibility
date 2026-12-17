"""Render business-facing counts at frozen thresholds for the same 320 dialogues."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
balanced = json.loads((here / "metrics.json").read_text())
routed = json.loads((here.parent / "conditional-review/sealed-metrics.json").read_text())["test"]


def numbers(row):
    return [row["caught_stale"], row["false_hold"], row["false_allow_synthetic_foil"]]


items = [
    ("Обучение только на поправках", numbers(routed["normalized_baseline_ungated"])),
    ("Условный пересмотр", numbers(routed["normalized_baseline_routed"])),
    ("Условный пересмотр\nс внутренними признаками", numbers(routed["normalized_plus_internals_routed"])),
    ("Смешанное обучение", numbers(balanced["normalized"]["test"])),
    ("Смешанное обучение\nс внутренними признаками", numbers(balanced["normalized_internal"]["test"])),
]
fig, axes = plt.subplots(1, 3, figsize=(11.9, 4.7))
fig.subplots_adjust(left=.285, right=.985, bottom=.22, top=.73, wspace=.16)
fig.text(.032,.93,"Когда стоит пересматривать аргумент вызова",fontsize=21,weight="bold",color="#15252d")
fig.text(.032,.858,"Независимый тест SGD   ·   160 поправок и 160 подтверждений   ·   заранее зафиксированные пороги",
         fontsize=11,color="#3e535c")
titles = ["Обнаружено устаревших\nзначений после поправки", "Ошибочно остановлено\nверных подтверждений",
          "Пропущено неверных\nподстановок"]
for j, ax in enumerate(axes):
    ax.set_title(titles[j],fontsize=10.4,loc="left",pad=12,weight="bold")
    for i, (name, counts) in enumerate(items):
        v = counts[j]
        ax.barh(i, v, height=.42, color=["#237b74","#a24b49","#a24b49"][j],zorder=2)
        ax.text(v+2,i,str(v),va="center",fontsize=10,color="#26343a")
    ax.set_ylim(len(items)-.45,-.55)
    ax.set_xlim(0,177)
    ax.set_xticks([0,80,160])
    ax.tick_params(axis="both",length=0,labelsize=9,colors="#42545a")
    ax.set_yticks(range(len(items)),[n for n,_ in items] if j==0 else [""]*len(items))
    ax.grid(axis="x",color="#dce2e5",lw=.8,zorder=0)
    ax.spines[:].set_visible(False)
fig.text(.032,.075,"Каждая колонка имеет знаменатель 160. Неверные подстановки после подтверждений созданы искусственно.",
         fontsize=10,color="#3e535c")
fig.savefig(here/"product-outcomes.png",dpi=160,facecolor="white")
