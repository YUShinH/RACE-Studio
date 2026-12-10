"""Run from the repository root after the README experiment commands."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
out=Path(__file__).parent
def read(run,file):
    with open(f"runs/{run}/{file}.csv",encoding="utf8") as f:
        return list(csv.DictReader(f))
rows=read("race","orders")
rng=np.random.default_rng(7506)
idx=rng.integers(0,100,(10000,5,100))
def delta(base,metric):
    a={}
    for r in rows:
        if r["policy"] in ("race",base):
            key=int(r["level"])-1,int(r["seed"])-7506
            a[key]=a.get(key,0)+float(r[metric])*(1 if r["policy"]=="race" else -1)
    x=np.array([a[k] for k in sorted(a)]).reshape(5,100)
    draws=x[np.arange(5)[None,:,None],idx].sum((1,2))/1500
    return np.round([x.sum()/1500,*np.quantile(draws,[.025,.975])],4)
for b in ("independent","no-risk","shortest","no-sensing"):
    print(b,delta(b,"loss"),delta(b,"success"),delta(b,"edits"))
cont=read("continual","orders")
for seed in sorted({r["seed"] for r in cont}):
    print(seed,[round(np.mean([float(r["loss"]) for r in cont if r["seed"]==seed and r["mode"]==m]),3) for m in ("fixed","lifetime","recent")])
plt.rcParams.update({"font.size":8,"font.family":"DejaVu Sans","pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
c=read("continual","curves")
fig,ax=plt.subplots(figsize=(3.45,1.95))
for m,label,col,ls in [("actual","True rate","#212d38","--"),("fixed","Fixed","#788fa4",":"),("lifetime","Lifetime","#ad540d","-."),("recent","Discounted","#007868","-")]:
    ys=[100*float(r["actual" if m=="actual" else "trust"]) for r in c if r["device"]=="A" and r["mode"]==("fixed" if m=="actual" else m)]
    ax.plot(range(1,151),ys,ls,color=col,lw=1.4,label=label,drawstyle="steps-post" if m=="actual" else "default")
ax.set(xlim=(1,150),xticks=[1,25,51,75,101,125,150],xlabel="Shift",ylabel="Scanner A accuracy (%)",ylim=(58,101))
ax.axvspan(51,101,color="#f5eadb",zorder=-1)
ax.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,.99),frameon=False,fontsize=7.5)
fig.subplots_adjust(left=.17,right=.96,top=.74,bottom=.24)
fig.savefig(out/"drift.pdf")
fig,ax=plt.subplots(figsize=(3.45,2.05))
r=read("race","metrics")
for m,label,col,marker in [("race","Joint model","#007868","o"),("independent","Independent","#ad540d","s"),("vote","Majority vote","#415c84","^")]:
    a=[x for x in r if x["policy"]==m and x["level"]!="all"]
    y=[100*(1-float(x["success"])) for x in a]
    print(m,y)
    ax.plot(range(1,6),y,marker=marker,color=col,lw=1.4,ms=4,label=label)
ax.set(xticks=range(1,6),xlabel="Workload level",ylabel="Incorrect orders (%)")
ax.grid(axis="y",alpha=.23)
ax.legend(frameon=False,fontsize=7.3)
fig.subplots_adjust(left=.16,right=.96,top=.97,bottom=.23)
fig.savefig(out/"levels.pdf")
