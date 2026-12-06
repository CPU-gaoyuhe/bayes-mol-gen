"""Render the reviewed server summaries and the independent local BO baseline."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, INK = "#136c75", "#b85525", "#1b2d3a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "text.color": INK, "axes.labelcolor": INK})


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(ROOT / name, dpi=210, bbox_inches="tight", pad_inches=0.23)
    plt.close(fig)


def scores(server):
    baseline = {(r["oracle"], r["seed"]): float(r["best_ei"])
                for r in read("chembfn/paired.csv") if int(r["budget"]) == 1000}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6))
    fig.subplots_adjust(top=.70, bottom=.17, left=.10, right=.99, wspace=.30)
    fig.text(.03, .95, "Best predicted activity at 1,000 oracle calls", fontsize=18, weight="bold")
    handles = [Line2D([], [], color=c, marker=m, ls="", markersize=8, label=n)
               for c, m, n in [(BLUE, "o", "ChemBFN + BO"), (ORANGE, "D", "GFlowNet")]]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.02,.915), ncol=2, frameon=False)
    for ax, task in zip(axes, ("drd2", "jnk3")):
        rows = sorted((r for r in server if r["oracle"] == task), key=lambda r: int(r["seed"]))
        seeds = [r["seed"] for r in rows]
        bfn = [baseline[task, s] for s in seeds]
        gfn = [float(r["best"]) for r in rows]
        for y, (a, b) in enumerate(zip(bfn+[mean(bfn)], gfn+[mean(gfn)])):
            ax.plot([a,b], [y,y], c="#a6b0b5", lw=1.8, zorder=1)
            for val, c, marker, offset in [(a, BLUE, "o", -14), (b, ORANGE, "D", 8)]:
                ax.scatter(val, y, s=45, color=c, marker=marker, zorder=2)
                ax.annotate(f"{val:.3f}", (val,y), xytext=(0,offset),
                            textcoords="offset points", ha="center", fontsize=9, color=c)
        ax.set(title=task.upper(), xlim=(-.02,1.02), ylim=(3.55,-.55),
               yticks=range(4), yticklabels=seeds+["Mean"], xlabel="Best oracle score")
        ax.axhline(2.5, lw=.7, color="#c8d2d5")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.16)
    save(fig, "server_best_scores.png")


def validity(server):
    chem = {r["model"]: r for r in read("chembfn/chembfn_server.csv")}
    fig, (a,b) = plt.subplots(1,2,figsize=(9.6,4.1),gridspec_kw={"width_ratios":[1,1.2]})
    fig.subplots_adjust(top=.70, bottom=.20, left=.10, right=.98, wspace=.48)
    fig.text(.03,.95,"Validity and uniqueness after sampling",fontsize=18,weight="bold")
    fig.text(.03,.855,"RDKit validity check per run; uniqueness counted within each run.",fontsize=11)
    for i, model in enumerate(("local_reference_recipe","official_zinc15_40m")):
        r=chem[model]
        n,total=int(r["valid"]),int(r["draws"])
        a.bar(i,100*n/total,color=["#a6b0b5",BLUE][i],width=.53)
        a.text(i,100*n/total+2,f"{n}/{total}",ha="center",fontsize=11)
    a.set(title="ChemBFN  |  100 draws",ylim=(0,107),ylabel="Valid samples (%)",
          xticks=[0,1],xticklabels=["Self-trained","Author weights"])
    a.grid(axis="y",alpha=.15); a.set_axisbelow(True)
    matrix=[[int(next(r for r in server if r["oracle"]==t and r["seed"]==s)["unique_valid"])
             for s in ("1000","1001","1002")] for t in ("drd2","jnk3")]
    b.axis("off")
    b.set_title("GFlowNet  |  1,000 draws per run")
    table=b.table(cellText=matrix,colLabels=["1000","1001","1002"],rowLabels=["DRD2","JNK3"],
                  loc="center",cellLoc="center",bbox=[.12,.29,.86,.48])
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e5efef" if row>0 and col>=0 else "white")
    b.text(.55,.80,"Seed",ha="center",transform=b.transAxes,fontsize=10)
    assert all(int(r["valid"])==int(r["draws"])==1000 for r in server)
    b.text(.5,.10,"Unique valid molecules shown above.\nAll six runs produced 1,000 valid samples.",
           ha="center",transform=b.transAxes,fontsize=10)
    save(fig, "server_generation_quality.png")


if __name__ == "__main__":
    rows=read("gflownet/gflownet_server.csv")
    assert len(rows)==6 and all(int(r["calls"])==int(r["budget"])==1000 for r in rows)
    scores(rows)
    validity(rows)
