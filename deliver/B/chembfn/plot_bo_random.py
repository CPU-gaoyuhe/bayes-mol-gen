"""Plot paired ChemBFN search trajectories from lossless best-score change points."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "bo_random_changes.csv"
SEEDS = (1000, 1001, 1002)
TASKS = ("drd2", "jnk3")
METHODS = ("ei", "random")
X = np.arange(1, 1001)


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def extract(root):
    changes = []
    for task in TASKS:
        for seed in SEEDS:
            initial = []
            for method in METHODS:
                rows = read(root / f"seed{seed}/{task}_{method}_trace.csv")
                np.testing.assert_array_equal([int(r["call"]) for r in rows], X)
                best = np.array([float(r["best"]) for r in rows])
                np.testing.assert_array_equal(np.maximum.accumulate([float(r["score"]) for r in rows]), best)
                initial.append([(r["pool_row"], r["score"]) for r in rows[:10]])
                for i in np.flatnonzero(np.r_[True, np.diff(best) != 0]):
                    changes.append([task, seed, method, int(X[i]), float(best[i])])
            if initial[0] != initial[1]:
                raise ValueError(f"Initial observations differ: {task} {seed}")
    with DATA.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["oracle","seed","method","call","best"])
        writer.writerows(changes)


def curves():
    events = read(DATA)
    result = {}
    for task in TASKS:
        for seed in SEEDS:
            for method in METHODS:
                points = [r for r in events if (r["oracle"], int(r["seed"]), r["method"]) == (task, seed, method)]
                calls = np.array([int(r["call"]) for r in points])
                best = np.array([float(r["best"]) for r in points])
                if calls[0] != 1 or calls[-1] > X[-1] or np.any(np.diff(calls) <= 0) or np.any(np.diff(best) <= 0):
                    raise ValueError(f"Invalid change points: {task} {seed} {method}")
                result[task, seed, method] = best[np.searchsorted(calls, X, side="right") - 1]
    for row in read(HERE / "paired.csv"):
        b, seed, task = int(row["budget"]), int(row["seed"]), row["oracle"]
        ei, rand = (result[task,seed,m][:b] for m in METHODS)
        np.testing.assert_array_equal(ei[:10], rand[:10])
        np.testing.assert_allclose([ei[-1], rand[-1], (ei-rand).mean()],
                                   [float(row[c]) for c in ("best_ei", "best_random", "delta_auc")],
                                   rtol=0, atol=1e-12)
    return result


def plot(data):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":7.4, "axes.labelsize":7.5,
        "axes.titlesize":9.2, "axes.titleweight":"bold", "axes.linewidth":.6,
        "axes.spines.top":False, "axes.spines.right":False, "xtick.major.width":.55,
        "ytick.major.width":.55, "xtick.major.size":3, "ytick.major.size":3,
        "legend.fontsize":7, "legend.frameon":False, "pdf.fonttype":42, "ps.fonttype":42})
    colors = ["#0072B2", "#C65D18"]
    seed_colors = ["#649895", "#9485AD", "#A58871"]
    seed_lines = ["-", "--", ":"]
    fig, axes = plt.subplots(2, 2, figsize=(183/25.4, 133/25.4), sharex=True)
    fig.subplots_adjust(left=.106, right=.976, bottom=.15, top=.854, wspace=.35, hspace=.48)
    legend = [Line2D([], [], color=c, lw=1.7, ls=ls, label=name)
              for c,ls,name in zip(colors, ["-", "--"], ["GP–EI", "Random"])]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.092,.986), ncol=2,
               columnspacing=1.5, handlelength=2.7)
    for col, task in enumerate(TASKS):
        top, bottom = axes[:,col]
        ei, rand = (np.array([data[task,s,m] for s in SEEDS]) for m in METHODS)
        for vals,c,ls in zip([ei,rand], colors, ["-","--"]):
            top.step(X, vals.mean(axis=0), where="post", c=c, ls=ls, lw=1.6)
        top.set(title=task.upper(), ylim=(0,max(ei.mean(axis=0)[-1],rand.mean(axis=0)[-1])*1.12))
        top.set_ylabel("Mean best score")
        diffs = ei-rand
        bottom.axhline(0, color="#68727B", lw=.65, zorder=0)
        for i in range(len(SEEDS)):
            bottom.step(X, diffs[i], where="post", c=seed_colors[i], ls=seed_lines[i], lw=.9)
        bottom.step(X, np.median(diffs,axis=0), where="post", c="#18242B", lw=1.5)
        bottom.set_ylabel("Best-score difference\n(GP–EI minus Random)")
        bottom.set_xlabel("Oracle calls (log scale)")
        bottom.yaxis.set_major_formatter(FuncFormatter(lambda v,_: "0" if abs(v)<1e-10 else f"{v:+.2f}"))
        for r,ax in enumerate((top,bottom)):
            ax.set_xscale("log")
            ax.set_xlim(10,1000)
            ax.xaxis.set_major_locator(FixedLocator([10,20,50,100,200,500,1000]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:g}"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.text(-.20,1.06,"abcd"[2*r+col],transform=ax.transAxes,
                    weight="bold",fontsize=11,va="bottom")
    seeds = [Line2D([], [], color=c, ls=ls, lw=1, label=str(s))
             for c,ls,s in zip(seed_colors,seed_lines,SEEDS)]
    seeds.append(Line2D([],[],color="#18242B",lw=1.5,label="Paired median"))
    fig.legend(handles=seeds,loc="lower center",bbox_to_anchor=(.51,.009),ncol=4,
               handlelength=2.7,columnspacing=1.7)
    for ext in ("png","pdf"):
        fig.savefig(HERE / f"bo_vs_random.{ext}", dpi=420, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--traces",type=Path,help="Optional archived run directory to rebuild change points")
    args=parser.parse_args()
    if args.traces:
        extract(args.traces)
    plot(curves())
