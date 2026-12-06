"""Audit the exported trajectories and draw paired best-so-far gain curves."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def report(out):
    cfg = json.loads((out / "comparison.json").read_text())
    paired = {(r["oracle"], int(r["seed"]), int(r["budget"])): r
              for r in read_rows(out / "paired.csv")}
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.4), sharex="col", constrained_layout=True)
    for col, oracle in enumerate(cfg["oracle_md5"]):
        ax = axes[1, col]
        deltas = []
        absolute = {"random": [], "ei": []}
        scores_seen = {}
        for seed in cfg["seeds"]:
            d = out / f"seed{seed}"
            pool = (d / "pool.smi").read_bytes()
            assert hashlib.sha256(pool).hexdigest() == json.loads((d/"pool.json").read_text())["pool_sha256"]
            smiles = pool.decode().splitlines()
            traces = {}
            for arm in ["random", "ei"]:
                rows = read_rows(d / f"{oracle}_{arm}_trace.csv")
                calls = [int(r["call"]) for r in rows]
                ids = [int(r["pool_row"]) for r in rows]
                assert calls == list(range(1, max(cfg["budgets"])+1))
                assert len(set(ids)) == len(rows)
                assert all(smiles[i] == r["smiles"] for i,r in zip(ids, rows))
                for row in rows:
                    label = float(row["score"])
                    assert scores_seen.setdefault(row["smiles"], label) == label
                best = np.maximum.accumulate([float(r["score"]) for r in rows])
                np.testing.assert_array_equal(best, [float(r["best"]) for r in rows])
                traces[arm] = (rows, best)
                absolute[arm].append(best)
            n = cfg["initial"]
            assert traces["random"][0][:n] == traces["ei"][0][:n]
            gain = traces["ei"][1] - traces["random"][1]
            for b in cfg["budgets"]:
                recorded = paired[oracle, seed, b]
                np.testing.assert_allclose(float(recorded["delta_best"]), gain[b-1], atol=1e-12)
                np.testing.assert_allclose(float(recorded["delta_auc"]), gain[:b].mean(), atol=1e-12)
            deltas.append(gain)
            ax.step(calls, gain, where="post", alpha=.45, lw=.9, label=f"seed {seed}")
        ax.step(calls, np.median(deltas, axis=0), where="post", color="black", lw=1.6, label="paired median")
        ax.axhline(0, color="grey", lw=.7)
        ax.axvspan(1, n, color="grey", alpha=.12)
        ax.set(xlabel="Oracle calls", ylabel="Best score: EI minus random")
        ax.legend(frameon=False, fontsize=8)
        top = axes[0, col]
        for arm, color in [("ei", "#216869"), ("random", "#a66035")]:
            top.step(calls, np.mean(absolute[arm], axis=0), where="post", color=color,
                     label="GP-EI" if arm == "ei" else "Random")
        top.axvspan(1, n, color="grey", alpha=.12)
        top.set(title=oracle.upper(), ylabel="Mean best score")
        top.legend(frameon=False)
    fig.savefig(out / "paired_gain.png", dpi=180)
    plt.close(fig)
    summary = read_rows(out / "summary.csv")
    pools = [json.loads((out / f"seed{s}/pool.json").read_text()) for s in cfg["seeds"]]
    if all("draws" in p for p in pools):
        lines = [
            "ChemBFN 候选池上，贝叶斯优化相对随机选点的配对增益",
            "",
            "作者权重 zinc15_40m.pt；固定模型，无微调。每个种子独立生成候选池。",
            "池内先按 RDKit 解析并用规范 SMILES 去重，然后才开始评分。",
            f'每个任务的两种方法共享初始样本及其标签，前 {cfg["initial"]} 次调用计入预算。',
            "EI 顺序查询，使用 Morgan 二值指纹和 Tanimoto 核高斯过程。随机策略无放回。",
            "评分为 TDC 模型预测；预算按每个方法分别记账。低预算是同一轨迹的前缀。",
            "",
            "种子   生成次数   有效数   去重入池数   生成采样步数",
            *[f'{p["seed"]:>4}   {p["draws"]:>8}   {p["valid"]:>6}   {p["unique"]:>10}   {p["sampling_steps"]:>12}' for p in pools],
            "",
            f'下表为 {len(pools)} 个种子内先配对再汇总的结果。',
            "终点增益 = EI 的最佳得分 − 随机的最佳得分；胜数只统计严格大于零。",
            "曲线增益 = 从第 1 次至第 B 次调用的历史最佳得分差的算术平均。",
            "oracle  B     EI终点均值  随机终点均值   终点增益均值  终点增益中位数  胜/平/负   曲线增益均值",
        ]
        for r in summary:
            wins, ties = int(r["wins_best"]), int(r["ties_best"])
            losses = int(r["pairs"]) - wins - ties
            lines.append(f'{r["oracle"]:5} {int(r["budget"]):4d}    {float(r["mean_best_ei"]):.5f}      '
                         f'{float(r["mean_best_random"]):.5f}      {float(r["mean_delta_best"]):+.5f}      '
                         f'{float(r["median_delta_best"]):+.5f}      {wins}/{ties}/{losses}      {float(r["mean_delta_auc"]):+.5f}')
        lines += ["", "这批结果只比较同一 ChemBFN 池内的选点策略。VAE + BO 的差异需要另外配套评估。",
                  "固定池大小会影响高预算饱和程度。小样本种子统计仅作描述。"]
        (out / "结果.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print("Verified both arms, all initial labels, calls, pool hashes and paired gains.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    report(parser.parse_args().out)
