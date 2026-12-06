"""在**共同预算**下重算 best / AUC，并显式给出两种 AUC 定义。

为什么要共同预算
----------------
`metrics.json` 里的 `best_so_far_auc = ∫best dx / x_max`，而 `x` 只统计**计费调用**。
实测 PPO 计费 461–487、随机 500 —— 曲线长度不同，两边的 AUC 与 best 不是在同一
预算上取的，直接比不公平。本脚本按每组（oracle, budget）内**所有 run 的最小计费数**
截断后重算。

两种 AUC 定义（**必须显式选一个并全表统一**）
-------------------------------------------
设 `y_1..y_K` 是前 K 次调用后的 best-so-far 序列：

- ``auc_trapz = trapz(y, 1..K) / K``  —— 梯形积分再除以 K。当前 `runner.py` 用的就是这种。
- ``auc_mean  = mean(y_1..y_K)``      —— 逐次调用后 best 的算术平均（矩形法）。

两者相差 ``(y_1 + y_K) / (2K)``，量级不大但**不能混着报告**。
本脚本同时输出，便于对照；正式表只许用其中一种。

完整性断言
----------
旧版在求最小长度时跳过空轨迹、汇总时也跳过 —— 这会掩盖「某配置漏跑或失败」。
本版先做三条断言，任一不满足就整脚本报错退出：

1. 每个 (oracle, budget) 下的配置数 = 预期配置数；
2. 每个 (oracle, budget, config) 的种子集合**恰好**是 1000–1009；
3. 每个 run 的计费轨迹非空。
"""

from __future__ import annotations

import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs_online"

PAT = re.compile(
    r"^A_(?P<kind>ppo_lr[\d.]+_e[\d.]+|rand[\d.]*)_(?P<oracle>drd2|jnk3|gsk3b)_s(?P<seed>\d+)_b(?P<budget>\d+)"
)

EXPECTED_CONFIGS = 7          # 4 个 PPO 配置 + 3 个 σ 基线
EXPECTED_SEEDS = set(range(1000, 1010))


def label(kind: str) -> str:
    if kind.startswith("rand"):
        s = kind[4:]
        return f"rand σ={s or '1'}"
    m = re.match(r"ppo_lr([\d.]+)_e([\d.]+)", kind)
    return f"PPO lr={m.group(1)}" + (" (熵关)" if float(m.group(2)) == 0 else "")


def curve(run_dir: Path) -> tuple[np.ndarray, dict]:
    """返回 (best-so-far 序列含计费 ok 的调用, 事件计数)。

    事件计数用于「预算执行表」：一个方法若吃不满预算，
    要么是候选退化（duplicate/invalid 多），要么是被空闲保护提前终止。
    """
    best, ys = None, []
    tally = {"ok": 0, "invalid": 0, "duplicate": 0, "cached": 0, "failed": 0}
    for line in (run_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        st_ = e.get("status")
        if st_ in tally:
            tally[st_] += 1
        if not e.get("charged"):
            continue
        if st_ == "ok" and e.get("score") is not None:
            best = e["score"] if best is None else max(best, e["score"])
        if best is not None:
            ys.append(best)
    return np.asarray(ys, dtype=float), tally


def collect() -> list[dict]:
    runs = []
    for man in RUNS.glob("A_*/manifest.json"):
        m = json.loads(man.read_text(encoding="utf-8"))
        mt = PAT.match(m["run_id"])
        if not mt:
            continue
        c, tally = curve(man.parent)
        runs.append({
            "kind": mt.group("kind"), "oracle": mt.group("oracle"),
            "seed": int(mt.group("seed")), "budget": int(mt.group("budget")),
            "curve": c, "tally": tally,
        })
    return runs


def assert_complete(runs: list[dict]) -> None:
    groups = defaultdict(list)
    for r in runs:
        groups[(r["oracle"], r["budget"])].append(r)

    problems = []
    for (orc, bud), g in sorted(groups.items()):
        kinds = {r["kind"] for r in g}
        if len(kinds) != EXPECTED_CONFIGS:
            problems.append(f"{orc} B={bud}: 配置数 {len(kinds)} ≠ {EXPECTED_CONFIGS}，实际 {sorted(kinds)}")
        by_kind = defaultdict(set)
        for r in g:
            by_kind[r["kind"]].add(r["seed"])
        for kind, seeds in by_kind.items():
            if seeds != EXPECTED_SEEDS:
                missing = sorted(EXPECTED_SEEDS - seeds)
                extra = sorted(seeds - EXPECTED_SEEDS)
                problems.append(f"{orc} B={bud} {label(kind)}: 种子不完整 缺{missing} 多{extra}")
        empty = [r for r in g if r["curve"].size == 0]
        if empty:
            problems.append(f"{orc} B={bud}: {len(empty)} 个 run 的计费轨迹为空")
    if problems:
        raise SystemExit("[完整性断言失败]\n  " + "\n  ".join(problems))


def main():
    runs = collect()
    assert_complete(runs)
    print(f"完整性断言通过：{len(runs)} 条记录，每个 (oracle, budget) 下 "
          f"{EXPECTED_CONFIGS} 个配置 × 10 个正式种子\n")

    groups = defaultdict(list)
    for r in runs:
        groups[(r["oracle"], r["budget"])].append(r)

    print("共同预算 K（= 组内最小计费数）")
    print(f"{'oracle':<8}{'预算':>5}{'共同K':>7}{'名义B-K':>9}")
    for (orc, bud), g in sorted(groups.items()):
        K = min(len(r["curve"]) for r in g)
        print(f"{orc:<8}{bud:>5}{K:>7}{bud - K:>9}")

    print(f"\n{'='*86}\n表一：预算执行（名义 B 下各方法实际用了多少、最终拿到什么）\n{'='*86}")
    print(f"{'oracle':<7}{'B':>4}{'策略':<20}{'计费均值':>8}{'跑满率':>7}{'invalid':>8}{'duplicate':>10}{'终点best':>10}")
    for (orc, bud), g in sorted(groups.items()):
        by = defaultdict(list)
        for r in g:
            by[r["kind"]].append(r)
        for kind in sorted(by):
            v = by[kind]
            ch = [len(x["curve"]) for x in v]
            inv = [x["tally"]["invalid"] for x in v]
            dup = [x["tally"]["duplicate"] for x in v]
            end = [x["curve"][-1] for x in v]
            full = sum(1 for c in ch if c >= bud) / len(ch)
            print(f"{orc:<7}{bud:>4}{label(kind):<20}"
                  f"{st.mean(ch):>8.0f}{full:>7.0%}{st.mean(inv):>8.1f}{st.mean(dup):>10.1f}"
                  f"{st.mean(end):>10.4f}")

    print(f"\n{'='*86}\n表二：共同调用数（截断到组内最小计费数；**事后敏感性分析**）\n{'='*86}")
    for (orc, bud), g in sorted(groups.items()):
        K = min(len(r["curve"]) for r in g)
        by = defaultdict(list)
        for r in g:
            c = r["curve"][:K]
            auc_trapz = float(np.trapz(c, np.arange(1, K + 1)) / K)
            auc_mean = float(c.mean())
            by[r["kind"]].append((c[-1], auc_trapz, auc_mean))

        print(f"\n--- {orc}  B={bud}  共同 K={K}（截断掉 {bud - K} 次调用，占名义预算 {(bud-K)/bud:.0%}）---")
        print(f"{'策略':<20}{'n':>4}{'best均值':>10}{'AUC(梯形/K)':>14}{'AUC(算术均值)':>14}")
        for kind in sorted(by):
            v = by[kind]
            print(f"{label(kind):<20}{len(v):>4}"
                  f"{st.mean([x[0] for x in v]):>10.4f}"
                  f"{st.mean([x[1] for x in v]):>14.4f}"
                  f"{st.mean([x[2] for x in v]):>14.4f}")

        # 按指标各自指出该 oracle-预算下的最优随机基线（避免「最强随机」标签混用）
        rnd = {k: v for k, v in by.items() if k.startswith("rand")}
        if rnd:
            best_on_best = max(rnd, key=lambda k: st.mean([x[0] for x in rnd[k]]))
            best_on_trapz = max(rnd, key=lambda k: st.mean([x[1] for x in rnd[k]]))
            best_on_mean = max(rnd, key=lambda k: st.mean([x[2] for x in rnd[k]]))
            print(f"\n  随机基线中最优者（按不同指标分别标，勿混用）："
                  f"\n    best 最高   → {label(best_on_best)}"
                  f"\n    AUC(梯形) 最高 → {label(best_on_trapz)}"
                  f"\n    AUC(均值) 最高 → {label(best_on_mean)}")


if __name__ == "__main__":
    main()
