"""PPO 全量网格的分析：分 oracle 总表 / 配对比较 / 指标一致性 / lr 敏感性 / 熵对照。

输出五块：
1. 分 oracle 的总表（每个策略 × 预算）
2. 配对比较（各 PPO 配置 vs σ=1.6 随机）
3. best_value 与 best_so_far_auc 的一致性
4. lr 敏感性（三个 lr 的排序是否因 oracle 而变）
5. 熵对照（entropy=0 vs 0.01）

⚠ 口径警告：本脚本的 ``best_so_far_auc`` 直接取 ``metrics.json`` 里的原值，
其分母是**各 run 自身的计费长度**（实测 461–487，而名义预算是 500）。
因此：

- 本脚本的数字**只能在同一 run 内部纵向读**（如"某配置随预算怎么变"），
- **禁止**用它做跨方法比较 —— 不同方法的计费长度不同，AUC 不在同一预算上。

要做跨方法比较请用 :mod:`molbo.baselines.ppo.common_budget`：
它把组内所有 run 截断到共同计费数 K，再重算 best 与 AUC。
两者结论不一致时，以 ``common_budget`` 为准（它是事后敏感性分析，须标注"事后"）。
"""

from __future__ import annotations

import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs_online"
PAT = re.compile(
    r"^A_(?P<kind>ppo_lr[\d.]+_e[\d.]+|rand[\d.]*)_(?P<oracle>drd2|jnk3|gsk3b)_s(?P<seed>\d+)_b(?P<budget>\d+)"
)


def collect():
    rows = []
    for man in RUNS.glob("A_*/manifest.json"):
        m = json.loads(man.read_text(encoding="utf-8"))
        if m["seed"] < 1000:
            continue  # 只要正式种子
        mt = PAT.match(m["run_id"])
        if not mt:
            continue
        d = man.parent
        met = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        led = [json.loads(x) for x in (d / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        ok = sum(1 for e in led if e.get("status") == "ok")
        inv = sum(1 for e in led if e.get("status") == "invalid")
        rows.append({
            "kind": mt.group("kind"),
            "oracle": mt.group("oracle"),
            "seed": int(mt.group("seed")),
            "budget": int(mt.group("budget")),
            "best": met.get("best_value"),
            "auc": met.get("best_so_far_auc"),
            "charged": met.get("charged"),
            "validity": ok / (ok + inv) if ok + inv else float("nan"),
        })
    return rows


def label(kind: str) -> str:
    if kind.startswith("rand"):
        s = kind[4:]
        return f"rand σ={s or '1.0'}"
    m = re.match(r"ppo_lr([\d.]+)_e([\d.]+)", kind)
    lr, e = m.group(1), float(m.group(2))
    return f"PPO lr={lr}" + (" (熵关)" if e == 0 else "")


def main():
    rows = collect()
    if not rows:
        print("没有数据")
        return
    oracles = sorted({r["oracle"] for r in rows})
    budgets = sorted({r["budget"] for r in rows})

    print(f"共 {len(rows)} 条记录 | oracle={oracles} | budget={budgets}\n")

    # ---------- 1 总表 ----------
    for orc in oracles:
        print(f"\n{'='*78}\nORACLE = {orc}\n{'='*78}")
        print(f"{'策略':<20}{'预算':>5}{'n':>4}{'best均值':>10}{'best中位':>10}{'auc均值':>10}{'合法率':>8}{'charged':>8}")
        for bud in budgets:
            groups = defaultdict(list)
            for r in rows:
                if r["oracle"] == orc and r["budget"] == bud:
                    groups[r["kind"]].append(r)
            for kind in sorted(groups):
                g = groups[kind]
                print(f"{label(kind):<20}{bud:>5}{len(g):>4}"
                      f"{st.mean([x['best'] for x in g]):>10.4f}"
                      f"{st.median([x['best'] for x in g]):>10.4f}"
                      f"{st.mean([x['auc'] for x in g]):>10.4f}"
                      f"{st.mean([x['validity'] for x in g]):>8.3f}"
                      f"{st.mean([x['charged'] for x in g]):>8.0f}")

    # ---------- 2 配对 ----------
    print(f"\n{'='*78}\n配对比较：PPO 各配置 − rand σ=1.6（同 oracle / 同预算 / 同 seed）\n{'='*78}")
    for orc in oracles:
        for bud in budgets:
            base = {r["seed"]: r for r in rows
                    if r["oracle"] == orc and r["budget"] == bud and r["kind"] == "rand1.6"}
            if not base:
                continue
            for kind in sorted({r["kind"] for r in rows
                                if r["oracle"] == orc and r["budget"] == bud and r["kind"].startswith("ppo")}):
                cur = {r["seed"]: r for r in rows
                       if r["oracle"] == orc and r["budget"] == bud and r["kind"] == kind}
                common = sorted(set(cur) & set(base))
                if not common:
                    continue
                db = [cur[s]["best"] - base[s]["best"] for s in common]
                da = [cur[s]["auc"] - base[s]["auc"] for s in common]
                w = sum(1 for x in db if x > 1e-9)
                l = sum(1 for x in db if x < -1e-9)
                t = len(db) - w - l
                print(f"  {orc:<7} B={bud:<4} {label(kind):<20} n={len(common)} "
                      f"best 中位差={st.median(db):+.4f} 胜/平/负={w}/{t}/{l} | auc 中位差={st.median(da):+.4f}")

    # ---------- 3 best vs auc ----------
    print(f"\n{'='*78}\nbest_value 与 best_so_far_auc 的一致性"
          f"（AUC 分母为各 run 自身计费长度，禁止跨方法比较）\n{'='*78}")
    for orc in oracles:
        for bud in budgets:
            sub = [r for r in rows if r["oracle"] == orc and r["budget"] == bud]
            if len(sub) < 5:
                continue
            b = [x["best"] for x in sub]
            a = [x["auc"] for x in sub]
            rho = spearmanr(b, a).statistic if len(set(a)) > 1 else float("nan")
            cb = st.stdev(b) / st.mean(b) if st.mean(b) else float("nan")
            ca = st.stdev(a) / st.mean(a) if st.mean(a) else float("nan")
            print(f"  {orc:<7} B={bud:<4} n={len(sub):>3} Spearman={rho:+.3f}  best CV={cb:.2f}  auc CV={ca:.2f}")

    # ---------- 4 lr 敏感性 ----------
    print(f"\n{'='*78}\nlr 敏感性：三个 lr 在各 oracle 上的 best 均值（B=500）\n{'='*78}")
    print(f"{'oracle':<8}" + "".join(f"{'lr='+x:>12}" for x in ("3e-4", "3e-2", "1e-1")) + f"{'最优 lr':>12}")
    for orc in oracles:
        vals = {}
        for lr in ("3e-4", "3e-2", "1e-1"):
            g = [r["best"] for r in rows
                 if r["oracle"] == orc and r["budget"] == 500 and r["kind"] == f"ppo_lr{float(lr):g}_e0.01"]
            vals[lr] = st.mean(g) if g else float("nan")
        best_lr = max(vals, key=lambda k: (vals[k] if vals[k] == vals[k] else -1))
        print(f"{orc:<8}" + "".join(f"{vals[lr]:>12.4f}" for lr in ("3e-4", "3e-2", "1e-1")) + f"{best_lr:>12}")

    # ---------- 5 熵对照 ----------
    print(f"\n{'='*78}\n熵对照：lr=1e-1，entropy_coef 0.01 vs 0（B=500）\n{'='*78}")
    for orc in oracles:
        for kind, name in ((f"ppo_lr0.1_e0.01", "熵开 (0.01)"), (f"ppo_lr0.1_e0", "熵关 (0)")):
            g = [r for r in rows if r["oracle"] == orc and r["budget"] == 500 and r["kind"] == kind]
            if g:
                print(f"  {orc:<7} {name:<12} n={len(g)} best={st.mean([x['best'] for x in g]):.4f} "
                      f"auc={st.mean([x['auc'] for x in g]):.4f} 合法率={st.mean([x['validity'] for x in g]):.3f}")


if __name__ == "__main__":
    main()
