"""PPO-latent 正式网格的批量驱动（对应分工表任务 2/3）。

与 `run_online_matrix.py` 的分工
--------------------------------
- 在线对照（LSBO-EI / VP-EI / Random）→ `run_online_matrix.py`，**选点器**换策略；
- PPO-latent → 本文件，**策略自己学**（`PPOLatentPolicy`）。

两者共用同一个 `OnlineRunner`、同一个 VAE 骨干、同一份记账与断点恢复，
差别只在第 5 个参数（policy）。

网格（来自 `configs/A_ppo.yaml`，可用 CLI 覆盖）
-----------------------------------------------
    oracles  = drd2, jnk3, gsk3b        # PMO 标量奖励
    budgets  = 100, 500
    seeds    = pilot 0-4 / formal 1000-1009
    n_rounds = 10
    n_candidates = 2000
    latent_dim   = 56

阶段
----
- `pilot`：oracles=[drd2]，seeds 0–4      → 10 run（联调）
- `half` ：oracles=[drd2]，seeds 1000–1009 → **20 run**（分工表任务 2，12/10）
- `full` ：oracles=全部，seeds 1000–1009   → 60 run（任务 3，12/12）

候选数与选点规则（**与在线对照不同，且不同是有意的**）
------------------------------------------------------
PPO 这条路径**没有选点器**，runner 的流程是：

1. `policy.propose(n_candidates)` 从 `N(mu, sigma)` iid 采样潜向量；
2. `backbone.decode` 解成 SMILES；
3. `scorer.score_batch(smiles, limit=quota)` **按采样顺序**取前 `quota` 条记分。

所以第 3 步之后没被读到的候选是**纯浪费**。实测：`n_candidates=2000` 与 `30`
在同一个 seed 上得到**逐位相同**的轨迹（`best = 0.048121103996643176`），
因为前 `quota` 条之后的东西从未被评价过。故此处默认 `n_candidates = 3 * quota`
（留出非法/批内重复的余量），而不是沿用配置里的 2000。

**为什么是「按顺序取前 quota」而不是「取概率最高的 quota 条」**：
后者是贪心利用，会让「训练分布 ≠ 采样分布」，破坏 PPO 的 on-policy 假设。
iid 采样后取任意固定位置的前 quota 条是无偏的，这是标准做法。

对照 `run_control.py`（在线对照）：那里有选点器，`--candidates` 保持 2000 ——
候选集是「被排序的搜索空间」，砍到 quota 会让采集函数退化成随机。

用法::

    python -m molbo.baselines.ppo.run_ppo_matrix --stage half --dry-run
    python -m molbo.baselines.ppo.run_ppo_matrix --stage half
    python -m molbo.baselines.ppo.run_ppo_matrix --stage half --policy random   # 同机制随机基线
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

from molbo.baselines.ppo.policy import PPOLatentPolicy, RandomLatentPolicy  # noqa: E402
from molbo.baselines.ppo.run_control import PklOracle  # noqa: E402
from molbo.baselines.ppo.runner import OnlineRunner  # noqa: E402
from molbo.baselines.ppo.vae_backbone import load_backbone  # noqa: E402

CONFIG = ROOT / "configs" / "A_ppo.yaml"
CKPT = ROOT / "ckpt" / "vae_l56.pt"

DEFAULTS = {
    "oracles": ["drd2", "jnk3", "gsk3b"],
    "budgets": [100, 500],
    "n_rounds": 10,
    "n_candidates": 2000,
    "latent_dim": 56,
    "pilot_seeds": [0, 1, 2, 3, 4],
    "formal_seeds": list(range(1000, 1010)),
}

STAGE_ORACLES = {"pilot": ["drd2"], "half": ["drd2"], "full": None}


def load_defaults() -> dict:
    g = dict(DEFAULTS)
    if not CONFIG.is_file():
        return g
    try:
        import yaml
    except Exception:
        return g
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}
    o = raw.get("oracle") or {}
    if o.get("names"):
        g["oracles"] = [str(x).lower() for x in o["names"]]
    b = raw.get("budget") or {}
    if b.get("levels"):
        g["budgets"] = [int(x) for x in b["levels"]]
    if b.get("n_rounds"):
        g["n_rounds"] = int(b["n_rounds"])
    d = raw.get("decoding") or {}
    if d.get("n_candidates"):
        g["n_candidates"] = int(d["n_candidates"])
    p = raw.get("policy") or {}
    if p.get("latent_dim"):
        g["latent_dim"] = int(p["latent_dim"])
    s = raw.get("seeds") or {}
    if s.get("pilot"):
        g["pilot_seeds"] = [int(x) for x in s["pilot"]]
    if s.get("formal"):
        g["formal_seeds"] = [int(x) for x in s["formal"]]
    return g


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PPO-latent 网格批量驱动")
    p.add_argument("--stage", choices=("pilot", "half", "full"), default="half")
    p.add_argument("--oracles", nargs="+", default=None)
    p.add_argument("--budgets", type=int, nargs="+", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--n-rounds", type=int, default=None)
    p.add_argument("--candidates", type=int, default=None)
    p.add_argument("--latent-dim", type=int, default=None)
    p.add_argument("--ckpt", default=str(CKPT))
    p.add_argument("--pkl-dir", default=str(ROOT / "oracle"))
    p.add_argument("--out", default=str(ROOT / "runs_online"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--std-init", type=float, default=1.0)
    p.add_argument("--entropy-coef", type=float, default=0.01,
                   help="熵奖励系数；0 = 关掉熵奖励，用于分离「学到 mu」与「采样更宽」")
    p.add_argument("--rand-std", type=float, default=1.0,
                   help="--policy random 时的采样标准差（用于匹配 PPO 训练后的 sigma）")
    p.add_argument("--policy", default="ppo", choices=("ppo", "random"),
                   help="random = 同机制随机基线（同 runner、同 n_candidates、无选点器）")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--stop-after", type=int, default=None)
    return p


def plan(a) -> list[dict]:
    g = load_defaults()
    stage_orc = STAGE_ORACLES[a.stage]
    oracles = a.oracles or stage_orc or g["oracles"]
    budgets = a.budgets or g["budgets"]
    seeds = a.seeds or (g["pilot_seeds"] if a.stage == "pilot" else g["formal_seeds"])
    n_rounds = a.n_rounds or g["n_rounds"]
    latent = a.latent_dim or g["latent_dim"]
    # 「每轮解码 2,000 候选」已由组长作废（改 per_round_quota）。
    # 且 score_batch(limit=quota) 是**按顺序取前 quota 个**——多解出来的全是白解。
    # 实测：n_candidates=2000 与 30 得到逐位相同的轨迹，只差耗时。
    # 取 quota 的 3 倍，留出非法/批内重复的余量。
    cand = a.candidates or max(3 * (max(budgets) // n_rounds), 30)
    out_root = Path(a.out)

    cells = []
    for seed in seeds:
        for budget in budgets:
            for orc in oracles:
                if a.policy == "ppo":
                    # lr 与 entropy 都进 run_id：不同配置必须是不同目录，否则互相覆盖
                    kind = f"ppo_lr{a.lr:g}_e{a.entropy_coef:g}"
                else:
                    kind = f"rand{a.rand_std:g}"
                tag = f"A_{kind}_{orc}_s{seed}_b{budget}"
                cells.append({
                    "oracle": orc, "seed": int(seed), "budget": int(budget),
                    "n_rounds": int(n_rounds),
                    "n_candidates": int(a.candidates) if a.candidates
                    else max(3 * (int(budget) // int(n_rounds)), 30),
                    "latent_dim": int(latent), "out": out_root / tag, "run_id": tag,
                })
    return cells


def done(cell: dict) -> bool:
    man = cell["out"] / "manifest.json"
    if not man.is_file():
        return False
    try:
        m = json.loads(man.read_text(encoding="utf-8"))
    except Exception:
        return False
    return m.get("status") == "ok" and int(m.get("budget", -1)) == cell["budget"]


def run_cell(cell: dict, a) -> int:
    if not Path(a.ckpt).is_file():
        raise SystemExit(f"缺 VAE 权重：{a.ckpt}")
    backbone = load_backbone(a.ckpt, latent_dim=cell["latent_dim"])
    # E2 上 make_oracle('drd2') 会 ModuleNotFoundError（无 tdc），必须直读 pkl
    oracle = PklOracle(cell["oracle"], Path(a.pkl_dir))
    policy = (
        PPOLatentPolicy(
            latent_dim=cell["latent_dim"], seed=cell["seed"], epochs=a.epochs,
            lr=a.lr, std_init=a.std_init, entropy_coef=a.entropy_coef,
        )
        if a.policy == "ppo"
        else RandomLatentPolicy(latent_dim=cell["latent_dim"], std=a.rand_std)
    )
    runner = OnlineRunner(
        backbone, oracle, policy, cell["out"],
        run_id=cell["run_id"],
        oracle_name=cell["oracle"],
        seed=cell["seed"],
        budget=cell["budget"],
        n_candidates=cell["n_candidates"],
        n_rounds=cell["n_rounds"],
        note="PPO-latent 正式网格；候选来自 VAE 先验采样",
    )
    runner.run()
    return 0


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    cells = plan(a)
    todo = [c for c in cells if not done(c)]
    skipped = len(cells) - len(todo)
    print(f"[计划] stage={a.stage} 共 {len(cells)} 个 run | 已完成跳过 {skipped} | 待跑 {len(todo)}")
    if a.dry_run:
        for c in todo[:20]:
            print(f"    {c['run_id']}  (n_rounds={c['n_rounds']}, cand={c['n_candidates']})")
        if len(todo) > 20:
            print(f"    ... 其余 {len(todo) - 20} 个")
        return 0

    failed, ran = [], 0
    t0 = time.time()
    for i, c in enumerate(todo, 1):
        if a.stop_after and ran >= a.stop_after:
            print(f"[停止] 已跑 {ran} 个（--stop-after）")
            break
        t = time.time()
        try:
            run_cell(c, a)
            ran += 1
            print(f"[{i}/{len(todo)}] {c['run_id']} ok ({time.time() - t:.1f}s)")
        except Exception as exc:
            failed.append(c["run_id"])
            print(f"[{i}/{len(todo)}] {c['run_id']} 失败：{type(exc).__name__}: {exc}")
        sys.stdout.flush()

    dt = time.time() - t0
    print(f"\n完成 {ran} 个，失败 {len(failed)} 个，耗时 {dt / 60:.1f} 分钟")
    if failed:
        print("失败清单：")
        for r in failed:
            print("  - " + r)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
