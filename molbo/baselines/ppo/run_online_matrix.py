"""在线对照矩阵的批量驱动：λ 到位后一条命令跑完整列。

为什么要这个
------------
`run_control.py` 一次跑一个 run。正式的在线对照是
「3 方法 × 2 预算 × 10 seed = 60 个 run」，逐个敲命令既容易漏也容易错。
本模块按 `configs/A_ppo.yaml` 的 `online_controls` 段把整张表跑完，
并支持：

- **断点续跑**：已有合法 `manifest.json` 的 run 直接跳过；
- **λ 守卫**：vp_ei 的 λ 缺失时**整批拒绝**，不跑一半再停；
- **dry-run**：先看清楚要跑多少、跑多久，再决定；
- **失败隔离**：单个 run 失败不中断整批，最后汇总失败清单。

网格（来自 A_ppo.yaml，可用 CLI 覆盖）::

    oracle   = drd2            # 组长 v1.1 §6：在线对照只覆盖 DRD2
    methods  = random, ei, vp_ei
    budgets  = 100, 500
    seeds    = pilot 0-4 / formal 1000-1009
    n_rounds = 10

用法::

    python -m molbo.baselines.ppo.run_online_matrix --dry-run          # 看计划
    python -m molbo.baselines.ppo.run_online_matrix --stage pilot      # 预跑 30 个
    python -m molbo.baselines.ppo.run_online_matrix --stage formal     # 正式 60 个
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

from molbo.baselines.ppo import run_control  # noqa: E402

CONFIG = ROOT / "configs" / "A_ppo.yaml"
LAMBDA = ROOT / "configs" / "vp_ei_lambda.json"

# 与 configs/A_ppo.yaml 对齐的默认值；读不到 yaml 时用这些
DEFAULTS = {
    "oracle": "drd2",
    "methods": ["random", "ei", "vp_ei"],
    "budgets": [100, 500],
    "n_rounds": 10,
    "n_candidates": 2000,
    "pilot_seeds": [0, 1, 2, 3, 4],
    "formal_seeds": list(range(1000, 1010)),
}


def load_defaults() -> dict:
    """从 A_ppo.yaml 读网格；读不到就用 DEFAULTS（并明确告知）。"""
    if not CONFIG.is_file():
        print(f"[提示] 找不到 {CONFIG}，使用内置默认网格", file=sys.stderr)
        return dict(DEFAULTS)
    try:
        import yaml
    except Exception:
        print("[提示] 未装 pyyaml，使用内置默认网格", file=sys.stderr)
        return dict(DEFAULTS)
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}
    grid = dict(DEFAULTS)
    oc = raw.get("online_controls") or {}
    if oc.get("oracle"):
        grid["oracle"] = str(oc["oracle"]).lower()
    if oc.get("methods"):
        # yaml 里写的是展示名（LSBO-EI-online 等），映射回 run_control 的方法名
        named = {"lsbo-ei-online": "ei", "ei": "ei", "ucb-online": "ucb", "ucb": "ucb",
                 "vp-ei-online": "vp_ei", "vp_ei": "vp_ei",
                 "random-online": "random", "random": "random"}
        grid["methods"] = [named.get(str(m).lower(), str(m).lower()) for m in oc["methods"]]
    b = raw.get("budget") or {}
    if b.get("levels"):
        grid["budgets"] = [int(x) for x in b["levels"]]
    if b.get("n_rounds"):
        grid["n_rounds"] = int(b["n_rounds"])
    d = raw.get("decoding") or {}
    if d.get("n_candidates"):
        grid["n_candidates"] = int(d["n_candidates"])
    s = raw.get("seeds") or {}
    if s.get("pilot"):
        grid["pilot_seeds"] = [int(x) for x in s["pilot"]]
    if s.get("formal"):
        grid["formal_seeds"] = [int(x) for x in s["formal"]]
    return grid


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="在线对照矩阵批量驱动")
    p.add_argument("--stage", choices=("pilot", "formal"), default="pilot")
    p.add_argument("--oracle", default=None)
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--budgets", type=int, nargs="+", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--n-rounds", type=int, default=None)
    p.add_argument("--candidates", type=int, default=None)
    p.add_argument("--out", default=str(ROOT / "runs_online"))
    p.add_argument("--lambda-path", default=str(LAMBDA))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--stop-after", type=int, default=None, help="跑 N 个就停（调试用）")
    return p


def plan(a) -> list[dict]:
    g = load_defaults()
    oracle = a.oracle or g["oracle"]
    methods = a.methods or g["methods"]
    budgets = a.budgets or g["budgets"]
    seeds = a.seeds or (g["pilot_seeds"] if a.stage == "pilot" else g["formal_seeds"])
    n_rounds = a.n_rounds or g["n_rounds"]
    cand = a.candidates or g["n_candidates"]

    out_root = Path(a.out)
    cells = []
    for seed in seeds:
        for budget in budgets:
            for m in methods:
                tag = f"A_ctrl_{oracle}_{m}_s{seed}_b{budget}"
                cells.append({
                    "method": m, "oracle": oracle, "seed": int(seed),
                    "budget": int(budget), "n_rounds": int(n_rounds),
                    "n_candidates": int(cand),
                    "out": out_root / tag, "run_id": tag,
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


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    cells = plan(a)

    need_lambda = any(c["method"] == "vp_ei" for c in cells)
    missing_lambda = need_lambda and not Path(a.lambda_path).is_file()
    if missing_lambda and a.dry_run:
        print(
            f"[警告] {a.lambda_path} 不存在；实际执行时会被拒绝。"
            "下面只显示计划。",
            file=sys.stderr,
        )
    elif missing_lambda:
        print(
            f"[拒绝执行] {a.lambda_path} 不存在，但网格里有 vp_ei。\n"
            "  λ 一变整列作废（组长 §3），所以整批拒绝而不是跳过 vp_ei 跑其余。\n"
            "  若只想跑非 vp_ei 的部分，用 --methods random ei 显式指定。",
            file=sys.stderr,
        )
        return 2

    todo = [c for c in cells if not done(c)]
    skipped = len(cells) - len(todo)
    print(f"[计划] stage={a.stage} 共 {len(cells)} 个 run | 已完成跳过 {skipped} | 待跑 {len(todo)}")
    if a.dry_run:
        for c in todo[:20]:
            print(f"    {c['run_id']}")
        if len(todo) > 20:
            print(f"    ... 其余 {len(todo) - 20} 个")
        return 0

    failed, ran = [], 0
    t0 = time.time()
    for i, c in enumerate(todo, 1):
        if a.stop_after and ran >= a.stop_after:
            print(f"[停止] 已跑 {ran} 个（--stop-after）")
            break
        argv = [
            "--method", c["method"], "--oracle", c["oracle"],
            "--budget", str(c["budget"]), "--n-rounds", str(c["n_rounds"]),
            "--candidates", str(c["n_candidates"]), "--seed", str(c["seed"]),
            "--backbone", "vae", "--ckpt", str(ROOT / "ckpt" / "vae_l56.pt"),
            "--lambda-path", a.lambda_path, "--out", str(c["out"]),
        ]
        t = time.time()
        try:
            rc = run_control.main(argv)
        except SystemExit as exc:  # run_control 用 SystemExit(str) 表达业务错误
            code = exc.code
            rc = code if isinstance(code, int) else (0 if code is None else 1)
        except Exception as exc:  # 单个失败不中断整批
            print(f"  [异常] {c['run_id']}: {type(exc).__name__}: {exc}")
            rc = 1
        if rc != 0:
            failed.append(c["run_id"])
            print(f"[{i}/{len(todo)}] {c['run_id']} 失败 rc={rc}")
        else:
            ran += 1
            print(f"[{i}/{len(todo)}] {c['run_id']} ok ({time.time() - t:.1f}s)")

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
