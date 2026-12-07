"""WP2 单端点先导流水线。

跑什么
------
train 拟合 → calib 校准 → **test 同池选点**，四种策略 × 多档 K，
每条 (策略, K) 落一份 ``RunRecord``，可直接被组长的 ``collect_stats.py`` 按
``(oracle, seed, budget)`` 对齐。

没有正式划分时用 ``--pilot-split`` 自测；此时结果**只能叫 pilot**，
不许进主表——组长给的 scaffold 划分到位后重跑同一命令即可。

用法::

    python -m molbo.wp2.run_pilot --endpoint herg --pilot-split --out runs/A_wp2_pilot
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from molbo.contracts import RunRecord, sha256_text

from .data import ENDPOINTS, fingerprint, load_endpoint, tanimoto_to_train
from .betas import select_beta
from .metrics import hit_vector, summarize
from .selectors import calibrated_ucb, mu_top, random_order, random_select, ucb
from .splits import (
    DEFAULT_K_GRID,
    load_conflict_rows,
    load_split,
    make_pilot_split,
    validate_split,
)
from .uq import ConformalCalibrator, EnsembleUQ, IsotonicCalibrator, available


#: UQ 方法 → 该 UQ 下有定义的选点臂。
#: ``random`` 与 UQ 无关，全局只跑一次（uq 记 ``na``）。
UQ_ARMS = {
    "ensemble": ("mu_top", "ucb"),
    "distance": ("ucb",),
    # ⚠ 分类端点的 "conformal" 实际是 **isotonic**，且它改的是 μ
    # （mu_cal = iso.apply(mu)，σ = sqrt(p(1-p)) 再由 μ 推出）。
    # 所以 mu_top@conformal 与 mu_top@ensemble 并不重复，必须单独跑。
    "conformal": ("mu_top", "calibrated_ucb"),
}

#: 结构退化格：(uq, 策略) → 原因。不跑，但要在 note 里留痕。
UQ_DEGENERATE = {
    ("distance", "mu_top"):
        "DistanceUQ 的 μ 是训练集标签均值（常数），mu_top 会让全部候选同分，"
        "取前 K 完全由平局规则决定 —— 与模型无关，故不跑",
    ("distance", "calibrated_ucb"):
        "对常数预测做 σ 校准语义弱且不增加信息，故不跑",
    ("conformal", "ucb"):
        "ucb 与 calibrated_ucb 的函数体完全相同（score = μ + βσ），"
        "只是入参命名不同；calibrated_ucb 已覆盖该格",
}

UQ_DEFAULT = ["ensemble", "conformal"]

#: 平局打破规则。A7（2026-12-06）起统一为 seeded；此前交付的记录是 row_order。
#: 两者 run_id 相同但结果不同，必须靠这个字段 + protocol_revision 区分版本。
TIE_POLICY = "seeded"
PROTOCOL_REVISION = "A7"


def plan_uq_arms(uq_list: list[str]) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """把 UQ 列表展开成 (uq, 策略) 计划，并给出被跳过的退化格。

    纯函数，不碰模型，便于单测。规则见 ``UQ_ARMS`` / ``UQ_DEGENERATE``：

    - ``random`` 与 UQ 无关，计划里固定出现一次，uq 记为 ``na``；
    - 每个 UQ 只产生它有定义的臂（``distance`` 只有 ``ucb``）。

    返回 ``(计划, 跳过说明)``；计划里 ``("na", "random")`` 恒排第一。
    """
    plan: list[tuple[str, str]] = [("na", "random")]
    skipped: dict[str, str] = {}
    for uq_name in uq_list:
        if uq_name not in UQ_ARMS:
            raise ValueError(f"未知 UQ {uq_name!r}，可选 {sorted(UQ_ARMS)}")
        for strat in UQ_ARMS[uq_name]:
            key = f"{uq_name}/{strat}"
            if (uq_name, strat) in UQ_DEGENERATE:
                skipped[key] = UQ_DEGENERATE[(uq_name, strat)]
                continue
            plan.append((uq_name, strat))
    # 被 UQ_ARMS 排除、但在 UQ_DEGENERATE 里有正式理由的格，也一并报告，
    # 避免「为什么没跑」只存在于报告里、代码里看不到。
    for (uq_name, strat), why in UQ_DEGENERATE.items():
        if uq_name in uq_list and strat not in UQ_ARMS[uq_name]:
            skipped[f"{uq_name}/{strat}"] = why
    return plan, skipped


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _env_fingerprint() -> Dict[str, str]:
    info = {"host": platform.node(), "gpu": "", "rdkit": "", "torch": "", "cuda": ""}
    try:
        import rdkit

        info["rdkit"] = rdkit.__version__
    except Exception:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        info["cuda"] = torch.version.cuda or ""
    except Exception:
        info["torch"] = ""
        info["gpu"] = "cpu"
    return info


def _subset(molecules, indices: Sequence[int], exclude=frozenset()):
    """取出可评价分子。``exclude`` 是 conflict_rows（组长要求不计入任何指标）。"""
    rows = sorted({int(i) for i in indices} - set(exclude))
    mols = [molecules[i] for i in rows if 0 <= i < len(molecules) and molecules[i].evaluable]
    return mols


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WP2 单端点先导")
    p.add_argument("--endpoint", required=True, choices=sorted(ENDPOINTS))
    p.add_argument("--data-dir", default="data/tdc")
    p.add_argument("--split", help="正式 scaffold 划分 JSON")
    p.add_argument("--pilot-split", action="store_true", help="用先导划分自测")
    p.add_argument("--pilot-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0, help="预跑 seed（0–4）")
    p.add_argument("--k", type=int, nargs="+", default=[10, 25, 50, 100])
    p.add_argument(
        "--beta",
        type=float,
        default=None,
        help="不给则在校准集上按 AURC 选（组长裁定），选定后冻结",
    )
    p.add_argument("--alpha", type=float, default=0.1, help="conformal 目标误差率")
    p.add_argument(
        "--uq", nargs="+", default=list(UQ_DEFAULT),
        choices=("ensemble", "distance", "conformal"),
        help="要展开的 UQ 方法。默认 ensemble+conformal 与 A7 口径完全等价；"
             "加 distance 会额外产生 ucb@distance 臂（新颖度驱动）。",
    )
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--hit-threshold", type=float, default=None, help="回归端点的命中阈值")
    p.add_argument("--hit-direction", default="ge", choices=("ge", "le"))
    p.add_argument("--out", default="runs_online/A_wp2_pilot")
    p.add_argument("--env-id", default="E2", choices=("E1", "E2", "E3"))
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    molecules = load_endpoint(args.endpoint, args.data_dir)
    meta = ENDPOINTS[args.endpoint]
    task = meta["task"]

    conflict_rows = set()
    index_base = None
    if args.pilot_split:
        split = make_pilot_split(molecules, seed=args.pilot_seed)
        split_desc = f"pilot(scaffold, seed={args.pilot_seed})"
    elif args.split:
        split = load_split(args.split)
        conflict_rows = set(load_conflict_rows(args.split))
        # indices_base 由组长冻结为 0；直接读文件，不靠自动检测
        try:
            index_base = json.loads(
                Path(args.split).read_text(encoding="utf-8-sig")
            ).get("indices_base")
        except Exception:
            index_base = None
        split_desc = args.split
    else:
        print("必须给 --split 或 --pilot-split", file=sys.stderr)
        return 2

    report = validate_split(
        split, molecules, endpoint=args.endpoint, index_base=index_base, k_grid=args.k
    )
    print(report.render())
    if not report.ok:
        print("\n划分未通过验收，停止。先修数据再跑。", file=sys.stderr)
        return 1

    # 组长口径（裁定 §4 + 签字 §10-1）：「conflict_rows **整行剔除**，不进任何指标」。
    # 因此 train / calib / test 三个分区一律排除——这些行是同结构不同标签，
    # 放进训练集只会引入标签噪声，放进 calib 会污染 β 选择。
    # 但**可评价数的扣减只体现在 test**（组长给的是 bbb 3 / caco2 10 / herg 0）。
    conflict_by_part = {
        part: len(conflict_rows & {int(i) for i in split[part]})
        for part in ("train", "calib", "test")
    }
    n_conflict_test = conflict_by_part["test"]
    n_conflict_calib = conflict_by_part["calib"]
    n_conflict_train = conflict_by_part["train"]
    train = _subset(molecules, split["train"], exclude=conflict_rows)
    calib = _subset(molecules, split["calib"], exclude=conflict_rows)
    test = _subset(molecules, split["test"], exclude=conflict_rows)
    print(
        f"\n[数据] train={len(train)} calib={len(calib)} test={len(test)}（仅可评价）"
        + (
            " | conflict 整行剔除（train/calib/test）："
            f"{n_conflict_train}/{n_conflict_calib}/{n_conflict_test}"
            if conflict_rows else ""
        )
    )

    Xtr = fingerprint([m.smiles for m in train])
    Xca = fingerprint([m.smiles for m in calib])
    Xte = fingerprint([m.smiles for m in test])
    ytr = np.array([m.y for m in train], dtype=float)
    yca = np.array([m.y for m in calib], dtype=float)
    yte = np.array([m.y for m in test], dtype=float)

    hits = hit_vector(
        yte,
        task,
        threshold=args.hit_threshold,
        direction=args.hit_direction,
        positive=meta.get("positive", 1),
    )
    base_rate = float(hits.mean())
    print(f"[标签] 命中率基线 {base_rate:.3f}，富集因子上限 {1 / base_rate:.2f}")

    avail = available()
    skipped = {k: v for k, v in avail.items() if v}
    if skipped:
        print(f"[UQ] 不可用并已记录原因：{skipped}")

    model = EnsembleUQ(
        task=task, n_members=args.members, seed=1000 + args.seed
    ).fit(Xtr, ytr)
    fit_ca = model.predict(Xca)
    fit_te = model.predict(Xte)

    # 分类与回归的校准量纲不同，必须分开（见 uq.IsotonicCalibrator 的说明）
    if task == "classification":
        iso = IsotonicCalibrator().fit(fit_ca.mu, yca)
        mu_cal = iso.apply(fit_te.mu)
        sigma_cal = IsotonicCalibrator.bernoulli_sigma(mu_cal)
        cal_info = {
            "kind": "isotonic",
            "note": "分类：isotonic 校准概率，sigma=sqrt(p(1-p))",
        }
        print(
            f"[校准] isotonic；sigma 均值 原始 {fit_te.sigma.mean():.4f} → "
            f"校准后 {sigma_cal.mean():.4f}"
        )
    else:
        conformal = ConformalCalibrator(alpha=args.alpha).fit(fit_ca.mu, fit_ca.sigma, yca)
        mu_cal = fit_te.mu
        sigma_cal = conformal.apply(fit_te.sigma)
        cal_info = {"kind": "conformal", "alpha": args.alpha, "factor": conformal.factor}
        print(f"[校准] split-conformal alpha={args.alpha} 因子={conformal.factor:.4f}")

    # β 只能在校准集上选，所以这里要的是「把同一套校准量作用到 calib 自身」的结果，
    # 不能用上面那份 test 侧的 mu/sigma（长度不同，而且会变成看测试集调参）。
    if task == "classification":
        mu_cb_cal = iso.apply(fit_ca.mu)
        sigma_cb_cal = IsotonicCalibrator.bernoulli_sigma(mu_cb_cal)
    else:
        mu_cb_cal = fit_ca.mu
        sigma_cb_cal = conformal.apply(fit_ca.sigma)

    # ---- β：只在校准集上选，选定后冻结（组长 §2.2）----
    hits_ca = hit_vector(
        yca,
        task,
        threshold=args.hit_threshold,
        direction=args.hit_direction,
        positive=meta.get("positive", 1),
    )
    beta_info = select_beta(mu_cb_cal, sigma_cb_cal, hits_ca)
    beta = float(beta_info["beta"]) if args.beta is None else float(args.beta)
    if args.beta is not None:
        beta_info = {**beta_info, "beta": beta, "on": "manual_override"}
    print(
        f"[β] 选定 {beta}（来源 {beta_info['on']}，"
        f"calib AURC 极差 {beta_info['spread']:.4f}"
        + ("，噪声区→取 1.0" if beta_info["insensitive"] else "")
        + "）"
    )

    novelty = 1.0 - tanimoto_to_train(Xte.astype(np.uint8), Xtr.astype(np.uint8))
    print(f"[距离基线] test 到 train 最大相似度均值 {1 - novelty.mean():.3f}")

    strategies = ("random", "mu_top", "ucb", "calibrated_ucb")

    config = {
        "endpoint": args.endpoint,
        "task": task,
        "split": split_desc,
        "split_indices": {p: len(split[p]) for p in ("train", "calib", "test")},
        "k": args.k,
        "beta": beta,
        "beta_selection": beta_info,
        "alpha": args.alpha,
        "members": args.members,
        "seed": args.seed,
        "env_id": args.env_id,
        "hit_threshold": args.hit_threshold,
        "hit_direction": args.hit_direction,
        "calibration": cal_info,
        "uq_available": avail,
        # 版本判别：A7 前后 run_id 完全相同，只靠 config_sha256 无法区分，
        # 必须把平局规则与协议版本纳入配置指纹（见 docs/预注册_Amendment_A7_平局规则.md）。
        "tie_policy": TIE_POLICY,
        "protocol_revision": PROTOCOL_REVISION,
    }
    config_sha = sha256_text(json.dumps(config, sort_keys=True, ensure_ascii=False))
    pool_sha = sha256_text(
        json.dumps({p: sorted(split[p]) for p in ("train", "calib", "test")}, sort_keys=True)
    )
    env = _env_fingerprint()
    commit = _git_commit()

    # ---- UQ 维度：每种 UQ 给出自己的 (mu, sigma)，再套该 UQ 下有定义的臂 ----
    from .uq import DistanceUQ  # 局部导入，避免无谓的 sklearn 依赖链

    uq_fits: dict[str, tuple] = {}
    for uq_name in args.uq:
        if uq_name == "ensemble":
            uq_fits["ensemble"] = (fit_te.mu, fit_te.sigma)
        elif uq_name == "conformal":
            uq_fits["conformal"] = (mu_cal, sigma_cal)
        elif uq_name == "distance":
            dist = DistanceUQ(Xtr.astype(np.uint8), ytr).fit(Xtr, ytr).predict(Xte)
            uq_fits["distance"] = (dist.mu, dist.sigma)

    plan, uq_skipped = plan_uq_arms(list(args.uq))
    selector_orders: dict[tuple[str, str], "np.ndarray"] = {}

    # random 与 UQ 无关：全局只跑一次，uq 记 na（避免 4 个一模一样的随机臂）
    selector_orders[("na", "random")] = random_order(len(hits), seed=args.seed)

    # 预注册 Amendment A7（2026-12-06）：所有选点器统一传 tie_seed=seed。
    # 不加这个参数时 rank_indices 对同分按**数据集原始行号**稳定排序；
    # isotonic 校准后 bbb test 405 个分子只有 21 个不同取值、最大同分块 92 个，
    # 于是 K=10 等价于「从 92 个同分分子里永远取表里最前面那 10 个」——
    # 把数据集行序这一与实验无关的偶然属性变成了决策变量。
    for uq_name, name in plan:
        if uq_name == "na":
            continue
        mu_u, sd_u = uq_fits[uq_name]
        if True:
            key = (uq_name, name)
            if name == "mu_top":
                # 退化护栏：μ 为常数时排序全同分，结果只由平局规则决定
                if np.unique(np.asarray(mu_u, dtype=float)).size == 1:
                    uq_skipped[f"{uq_name}/{name}"] = UQ_DEGENERATE.get(
                        (uq_name, name), "μ 为常数，排序全同分"
                    )
                    continue
                selector_orders[key] = mu_top(mu_u, sd_u, len(hits), tie_seed=args.seed)
            elif name == "ucb":
                selector_orders[key] = ucb(
                    mu_u, sd_u, len(hits), beta=beta, tie_seed=args.seed
                )
            elif name == "calibrated_ucb":
                selector_orders[key] = calibrated_ucb(
                    mu_u, sd_u, len(hits), beta=beta, tie_seed=args.seed
                )
    for k, why in uq_skipped.items():
        print(f"[UQ] 跳过退化格 {k}：{why}")
    rows: List[dict] = []
    note = (
        f"WP2 {'先导' if args.pilot_split else '正式'}（{'先导划分' if args.pilot_split else '正式划分'}）；"
        f"UQ 不可用：{skipped or '无'}；"
        f"本次展开 UQ：{args.uq}；退化的格：{uq_skipped or '无'}；"
        "WP2 为离线标注预算问题，budget 记为本轮的标注预算 K"
    )
    # 默认组合（ensemble+conformal）保持与 A7 完全相同的 run_id，
    # 一旦展开到其它 UQ（如 distance），所有臂统一加 <uq>_ 前缀以免撞 ID。
    default_uq = sorted(args.uq) == sorted(UQ_DEFAULT)
    for (uq_name, name), order in selector_orders.items():
        summary = summarize(hits, order, args.k)
        for k in args.k:
            cell = summary["at_k"].get(int(k), {})
            if default_uq or uq_name == "na":
                run_id = f"A_wp2_{name}_{args.endpoint}_s{args.seed}_b{k}"
            else:
                run_id = f"A_wp2_{uq_name}_{name}_{args.endpoint}_s{args.seed}_b{k}"
            run_dir = out_root / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            metrics = {
                "run_id": run_id,
                "strategy": name,
                "uq": uq_name,
                "endpoint": args.endpoint,
                "oracle": f"wp2:{args.endpoint}",
                "task": task,
                # 回归端点的命中阈值必须进产物：hit_rate 脱离阈值无法解读
                "hit_threshold": args.hit_threshold,
                "hit_direction": args.hit_direction,
                "seed": args.seed,
                "k": int(k),
                "cell": cell,
                "aurc": summary["aurc"],
                "aurc_random": summary["aurc_random"],
                "excess_aurc": summary["excess_aurc"],
                "base_rate": summary["base_rate"],
                "ef_ceiling": summary["ef_ceiling"],
                "n_positives": summary["n_positives"],
                "n_evaluable": summary["n_evaluable"],
                "n_conflict_rows": len(conflict_rows),
                "n_conflict_train": n_conflict_train,
                "n_conflict_test": n_conflict_test,
                "n_conflict_calib": n_conflict_calib,
                "split": split_desc,
                # 校准类型必须**按臂**记录：只有 conformal 臂用了校准；
                # ensemble / distance 臂用的是原始预测，不能标成 isotonic。
                "calibration_kind": (
                    cal_info.get("kind") if uq_name == "conformal" else "none"
                ),
                "beta": beta,
                "beta_selection": beta_info,
                "alpha": args.alpha,
                "calibration": cal_info,
            }
            (run_dir / "metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            record = RunRecord(
                run_id=run_id,
                seat="A",
                method=f"wp2_{name}",
                oracle=f"wp2:{args.endpoint}",
                budget=int(k),
                seed=int(args.seed),
                pool_sha256=pool_sha,
                config_sha256=config_sha,
                git_commit=commit,
                ckpt_sha256="",
                env_id=args.env_id,
                host=env["host"],
                gpu=env["gpu"],
                rdkit=env["rdkit"],
                torch=env["torch"],
                cuda=env["cuda"],
                status="ok",
                metrics_path=str(run_dir / "metrics.json"),
                trace_path=str(run_dir / "metrics.json"),
                note=note,
                extra={
                    "strategy": name,
                    "task": task,
                    "uq_available": avail,
                    "pool_fingerprint_scheme": "split_v1",
                    "beta_selected": beta_info["beta"],
                    "beta_selected_on": beta_info["on"],
                    "beta_insensitive": beta_info["insensitive"],
                    "endpoint": args.endpoint,
                    "uq": uq_name,
                    "calibration_kind": (
                        cal_info.get("kind") if uq_name == "conformal" else "none"
                    ),
                    "tie_policy": TIE_POLICY,
                    "protocol_revision": PROTOCOL_REVISION,
                    "tie_seed": int(args.seed),
                },
            )
            record.dump(run_dir / "manifest.json")
            rows.append(
                {
                    "strategy": name,
                    "k": int(k),
                    "hit_rate": cell.get("hit_rate"),
                    "ef": cell.get("enrichment_factor"),
                    "cost_per_hit": cell.get("cost_per_hit"),
                    "n_hits": cell.get("n_hits"),
                    "excess_aurc": summary["excess_aurc"],
                }
            )

    header = f"{'strategy':16s}{'K':>6s}{'hit_rate':>10s}{'EF':>8s}{'cost/hit':>10s}{'n_hits':>8s}"
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        cph = r["cost_per_hit"]
        cph_s = "inf" if cph == float("inf") else f"{cph:.2f}"
        print(
            f"{r['strategy']:16s}{r['k']:>6d}{r['hit_rate']:>10.3f}"
            f"{r['ef']:>8.3f}{cph_s:>10s}{r['n_hits']:>8d}"
        )

    table = out_root / "summary.tsv"
    with table.open("w", encoding="utf-8", newline="") as fh:
        fh.write("strategy\tK\thit_rate\tEF\tcost_per_hit\tn_hits\texcess_aurc\n")
        for r in rows:
            fh.write(
                f"{r['strategy']}\t{r['k']}\t{r['hit_rate']}\t{r['ef']}"
                f"\t{r['cost_per_hit']}\t{r['n_hits']}\t{r['excess_aurc']}\n"
            )
    print(f"\n[输出] {out_root}/  （每格一份 manifest.json + metrics.json，汇总 {table}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
