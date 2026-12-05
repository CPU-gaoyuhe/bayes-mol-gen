"""在线生成端到端冒烟（12/09 闸门的最小验证）。

跑什么
------
用 TDC 的真实分子当作「VAE 解码结果」的替身（FixedPoolBackbone），
oracle 用 RDKit 自带的 **QED**（5 个 PMO oracle 之一，无需权重），
策略用 ``RandomLatentPolicy``。

验证的是**机制**而不是效果：预算是否严格不超、四类边界事件是否分类正确、
日志能否逐笔复算、断点重跑是否不重复计费。

用法::

    python -m molbo.baselines.ppo.smoke --budget 50 --candidates 200
    python -m molbo.baselines.ppo.smoke --budget 50 --resume   # 再跑一次，验证恢复
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from molbo.contracts import sha256_text
from molbo.wp2.data import load_endpoint

from .budget import ChargePolicy
from .policy import PPOLatentPolicy, RandomLatentPolicy
from .vae_backbone import StubVAE, VAEBackbone, load_backbone
from .runner import OnlineRunner


class FixedPoolBackbone:
    """把潜向量映射到 TDC 真实 SMILES，冒充 VAE 解码。

    潜向量第 0 维决定取哪条分子；同一潜向量永远给同一分子，
    因此天然会产生重复与缓存命中，正好压测记账边界。
    """

    def __init__(self, smiles, checkpoint_id: str = "smoke") -> None:
        self.smiles = list(smiles)
        self._ckpt = sha256_text(checkpoint_id)

    @property
    def checkpoint_sha256(self) -> str:
        return self._ckpt

    def encode(self, smiles):  # pragma: no cover - 接口
        raise NotImplementedError

    def sample(self, n, rng=None):
        rng = rng or np.random.default_rng(0)
        idx = rng.integers(0, len(self.smiles), size=n)
        return [self.smiles[i] for i in idx]

    def decode(self, z):
        out = []
        n = len(self.smiles)
        for row in z:
            # 取负也要有确定映射；用 64 位整数避免浮点边界抖动
            key = int(abs(float(row[0])) * 1_000_003)
            out.append(self.smiles[key % n])
        return out


class QEDOracle:
    name = "qed"

    def __init__(self) -> None:
        from rdkit.Chem import QED

        self._qed = QED

    def score(self, smiles):
        from rdkit import Chem, rdBase

        out = []
        with rdBase.BlockLogs():
            for text in smiles:
                mol = Chem.MolFromSmiles(text)
                out.append(np.nan if mol is None else float(self._qed.qed(mol)))
        return np.asarray(out, dtype=float)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="在线生成端到端冒烟")
    p.add_argument("--endpoint", default="bbb_martins", help="借用该端点的 SMILES 当候选")
    p.add_argument("--data-dir", default="data/tdc")
    p.add_argument("--budget", type=int, default=50)
    p.add_argument("--candidates", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--out", default="runs_online/A_ppo_smoke")
    p.add_argument("--n-rounds", type=int, default=None, help="声明轮数；给定时 quota=budget//n_rounds")
    p.add_argument("--policy", default="random", choices=("random", "ppo"), help="random 或 ppo")
    p.add_argument("--latent-dim", type=int, default=2)
    p.add_argument(
        "--backbone",
        default="pool",
        choices=("pool", "stub-vae", "vae"),
        help="pool=TDC 分子替身；stub-vae=假 VAE 测适配层；vae=组长正式 VAE（需 --ckpt）",
    )
    p.add_argument("--ckpt", default=None, help="--backbone vae 时的 checkpoint 路径")
    p.add_argument("--resume", action="store_true", help="不清理已有输出，验证断点恢复")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    if not args.resume and out.exists():
        for name in ("ledger.jsonl", "trace.jsonl", "rng.json", "metrics.json", "manifest.json"):
            (out / name).unlink(missing_ok=True)

    molecules = load_endpoint(args.endpoint, args.data_dir)
    smiles = [m.smiles for m in molecules if m.valid_structure]
    print(f"[候选] 来自 {args.endpoint} 的 {len(smiles)} 条真实结构")

    if args.backbone == "pool":
        backbone = FixedPoolBackbone(smiles)
    elif args.backbone == "stub-vae":
        backbone = VAEBackbone(StubVAE(smiles, latent_dim=args.latent_dim))
    else:
        if not args.ckpt:
            print("--backbone vae 需要 --ckpt", file=sys.stderr)
            return 2
        backbone = load_backbone(args.ckpt, latent_dim=args.latent_dim)

    runner = OnlineRunner(
        backbone,
        QEDOracle(),
        (RandomLatentPolicy(latent_dim=args.latent_dim)
         if args.policy == "random"
         else PPOLatentPolicy(latent_dim=args.latent_dim, seed=args.seed, epochs=2)),
        out,
        run_id=f"A_ppo_smoke_qed_s{args.seed}_b{args.budget}",
        oracle_name="qed",
        seed=args.seed,
        budget=args.budget,
        n_candidates=args.candidates,
        charge_policy=ChargePolicy(),
        n_rounds=args.n_rounds,
        note="在线生成机制冒烟；QED 为 RDKit 自带，无需权重；非正式结果",
    )
    record = runner.run(max_rounds=args.rounds)

    # 逐笔复算：把内存状态丢掉，从日志重放一遍必须完全一致
    runner.ledger.recheck()
    print("\n[复算] 从 ledger.jsonl 重放，状态与内存一致 ✅")

    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    print(
        f"\n计费 {metrics['charged']}/{args.budget}  "
        f"best={metrics['best_value']:.4f}  AUC={metrics['best_so_far_auc']:.4f}"
    )
    print(f"事件分布 {metrics['status_counts']}")
    print(f"run_id {record.run_id}  manifest 已通过 RunRecord.validate()")
    print(f"[输出] {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
