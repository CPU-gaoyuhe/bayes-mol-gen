"""在线对照 run 的驱动（LSBO-EI / UCB / VP-EI / random）。

为什么需要这个文件
------------------
`controls.py` 只提供选点器（`ACQSelector` / `RandomSelector`），
`runner.py` 接受 `selector=` 参数，但**没有把它们接起来的 CLI**。
`s moke.py` 只跑 `random` 与 `ppo` 两种策略。要在固定池上跑
「GP(Tanimoto) → 采集函数 → 取前 k」这一族在线对照，缺一个入口。

本文件补的就是这个入口，语义与 `run_all.sh` 的池化口径一致：

1. 候选来自固定池（一次取 `--candidates` 条）；
2. 每轮：选点器在池上打分 → 取 `quota` 条 → 记账评分 → 观察回填 GP；
3. `quota = budget // n_rounds`，`budget % n_rounds == 0` 硬约束（由 runner 校验）。

用法::

    # 冒烟（λ 用显式值）
    python -m molbo.baselines.ppo.run_control --method vp_ei --lam 0.5 \
        --endpoint qed --budget 40 --n-rounds 4

    # 正式（λ 从 configs/vp_ei_lambda.json 读，文件缺失会明确报错）
    python -m molbo.baselines.ppo.run_control --method vp_ei \
        --endpoint drd2 --budget 500 --n-rounds 10 --seed 0 \
        --lambda-path configs/vp_ei_lambda.json --out runs_online/A_ctrl_drd2_vp_ei_s0_b500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

import hashlib  # noqa: E402

import numpy as np  # noqa: E402

from molbo.baselines.ppo.controls import make_online_selector  # noqa: E402
from molbo.baselines.ppo.runner import OnlineRunner  # noqa: E402
from molbo.oracle import make_oracle  # noqa: E402
from molbo.wp2.data import load_endpoint  # noqa: E402


class PoolIndexBackbone:
    """把潜向量第 0 维**精确**当地址用：``decode`` 取 ``round(z[:,0]) % n``。

    与 ``smoke.FixedPoolBackbone`` 的区别是后者用 ``int(abs(v)*1_000_003) % n``
    做哈希，潜向量无法指定具体下标。在线对照需要**无放回**遍历候选池，
    必须能寻址，所以这里另写一个。
    """

    def __init__(self, smiles, checkpoint_id: str = "pool-index") -> None:
        self.smiles = list(smiles)
        self._ckpt = hashlib.sha256(checkpoint_id.encode("utf-8")).hexdigest()

    @property
    def checkpoint_sha256(self) -> str:
        return self._ckpt

    def encode(self, smiles):  # pragma: no cover - 接口
        raise NotImplementedError

    def sample(self, n, rng=None):
        rng = rng if rng is not None else np.random.default_rng(0)
        idx = rng.permutation(len(self.smiles))[: int(n)]
        return [self.smiles[i] for i in idx]

    def decode(self, z):
        n = len(self.smiles)
        return [self.smiles[int(round(float(row[0]))) % n] for row in z]


class PermutationPolicy:
    """无放回地吐出池下标；跑完一轮后从头再来（并记录回绕次数）。

    在线对照的语义是「在同一批候选上比选点策略」，所以候选必须无放回、
    且不因策略不同而不同。首轮 selector 无观测时取前 k，等价于随机初始设计。
    """

    name = "permutation"

    def __init__(self, pool_size: int, seed: int = 0) -> None:
        self.pool_size = int(pool_size)
        self.rng = np.random.default_rng(int(seed))
        self._perm = self.rng.permutation(self.pool_size)
        self._ptr = 0
        self.wraps = 0

    def propose(self, n: int, rng=None) -> np.ndarray:
        out = np.empty((int(n), 1), dtype=np.float64)
        for i in range(int(n)):
            if self._ptr >= self.pool_size:
                self._perm = self.rng.permutation(self.pool_size)
                self._ptr = 0
                self.wraps += 1
            out[i, 0] = float(self._perm[self._ptr])
            self._ptr += 1
        return out

    def update(self, latents, rewards):
        return {"updated": 0.0}

    def state_dict(self):
        return {"kind": self.name, "pool_size": self.pool_size,
                "ptr": self._ptr, "wraps": self.wraps}

METHODS = ("random", "ei", "ucb", "vp_ei")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="在线对照 run（固定池 + 采集函数选点）")
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--oracle", default="qed", help="molbo.oracle 的 oracle 名")
    p.add_argument("--endpoint", default=None, help="候选结构来源端点（默认取 oracle 同名）")
    p.add_argument("--data-dir", default="data/tdc")
    p.add_argument("--budget", type=int, default=40)
    p.add_argument("--n-rounds", type=int, default=4)
    p.add_argument("--candidates", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--beta", type=float, default=2.0)
    p.add_argument("--lam", type=float, default=None, help="显式 λ；不给且 method=vp_ei 时读文件")
    p.add_argument("--lambda-path", default="configs/vp_ei_lambda.json")
    p.add_argument("--out", default=None)
    p.add_argument("--resume", action="store_true")
    return p


def candidate_pool(oracle_name: str, endpoint: str | None, data_dir: str):
    """候选 SMILES：优先用 TDC 端点表，找不到就用 oracle 名当端点。"""
    ep = endpoint or oracle_name
    try:
        molecules = load_endpoint(ep, data_dir)
        return ep, [m.smiles for m in molecules if m.valid_structure]
    except Exception:
        raise SystemExit(
            f"取不到候选池：端点 {ep!r} 不在 data/tdc/ 下。"
            "在线对照需要固定池作为候选来源，请用 --endpoint 指定。"
        )


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)

    lam = a.lam
    if a.method == "vp_ei" and lam is None:
        path = Path(a.lambda_path)
        if not path.is_file():
            # 组长 §3：λ 未定稿时不得用占位值跑正式 run，λ 一变整列作废
            print(
                f"[错误] {path} 不存在。VP-EI 必须用定稿的 λ —— 占位值会让整列作废。\n"
                "       若只是联调，请显式传 --lam <值> 并在 note 里标 pilot。",
                file=sys.stderr,
            )
            return 2

    ep, smiles = candidate_pool(a.oracle, a.endpoint, a.data_dir)
    print(f"[候选] {ep}: {len(smiles)} 条")

    backbone = PoolIndexBackbone(smiles)
    oracle = make_oracle(a.oracle)
    selector = make_online_selector(
        a.method, seed=a.seed, beta=a.beta, lam=lam, lambda_path=a.lambda_path
    )

    out = Path(a.out) if a.out else Path(
        f"runs_online/A_ctrl_{a.oracle}_{a.method}_s{a.seed}_b{a.budget}"
    )
    runner = OnlineRunner(
        backbone,
        oracle,
        # 候选无放回遍历池；真正的「聪明」在 selector。
        # 首轮 selector 无观测 → 取前 quota 条，等价于随机初始设计 B0。
        PermutationPolicy(len(smiles), seed=a.seed),
        out,
        run_id=f"A_ctrl_{a.oracle}_{a.method}_s{a.seed}_b{a.budget}",
        oracle_name=a.oracle,
        seed=a.seed,
        budget=a.budget,
        n_candidates=a.candidates,
        n_rounds=a.n_rounds,
        selector=selector,
        note=f"online control: {a.method}",
    )
    runner.run()

    import json

    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    met = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    print(f"\n[完成] {man['run_id']}")
    print(f"  method={a.method} lam={getattr(selector, 'lam', None)} oracle={man['oracle']}")
    print(f"  best={met.get('best_value')}  charged={met.get('charged')}/{a.budget}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
