"""molbo.loop —— 池化贝叶斯优化闭环（M4）。

协议（方案 §3.2）：
- 候选池**一次性打全分**落盘；闭环只做"GP 拟合 + 采集 + 记账"，
  因此单次 run 的成本可忽略；
- 所有方法共用**同一批初始观测**（同 seed 同 init_n ⇒ 同索引），
  否则 `(oracle, seed, budget)` 配对不成立；
- ``budget`` = oracle 调用上限，**不是轮数**；``best_trace`` 长度恒等于 ``budget``。

代理模型：默认 Morgan 指纹 + 高斯过程；VAE 隐空间就绪后传 ``encode=`` 即切换为
激光空间 GP（LSBO 的本义），闭环代码不变。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .acq import make_acq

METHODS = ("random", "ei", "ucb", "vp_ei")
N_INIT_DEFAULT = 10
FP_BITS = 2048
FP_RADIUS = 2


# --------------------------------------------------------------------------- #
# 特征
# --------------------------------------------------------------------------- #
def morgan_matrix(smiles: Sequence[str], n_bits: int = FP_BITS, radius: int = FP_RADIUS) -> np.ndarray:
    """Morgan (ECFP) 位向量矩阵，float64；非法 SMILES 行全 0（调用方已过滤）。"""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    out = np.zeros((len(smiles), n_bits), dtype=np.float64)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        # rdkit 2023.09 没有 rdmolops.ConvertToNumpyArray；走位串最稳
        bits = np.frombuffer(fp.ToBitString().encode("ascii"), dtype=np.uint8) - ord("0")
        out[i, : bits.shape[0]] = bits
    return out


# --------------------------------------------------------------------------- #
# GP 代理
# --------------------------------------------------------------------------- #
class GPSurrogate:
    """轻量 GP：输入特征已给定，拟合 → 返回 (mu, sigma)（均未标准化，原尺度）。"""

    def __init__(self, seed: int = 0):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        self.seed = int(seed)
        self._gp = GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(1e-6),
            normalize_y=True,
            n_restarts_optimizer=0,
            random_state=self.seed,
        )

    def fit_predict(self, X_obs: np.ndarray, y_obs: np.ndarray, X_all: np.ndarray):
        self._gp.fit(X_obs, y_obs)
        mu, sd = self._gp.predict(X_all, return_std=True)
        return np.asarray(mu, np.float64), np.asarray(sd, np.float64)


# --------------------------------------------------------------------------- #
# 初始设计（必须跨方法一致）
# --------------------------------------------------------------------------- #
def initial_design(n_valid: int, init_n: int, seed: int) -> np.ndarray:
    """只由 ``seed`` 决定的初始观测下标；**不含 method**，保证配对成立。"""
    k = int(min(init_n, n_valid))
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(n_valid, size=k, replace=False))


# --------------------------------------------------------------------------- #
# 结果
# --------------------------------------------------------------------------- #
@dataclass
class BOResult:
    method: str
    oracle: str
    seed: int
    budget: int
    best_trace: list[float]
    picks: list[int]
    lam: float = 0.0
    beta: float = 2.0
    init_n: int = N_INIT_DEFAULT
    n_valid: int = 0
    n_invalid: int = 0
    wall_time: float = 0.0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "oracle": self.oracle,
            "seed": self.seed,
            "budget": self.budget,
            "best_trace": [float(v) for v in self.best_trace],
            "picks": [int(i) for i in self.picks],
            "lam": float(self.lam),
            "beta": float(self.beta),
            "init_n": int(self.init_n),
            "n_valid": int(self.n_valid),
            "n_invalid": int(self.n_invalid),
            "wall_time": float(self.wall_time),
            **self.extra,
        }


# --------------------------------------------------------------------------- #
# 主闭环
# --------------------------------------------------------------------------- #
def run_bo(
    *,
    method: str,
    oracle: str,
    seed: int,
    budget: int,
    smiles: Sequence[str],
    scores: Sequence[float],
    lam: float = 0.0,
    beta: float = 2.0,
    init_n: int = N_INIT_DEFAULT,
    encode: Callable[[Sequence[str]], np.ndarray] | None = None,
    features: np.ndarray | None = None,
) -> BOResult:
    """在**固定池**上跑一轮 BO，返回 ``BOResult``。

    ``scores`` 中 NaN 表示非法分子，永不入选；但其数量记入 ``n_invalid``
    （失败审计要求：失败不消失，只标注）。
    """
    t0 = time.time()
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f"未知方法 {method!r}；可选 {METHODS}")
    if budget <= 0:
        raise ValueError("budget 必须为正")

    y = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_all = len(smiles)
    if y.shape[0] != n_all:
        raise ValueError(f"smiles/scores 长度不一致：{n_all} vs {y.shape[0]}")

    valid = np.flatnonzero(np.isfinite(y))
    n_invalid = int(n_all - valid.shape[0])
    if valid.shape[0] < budget:
        raise ValueError(
            f"池内合法分子只有 {valid.shape[0]} 个，小于 budget={budget}，无法记账"
        )

    n_init = int(min(init_n, budget))
    init_local = initial_design(valid.shape[0], n_init, seed)
    observed = list(valid[init_local])

    # ---- 初始观测计入 budget ----
    best = -np.inf
    best_trace: list[float] = []
    picks = list(observed)
    for idx in observed:
        best = max(best, float(y[idx]))
        best_trace.append(best)

    if method != "random":
        if features is None:
            feats_all = morgan_matrix(list(smiles))
        else:
            feats_all = np.asarray(features, dtype=np.float64)
        gp = GPSurrogate(seed=seed)
        acq = make_acq(method, lam=lam, beta=beta)
        # 模型只在合法候选上拟合/预测，非法分子的 NaN 不能进 GP
        X_valid = feats_all[valid]

    rng = np.random.default_rng(int(seed) + 1)
    taken = np.zeros(valid.shape[0], dtype=bool)
    taken[init_local] = True

    while len(picks) < budget:
        if method == "random":
            # 均匀从**未观测**的合法分子中抽；不重复
            cand_local = np.flatnonzero(~taken)
            j = int(rng.choice(cand_local))
            choice = int(valid[j])
            taken[j] = True
        else:
            y_valid = np.full(valid.shape[0], np.nan)
            pos = {int(v): k for k, v in enumerate(valid)}
            for idx in picks:
                y_valid[pos[idx]] = y[idx]
            obs_mask = np.isfinite(y_valid)
            # 只对未观测的合法分子算效用；已观测的置 -inf（不再选）
            mu, sd = gp.fit_predict(X_valid[obs_mask], y_valid[obs_mask], X_valid)
            util = acq.score(mu, sd, best)
            util[taken] = -np.inf
            j = int(np.argmax(util))
            if not np.isfinite(util[j]):  # 兜底：所有候选都观测过
                raise RuntimeError("候选耗尽，但 budget 未满足")
            choice = int(valid[j])
            taken[j] = True

        picks.append(choice)
        val = float(y[choice])
        if not np.isfinite(val):
            raise RuntimeError(f"选中了非法分子 idx={choice}，说明池子过滤有 bug")
        best = max(best, val)
        best_trace.append(best)

    return BOResult(
        method=method,
        oracle=oracle,
        seed=int(seed),
        budget=int(budget),
        best_trace=best_trace,
        picks=picks,
        lam=float(lam),
        beta=float(beta),
        init_n=n_init,
        n_valid=int(valid.shape[0]),
        n_invalid=n_invalid,
        wall_time=float(time.time() - t0),
    )
