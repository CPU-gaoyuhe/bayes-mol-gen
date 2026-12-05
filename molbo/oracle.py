"""molbo.oracle —— PMO 五项 oracle 与 TDC 三端点的统一适配。

契约（`molbo.contracts.Oracle`）逐条落实：
- ``score(smiles) -> np.ndarray``，dtype=float64，``shape=(n,)``，顺序与入参一一对应；
- **非法 SMILES 返回 np.nan**，不抛异常、不填 0（填 0 会污染"预算消耗"台账）；
- **越大越好**（方向已统一；hERG 原始标签 1=阻断，用作 oracle 时必须取负）；
- 同分子重复打分 **bit-identical**（无随机性，全 float64）。

口径出处：
- 5 项 PMO 指标名与方向：``docs/方案_定稿_v1.0.md`` §3.4；
- logP-SA 的**归一化常数**方案未定义（§3.4 只给了名字）。按
  ``docs/interfaces_v1.md`` §「molbo/oracles.py」第 3 条要求：不自创，
  改为从 ``configs/oracle_logpsa.json`` 读取，常数由 ZINC 参考集统计而来、
  连同 sha256 入库；文件缺失时给一行可复制的生成命令而不是崩栈。
"""

from __future__ import annotations

import json
import os
from typing import Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, QED
from rdkit.Chem import RDConfig

RDLogger.DisableLog("rdApp.*")

# sascorer 不在 rdkit 顶层，需手动加 Contrib 路径
import sys

_SA_DIR = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_DIR not in sys.path:
    sys.path.append(_SA_DIR)
import sascorer  # noqa: E402

#: 5 个 PMO oracle（主矩阵用）
PMO_ORACLES = ("qed", "drd2", "jnk3", "gsk3b", "logp_sa")
#: 3 个 TDC 端点（WP2 用；hERG 方向已取负，越大越好 = 越安全）
TDC_ENDPOINTS = ("caco2_wang", "bbb_martins", "herg")
ORACLE_NAMES = PMO_ORACLES + TDC_ENDPOINTS

#: TDC 预训练模型名映射（PMO 三项 + 三个端点）
_TDC_NAME = {
    "drd2": "DRD2",
    "jnk3": "JNK3",
    "gsk3b": "GSK3B",
    "caco2_wang": "Caco2_Wang",
    "bbb_martins": "BBB_Martins",
    "herg": "hERG",
}


def _parse_one(smiles: str):
    """RDKit 解析；空串/None/非法一律返回 None。"""
    if not isinstance(smiles, str) or not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


def _split_valid(smiles: Sequence[str]):
    """返回 (valid_index, valid_mols)；非法位置不出现在 valid_index 中。"""
    idx, mols = [], []
    for i, smi in enumerate(smiles):
        mol = _parse_one(smi)
        if mol is not None:
            idx.append(i)
            mols.append(mol)
    return np.asarray(idx, dtype=np.int64), mols


# --------------------------------------------------------------------------- #
# 纯 RDKit 指标
# --------------------------------------------------------------------------- #
def qed(smiles: Sequence[str]) -> np.ndarray:
    """QED（Bickerton 2012），[0,1]，越大越好。"""
    n = len(smiles)
    out = np.full(n, np.nan, dtype=np.float64)
    idx, mols = _split_valid(smiles)
    for k, mol in zip(idx, mols):
        out[k] = float(QED.qed(mol))
    return out


def _logp(smiles: Sequence[str]) -> np.ndarray:
    n = len(smiles)
    out = np.full(n, np.nan, dtype=np.float64)
    idx, mols = _split_valid(smiles)
    for k, mol in zip(idx, mols):
        out[k] = float(Crippen.MolLogP(mol))
    return out


def _sa(smiles: Sequence[str]) -> np.ndarray:
    n = len(smiles)
    out = np.full(n, np.nan, dtype=np.float64)
    idx, mols = _split_valid(smiles)
    for k, mol in zip(idx, mols):
        out[k] = float(sascorer.calculateScore(mol))
    return out


# --------------------------------------------------------------------------- #
# logP-SA 复合指标（口径待定 → 常数外置）
# --------------------------------------------------------------------------- #
_LOGPSA_CFG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "configs",
    "oracle_logpsa.json",
)


def logp_sa(smiles: Sequence[str], cfg_path: str | None = None) -> np.ndarray:
    """logP–SA 复合指标 = 0.5·z(logP) + 0.5·z(−SA)，越大越好。

    ``z`` 的均值/标准差来自固定的 ZINC 参考集，写在
    ``configs/oracle_logpsa.json``（含 sha256 与参考集来源），**代码里不硬编码常数**，
    否则换参考集后不可复现。文件缺失时抛 ``FileNotFoundError`` 并给出生成命令。
    """
    path = cfg_path or _LOGPSA_CFG
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"缺少 logP-SA 归一化常数：{path}\n"
            "先生成（需 ZINC 参考集）：python scripts/build_pool.py --calibrate-logpsa"
        )
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    lp_mu, lp_sd = float(cfg["logp_mean"]), float(cfg["logp_std"])
    sa_mu, sa_sd = float(cfg["sa_mean"]), float(cfg["sa_std"])
    if lp_sd <= 0 or sa_sd <= 0:
        raise ValueError("logP-SA 常数非法：std 必须 > 0")

    lp = (_logp(smiles) - lp_mu) / lp_sd
    sa = _sa(smiles)
    out = 0.5 * lp + 0.5 * (-(sa - sa_mu) / sa_sd)
    return out


# --------------------------------------------------------------------------- #
# TDC 预训练 oracle（懒加载：只有真正用到才下权重）
# --------------------------------------------------------------------------- #
class _TDCOracle:
    """TDC Oracle 的薄包装：懒加载 + 非法预过滤 + 方向统一。"""

    def __init__(self, key: str, sign: float = 1.0):
        self.key = key
        self.name = key  # contracts.Oracle 要求 name: str
        self.sign = sign
        self._model = None

    def _load(self):
        if self._model is None:
            from tdc import Oracle  # 延迟 import：torch 很重

            # TDC 的 JNK3/GSK3B 权重由 sklearn<1.4 生成，1.4+ 反序列化会因
            # node 数组缺 missing_go_to_left 字段而失败；补一列（0 填充，
            # 该列只在特征含 NaN 时被读取）不改变任何分数。
            from molbo import _compat

            _compat.patch()
            self._model = Oracle(name=_TDC_NAME[self.key])
        return self._model

    def __call__(self, smiles: Sequence[str]) -> np.ndarray:
        n = len(smiles)
        out = np.full(n, np.nan, dtype=np.float64)
        idx = [i for i, s in enumerate(smiles) if _parse_one(s) is not None]
        if not idx:
            return out
        model = self._load()
        # 传**原始**字符串给 TDC：canonical 化会改变模型看到的输入分布
        preds = model([smiles[i] for i in idx])
        preds = np.asarray(preds, dtype=np.float64).reshape(-1)
        if preds.shape[0] != len(idx):
            raise RuntimeError(
                f"TDC {self.key} 返回 {preds.shape[0]} 条，期望 {len(idx)} 条"
            )
        out[idx] = self.sign * preds
        return out

    def score(self, smiles: Sequence[str]) -> np.ndarray:
        """``contracts.Oracle`` 要求的入口（与 ``__call__`` 等价）。"""
        return self(smiles)


class _FnOracle:
    """把纯函数包成带 ``.score`` 的可调用对象，满足 ``contracts.Oracle``。"""

    def __init__(self, key: str, fn):
        self.key = key
        self.name = key  # contracts.Oracle 要求 name: str
        self._fn = fn

    def score(self, smiles: Sequence[str]) -> np.ndarray:
        return self._fn(smiles)

    def __call__(self, smiles: Sequence[str]) -> np.ndarray:
        return self.score(smiles)


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
def make_oracle(name: str):
    """返回实现 ``contracts.Oracle``（``.score``）且可调用的打分器。"""
    key = name.lower()
    if key == "qed":
        return _FnOracle("qed", qed)
    if key == "logp_sa":
        return _FnOracle("logp_sa", logp_sa)
    if key in ("drd2", "jnk3", "gsk3b"):
        return _TDCOracle(key, sign=1.0)
    if key in ("caco2_wang", "bbb_martins"):
        return _TDCOracle(key, sign=1.0)
    if key == "herg":
        # TDC hERG 标签：1 = 阻断（坏），取负后越大越安全
        return _TDCOracle(key, sign=-1.0)
    raise ValueError(f"未知 oracle：{name!r}；可选 {ORACLE_NAMES}")


def score(name: str, smiles: Sequence[str]) -> np.ndarray:
    """便捷入口：``make_oracle(name)(smiles)``。"""
    return make_oracle(name)(smiles)
