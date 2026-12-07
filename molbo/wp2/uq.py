"""WP2 的不确定性估计（UQ）。

定稿要求四类 + 距离基线。本机（2026-12-05）**没有 torch**，因此：

===============  ==========  ==========================================
方法             状态        说明
===============  ==========  ==========================================
深度集成(5)      已实现      sklearn MLP 集成，独立初始化 + 独立 bootstrap
split-conformal  已实现      归一化残差分位数，只在校准集上拟合
距离基线         已实现      到 train 的最大 Tanimoto 的补数
MC-dropout       待实现      需 torch；本机未装，见 ``MCDropoutUQ``
证据回归         待实现      需 torch；本机未装，见 ``EvidentialUQ``
===============  ==========  ==========================================

后两项**不静默跳过**：:func:`available` 会返回它们不可用的原因，
pipeline 把原因写进 run 的 ``note``，符合「不许从图表里静默消失」的规矩。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    _HAS_SKLEARN = True
except Exception:  # pragma: no cover
    _HAS_SKLEARN = False

try:
    import torch  # noqa: F401

    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


@dataclass
class Fit:
    """一次预测结果：均值与不确定性，形状都是 ``(n,)``。"""

    mu: np.ndarray
    sigma: np.ndarray


class BaseUQ:
    name: str = "base"
    requires: Tuple[str, ...] = ()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseUQ":  # pragma: no cover - 接口
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> Fit:  # pragma: no cover - 接口
        raise NotImplementedError


class EnsembleUQ(BaseUQ):
    """深度集成（成员数默认 5）。

    分类任务 ``mu`` 取各成员 ``P(y=1)`` 的均值，``sigma`` 取其标准差；
    回归任务同理用预测值。成员用不同的 ``random_state`` 与不同的
    bootstrap 子样本，保证离散度有意义。
    """

    name = "ensemble"
    requires = ("sklearn",)

    def __init__(
        self,
        task: str,
        n_members: int = 5,
        hidden: Sequence[int] = (128, 64),
        seed: int = 1000,
        bootstrap: bool = True,
    ) -> None:
        if not _HAS_SKLEARN:  # pragma: no cover
            raise RuntimeError("缺少 scikit-learn，无法使用集成")
        self.task = task
        self.n_members = int(n_members)
        self.hidden = tuple(int(h) for h in hidden)
        self.seed = int(seed)
        self.bootstrap = bool(bootstrap)
        self.models: List[object] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EnsembleUQ":
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.models = []
        for m in range(self.n_members):
            idx = rng.choice(n, size=n, replace=True) if self.bootstrap else np.arange(n)
            if self.task == "classification":
                model = MLPClassifier(
                    hidden_layer_sizes=self.hidden,
                    max_iter=600,
                    random_state=self.seed + m,
                    early_stopping=False,
                )
            else:
                model = MLPRegressor(
                    hidden_layer_sizes=self.hidden,
                    max_iter=600,
                    random_state=self.seed + m,
                    early_stopping=False,
                )
            model.fit(X[idx], y[idx])
            self.models.append(model)
        return self

    def predict(self, X: np.ndarray) -> Fit:
        if not self.models:
            raise RuntimeError("先 fit")
        if self.task == "classification":
            probs = np.vstack([m.predict_proba(X)[:, 1] for m in self.models])
        else:
            probs = np.vstack([m.predict(X) for m in self.models])
        return Fit(mu=probs.mean(axis=0), sigma=probs.std(axis=0, ddof=0))


class ConformalCalibrator:
    """split-conformal：在校准集上把 σ 乘一个分位数因子。

    归一化残差 ``r = |y - μ| / σ`` 的 ``1-α`` 分位数即因子 ``q``；
    之后 ``σ_cal = q · σ``。**只允许用 calib 拟合**，用 test 拟合就是泄漏。
    """

    name = "conformal"

    def __init__(self, alpha: float = 0.1) -> None:
        if not 0 < alpha < 1:
            raise ValueError("alpha 必须在 (0,1)")
        self.alpha = float(alpha)
        self.factor: Optional[float] = None

    def fit(self, mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> "ConformalCalibrator":
        sigma = np.asarray(sigma, dtype=float)
        resid = np.abs(np.asarray(y, dtype=float) - np.asarray(mu, dtype=float))
        safe = np.where(sigma > 1e-12, sigma, 1e-12)
        r = resid / safe
        # 有限样本修正：ceil((n+1)(1-alpha))/n
        n = r.size
        q_level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.factor = float(np.quantile(r, q_level, method="higher"))
        return self

    def apply(self, sigma: np.ndarray) -> np.ndarray:
        if self.factor is None:
            raise RuntimeError("先 fit")
        return np.asarray(sigma, dtype=float) * self.factor


class IsotonicCalibrator:
    """分类任务的概率校准（isotonic），只在校准集上拟合。

    为什么分类不能用 :class:`ConformalCalibrator`：后者把 σ 乘一个残差分位数因子，
    单位是「标签尺度/σ」。分类的 y∈{0,1}、σ 是概率尺度，两者不同量纲，
    乘出来的因子会是几十倍——实测 hERG 先导里因子 29.0，直接把 UCB 变成纯探索。

    分类的正确做法：把原始概率 ``p`` 校准成 ``p_cal``，再取伯努利标准差
    ``sigma = sqrt(p_cal (1-p_cal))`` 作为不确定性。
    """

    name = "isotonic"

    def __init__(self) -> None:
        self.model = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        from sklearn.isotonic import IsotonicRegression

        self.model = IsotonicRegression(out_of_bounds="clip").fit(
            np.asarray(p, dtype=float), np.asarray(y, dtype=float)
        )
        return self

    def apply(self, p: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("先 fit")
        return self.model.predict(np.asarray(p, dtype=float))

    @staticmethod
    def bernoulli_sigma(p_cal: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p_cal, dtype=float), 0.0, 1.0)
        return np.sqrt(p * (1.0 - p))


class DistanceUQ(BaseUQ):
    """距离基线：σ = 1 - max Tanimoto(train)。

    只衡量「离训练集多远」，不使用标签。``mu`` 取训练集标签均值（常数），
    因此它单独用于排序时等价于纯新颖度搜索——这正是它作为基线的作用。
    """

    name = "distance"

    def __init__(self, train_fp: np.ndarray, train_y: np.ndarray) -> None:
        self.train_fp = np.asarray(train_fp, dtype=np.uint8)
        self.train_y = np.asarray(train_y, dtype=float)
        self._mean_y = float(np.nanmean(self.train_y)) if self.train_y.size else 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DistanceUQ":  # 无参数可学
        return self

    def predict(self, X: np.ndarray) -> Fit:
        from .data import tanimoto_to_train

        sim = tanimoto_to_train(np.asarray(X, dtype=np.uint8), self.train_fp)
        sigma = 1.0 - sim
        return Fit(mu=np.full(X.shape[0], self._mean_y, dtype=float), sigma=sigma)


class MCDropoutUQ(BaseUQ):
    """MC-dropout 集成（**待实现**：需要 torch）。

    实现时应遵循的契约：
    - ``fit(X, y)``：训练一个带 dropout 的 MLP，dropout 率写进 config；
    - ``predict(X)``：保持 dropout 打开，前向 T 次（默认 50），
      ``mu = mean``、``sigma = std``；
    - 分类任务对 ``P(y=1)`` 做同样统计；
    - 随机种子必须来自 config，写入 manifest。
    """

    name = "mc_dropout"
    requires = ("torch",)

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "MC-dropout 实现未完成（只有契约）。"
            + _torch_note()
            + "契约见本类 docstring。"
        )


class EvidentialUQ(BaseUQ):
    """证据回归（**待实现**：需要 torch）。

    契约：
    - 输出四个参数 ``gamma, nu, alpha, beta``；
    - ``mu = gamma``，``sigma = sqrt(beta / (nu * (alpha - 1)))``；
    - 损失用 NIG 的负对数似然 + 正则项（Amini et al. 2020）；
    - 分类任务的证据法口径**尚未由组长指定**（A 席已在确认单第 8 项提出）。
    """

    name = "evidential"
    requires = ("torch",)

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "证据回归实现未完成（只有契约）；分类端的证据法口径尚未指定。"
            + _torch_note()
            + "契约见本类 docstring。"
        )


#: 名称 → 类，供 config 与 pipeline 使用
REGISTRY: Dict[str, type] = {
    "ensemble": EnsembleUQ,
    "distance": DistanceUQ,
    "mc_dropout": MCDropoutUQ,
    "evidential": EvidentialUQ,
}


def _torch_note() -> str:
    """桩的报错里附加 torch 的真实状态。

    旧文案硬编码「本机未安装 torch」，与 `_HAS_TORCH` 无关 —— 实测 torch 2.9.1+cu128
    可用时仍会这么报，属于误导。这里按实际状态生成。
    """
    if _HAS_TORCH:
        try:
            import torch

            return (
                f"（torch 可用：{torch.__version__}，CUDA {torch.cuda.is_available()}；"
                "缺的是实现，不是依赖）"
            )
        except Exception:  # pragma: no cover
            return "（torch 已装但导入失败）"
    return "（缺 torch 依赖，且实现未完成）"


def available() -> Dict[str, Optional[str]]:
    """返回 ``{方法名: None 或 不可用原因}``。

    注意：torch 装好 **不等于** MC-dropout / 证据法可用——
    这两个类目前还是 ``NotImplementedError`` 桩，只有契约没有实现。
    所以这里按「实现是否完成」而不是「依赖是否就位」来报。
    """
    out: Dict[str, Optional[str]] = {
        "ensemble": None if _HAS_SKLEARN else "缺少 scikit-learn",
        "conformal": None,
        "distance": None,
    }
    torch_missing = [] if _HAS_TORCH else ["缺少 torch"]
    out["mc_dropout"] = "实现未完成（只有契约）" + ("；缺 torch" if torch_missing else "")
    out["evidential"] = "实现未完成（只有契约）" + (
        "；缺 torch" if torch_missing else "；分类口径待组长确认"
    )
    return out
