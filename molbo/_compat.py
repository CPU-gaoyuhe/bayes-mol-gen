"""sklearn 版本兼容 shim：加载 sklearn<1.4 生成的决策树 pickle。

背景：sklearn 1.4 给 ``Tree`` 的 node 结构化数组加了 ``missing_go_to_left`` 字段，
1.4+ 加载旧 pickle 时 ``_check_node_ndarray`` 直接报
``ValueError: node array from the pickle has an incompatible dtype``。
TDC 的 JNK3 / GSK3B 权重就是这种旧 pickle。

做法：**只改 TDC 的加载路径**，不碰 sklearn 本身、不降版本、不改全局类。
``molbo._compat.patch()`` 把 ``tdc.chem_utils.oracle.oracle.load_pickled_model``
换成自己的实现：

1. 用一个影子类接收 pickle 里的 ``Tree``，把 ``(args, state)`` 原样存下；
2. 补上缺失的 ``missing_go_to_left`` 列（0 填充）；
3. 用**真正的** ``sklearn.tree._tree.Tree`` 重建，再 ``__setstate__``。

为什么补 0 不改变任何分数：``missing_go_to_left`` 只在**样本特征为 NaN** 时被读取，
而我们的输入是 Morgan 指纹位（0/1）与 RDKit 描述符，永不缺失。
``scripts/verify_tree_shim.py`` 用"把该列全改成 1、预测必须逐位不变"来证伪这一点。

注意：不要试图 ``class _T(Tree)`` 继承 Cython cdef 类——会 ``KeyError: '__pyx_vtable__'``。
"""
from __future__ import annotations

import os
import pickle

import numpy as np

PATCHED = False
_FILL = int(os.environ.get("MOLBO_TREE_SHIM_FILL", "0"))
_SHADOWED = 0


class _ShadowTree:
    """接收 pickle 里的 Tree 参数与状态，不做任何解释。"""

    def __init__(self, *args):
        self._args = args
        self._state = None

    def __setstate__(self, state):
        self._state = state


class _ShadowUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "sklearn.tree._tree" and name == "Tree":
            return _ShadowTree
        return super().find_class(module, name)


def _fix_state(state):
    nodes = state.get("nodes") if isinstance(state, dict) else None
    if nodes is None:
        return state
    names = nodes.dtype.names or ()
    if "missing_go_to_left" in names:
        return state
    dt = [(n, nodes.dtype[n]) for n in names] + [("missing_go_to_left", "u1")]
    filled = np.full(nodes.shape, _FILL, dtype=dt)
    for n in names:
        filled[n] = nodes[n]
    out = dict(state)
    out["nodes"] = filled
    # sklearn 1.4 起 tree_.value 由"类别计数"改为"比例"，predict_proba 直接读不再归一化。
    # 旧 pickle 存的是计数，故在此按最后一维归一化（和 sum>1 才动，新格式 pkl 不受影响）。
    vals = out.get("values")
    if isinstance(vals, np.ndarray) and vals.ndim >= 2:
        s = vals.sum(axis=-1, keepdims=True)
        if float(np.max(s)) > 1.0 + 1e-9:
            out["values"] = vals / np.where(s > 0, s, 1.0)
    return out


def _make_real(shadow):
    from sklearn.tree._tree import Tree as RealTree

    global _SHADOWED
    args = shadow._args
    n_features = args[0]
    n_classes = np.ascontiguousarray(args[1], dtype=np.intp) if len(args) > 1 else None
    n_outputs = args[2] if len(args) > 2 else 1
    tree = RealTree(n_features, n_classes, n_outputs)
    RealTree.__setstate__(tree, _fix_state(shadow._state or {}))
    _SHADOWED += 1
    return tree


def _rebuild(obj, seen=None):
    """把对象图里所有影子树替换成真树（就地改容器）。"""
    if isinstance(obj, _ShadowTree):
        return _make_real(obj)
    if isinstance(obj, (str, bytes, int, float, complex, bool, type(None), np.ndarray, np.generic)):
        return obj
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return obj
    seen.add(id(obj))
    if isinstance(obj, dict):
        for k in list(obj.keys()):
            obj[k] = _rebuild(obj[k], seen)
        return obj
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            obj[i] = _rebuild(v, seen)
        return obj
    if isinstance(obj, tuple):
        return tuple(_rebuild(v, seen) for v in obj)
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        for k in list(d.keys()):
            d[k] = _rebuild(d[k], seen)
        _fix_legacy_attrs(obj)
    return obj


def _fix_legacy_attrs(obj):
    """sklearn>=1.6 的 ``__sklearn_tags__`` 要求森林带 ``estimator`` 模板属性，
    而 <=1.3 存下来的 pickle 里没有。补一个**未拟合**的同类型模板即可。"""
    if hasattr(obj, "estimator") or not hasattr(obj, "estimators_") or not hasattr(obj, "criterion"):
        return
    try:
        from sklearn.tree import (DecisionTreeClassifier, DecisionTreeRegressor,
                                  ExtraTreeClassifier, ExtraTreeRegressor)
    except Exception:  # pragma: no cover
        return
    name = type(obj).__name__
    crit = obj.criterion
    extra = "Extra" in name
    if "Classifier" in name:
        tmpl = (ExtraTreeClassifier if extra else DecisionTreeClassifier)(criterion=crit)
    else:
        tmpl = (ExtraTreeRegressor if extra else DecisionTreeRegressor)(criterion=crit)
    obj.estimator = tmpl


def load_pickle_compat(path):
    """替代 TDC 的 ``load_pickled_model``：容忍旧版 sklearn 的 Tree pickle。"""
    with open(path, "rb") as fh:
        model = _ShadowUnpickler(fh).load()
    return _rebuild(model)


def patch() -> bool:
    """装上 shim（幂等）。只影响 TDC 的模型反序列化路径。"""
    global PATCHED
    if PATCHED:
        return False
    import tdc.chem_utils.oracle.oracle as _orc

    if not hasattr(_orc, "load_pickled_model"):
        raise RuntimeError("TDC 版本不匹配：找不到 load_pickled_model")
    _orc.load_pickled_model = load_pickle_compat
    PATCHED = True
    return True


def describe() -> dict:
    import sklearn

    return {
        "shim": "tdc_load_pickled_model/tree_missing_go_to_left",
        "patched": PATCHED,
        "fill": _FILL,
        "trees_rebuilt": _SHADOWED,
        "sklearn": sklearn.__version__,
    }
