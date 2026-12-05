#!/usr/bin/env python
"""原生对照：把 TDC 送进模型的特征矩阵抄下来，交给旧版 sklearn 原生加载的同一模型预测。

两段式：
  段 1（本脚本，在 E1 跑）：拦截 ``RandomForestClassifier.predict(_proba)``，
     记录 TDC 实际喂进去的 X 与 shim 路径下的输出；
  段 2（``/root/venvs/sk13``，sklearn 1.3.2 跑）：原生 ``pickle.load`` 同一个 pkl，
     对同一份 X 预测，与段 1 的输出比对。

用法：
    python scripts/verify_tree_shim_native.py dump jnk3 [gsk3b ...]
    /root/venvs/sk13/bin/python scripts/verify_tree_shim_native.py check jnk3
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
TMP = os.path.join(ROOT, ".agents")
PKL = os.path.join(ROOT, "oracle")


# --------------------------------------------------------------------------- #
# 段 2：旧版 sklearn 原生加载（不需要 tdc / torch）
# --------------------------------------------------------------------------- #
def check(name: str) -> int:
    import pickle

    import sklearn

    pkl = os.path.join(PKL, f"{name}_current.pkl")
    x_path = os.path.join(TMP, f"_{name}_X.npy")
    ref_path = os.path.join(TMP, f"_{name}_shim.npy")
    with open(pkl, "rb") as fh:
        model = pickle.load(fh)  # 原生加载：旧版 sklearn 认得旧 Tree dtype
    X = np.load(x_path)
    ref = np.load(ref_path)
    # 该 pkl 早于 n_features_in_ 属性；补上仅用于 sklearn 的入参校验，不参与计算
    if getattr(model, "n_features_in_", None) is None:
        model.n_features_in_ = int(X.shape[1])
    proba = model.predict_proba(X)
    # 取正类的列；TDC 的 score 就是正类概率
    col = list(model.classes_).index(1.0) if 1.0 in list(model.classes_) else -1
    pred = proba[:, col]
    same = bool(np.array_equal(pred, ref, equal_nan=True))
    diff = float(np.max(np.abs(pred - ref))) if ref.size else float("nan")
    out = {
        "schema": "tree_shim_native_check/v1",
        "oracle": name,
        "native_sklearn": sklearn.__version__,
        "pkl": os.path.relpath(pkl, ROOT),
        "n": int(ref.size),
        "max_abs_diff": diff,
        "bit_identical": same,
        "native_head": [round(float(v), 6) for v in pred[:5]],
        "shim_head": [round(float(v), 6) for v in ref[:5]],
    }
    path = os.path.join("configs", f"tree_shim_native_{name}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"{name:7s} native={sklearn.__version__} n={ref.size} "
          f"bit_identical={same} max_abs_diff={diff:.3e}")
    print(f"  native_head={out['native_head']}")
    print(f"  shim_head  ={out['shim_head']}")
    print(f"  -> {path}")
    return 0 if same else 1


# --------------------------------------------------------------------------- #
# 段 1：在 E1 抄特征矩阵
# --------------------------------------------------------------------------- #
def dump(names: list[str]) -> int:
    from sklearn.ensemble import RandomForestClassifier

    from molbo import _compat
    from molbo.oracle import make_oracle

    probe = json.load(open(os.path.join(TMP, "_probe_smiles.json"), encoding="utf-8"))
    orig_pp = RandomForestClassifier.predict_proba
    orig_p = RandomForestClassifier.predict
    captured: dict[str, np.ndarray] = {}

    def _pp(self, X, *a, **k):
        out = orig_pp(self, X, *a, **k)
        captured.setdefault("X", []).append(np.asarray(X, dtype=np.float64))
        return out

    def _p(self, X, *a, **k):
        out = orig_p(self, X, *a, **k)
        captured.setdefault("X", []).append(np.asarray(X, dtype=np.float64))
        return out

    RandomForestClassifier.predict_proba = _pp
    RandomForestClassifier.predict = _p
    try:
        _compat.patch()
        for name in names:
            captured.clear()
            o = make_oracle(name)
            sc = o.score(probe)
            if "X" not in captured:
                print(f"{name:7s} NO_CAPTURE  （模型未走 RF.predict / 未被加载）")
                continue
            X = np.vstack(captured["X"])[: len(sc)]
            np.save(os.path.join(TMP, f"_{name}_X.npy"), X)
            np.save(os.path.join(TMP, f"_{name}_shim.npy"), np.asarray(sc, dtype=np.float64))
            print(f"{name:7s} captured X={X.shape} dtype={X.dtype} "
                  f"score_finite={np.isfinite(sc).sum()}/{len(sc)} "
                  f"mean={np.nanmean(sc):+.4f}")
    finally:
        RandomForestClassifier.predict_proba = orig_pp
        RandomForestClassifier.predict = orig_p
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dump"
    rest = [a for a in sys.argv[2:] if a]
    if mode == "check":
        raise SystemExit(max(check(n) for n in rest) if rest else 2)
    raise SystemExit(dump(rest or ["jnk3"]))
