#!/usr/bin/env python
"""scripts/build_pool.py —— 构建候选池（M3）：采样 → 一次性打全分 → parquet + manifest。

用法
----
    python scripts/build_pool.py --oracle drd2 --seed 0 --n 2000 \
        --source tdc:ZINC --out runs/_pools
    python scripts/build_pool.py --oracle qed --seed 0 --n 50000 \
        --smiles-file data/zinc250k.smiles --out pools

幂等：同 ``(oracle, seed, n)`` 已存在且合法数达标则直接跳过；否则补齐重跑。
失败分子（RDKit 解析失败）**保留在表内**，``ok=False``、``score=NaN``，
数量记进 manifest 的 ``n_invalid``，不许从池里删除。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from molbo.oracle import make_oracle  # noqa: E402


def _norm(smi: str) -> str:
    return smi.strip()


ZINC_LOCAL_CANDIDATES = (
    "data/zinc250k.smiles",
    "../data/zinc250k.smiles",
    "/mnt/i/论文/data/zinc250k.smiles",
)
# 组级决策 2026-12-05：官方池一律从本地文档化文件取源，禁运行时联网。
ZINC_SHA256 = "df0aa677c770f15c9943684d6600cba8e7076c67be6a090c12f24da3aaa55b70"


def load_source(spec: str, smiles_file: str | None, allow_network: bool = False):
    """取候选 SMILES 全集（去重前）。返回 (smiles, 解析到的路径或 None)。"""
    if smiles_file:
        with open(smiles_file, encoding="utf-8") as fh:
            raw = [_norm(x) for x in fh if x.strip()]
        return raw, smiles_file
    if spec.startswith("tdc:"):
        if not allow_network:
            raise SystemExit(
                f"禁止运行时联网取源（{spec}）：官方池必须用本地 ZINC 文件。\n"
                "  用法：--source file:zinc250k.smiles\n"
                "  确需联网请显式加 --allow-network-source 并说明原因。"
            )
        name = spec.split(":", 1)[1]
        from tdc.generation import MolGen

        data = MolGen(name=name).get_data()
        col = "smiles" if "smiles" in data.columns else data.columns[0]
        return [_norm(s) for s in data[col].tolist()], None
    if spec.startswith("file:"):
        want = spec.split(":", 1)[1]
        src = None
        for c in (want, *ZINC_LOCAL_CANDIDATES):
            if os.path.exists(c):
                src = c
                break
        if src is None:
            raise SystemExit(
                f"找不到本地源 {want!r}；候选：\n  " + "\n  ".join(ZINC_LOCAL_CANDIDATES)
            )
        with open(src, encoding="utf-8") as fh:
            raw = [_norm(x) for x in fh if x.strip()]
        got = sha256_text_list(raw)
        if want.endswith("zinc250k.smiles") and got != ZINC_SHA256:
            raise SystemExit(f"本地 ZINC sha256 不符：{got} != {ZINC_SHA256}")
        return raw, src
    raise SystemExit(
        f"未知来源 {spec!r}；用 --source file:zinc250k.smiles 或 --smiles-file"
    )


def sha256_text_list(xs: list[str]) -> str:
    h = hashlib.sha256()
    for x in xs:
        h.update(x.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--source", default="file:zinc250k.smiles")
    ap.add_argument("--allow-network-source", action="store_true",
                    help="允许运行时联网取源（默认禁止；官方池固定本地 ZINC）")
    ap.add_argument("--smiles-file", default=None)
    ap.add_argument("--out", default="pools")
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    pool_path = os.path.join(args.out, f"{args.oracle}_s{args.seed}.parquet")
    manifest_path = os.path.join(args.out, f"{args.oracle}_s{args.seed}.manifest.json")

    if os.path.exists(pool_path) and os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as fh:
            old = json.load(fh)
        if old.get("n_requested") == args.n and old.get("n_valid", 0) > 0:
            print(f"[skip] 已存在且完整：{pool_path}（n_valid={old['n_valid']}）")
            return 0

    raw, src_path = load_source(args.source, args.smiles_file, args.allow_network_source)
    # 去重后按 seed 定序采样：同 (source, seed, n) ⇒ 同一批分子（可复现）
    uniq = sorted(set(raw))
    rng = np.random.default_rng(args.seed)
    if len(uniq) < args.n:
        print(f"[warn] 源只有 {len(uniq)} 个唯一分子，少于请求 {args.n}，按实际数量构建")
        n = len(uniq)
    else:
        n = args.n
    idx = rng.choice(len(uniq), size=n, replace=False)
    smiles = [uniq[i] for i in idx]

    scorer = make_oracle(args.oracle)
    scores = np.full(len(smiles), np.nan, dtype=np.float64)
    for start in range(0, len(smiles), args.batch):
        chunk = smiles[start : start + args.batch]
        scores[start : start + len(chunk)] = scorer(chunk)

    import pandas as pd

    df = pd.DataFrame(
        {
            "smiles": smiles,
            "score": scores,
            "ok": np.isfinite(scores),
            "src": [args.source] * len(smiles),
        }
    )
    df.to_parquet(pool_path, index=False)

    n_valid = int(df["ok"].sum())
    manifest = {
        "schema": "pool_manifest/v1",
        "oracle": args.oracle,
        "seed": int(args.seed),
        "n_requested": int(args.n),
        "n_size": int(len(df)),
        "n_valid": n_valid,
        "n_invalid": int(len(df) - n_valid),
        "source": args.source,
        "source_sha256": sha256_text_list(smiles),
        "pool_sha256": _sha256_file(pool_path),
        "columns": {"smiles": "str", "score": "float64", "ok": "bool", "src": "str"},
        "env_id": "E1",
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(f"[ok] {pool_path}  n={len(df)} valid={n_valid} invalid={len(df)-n_valid}")
    print(f"     manifest: {manifest_path}")
    return 0


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
