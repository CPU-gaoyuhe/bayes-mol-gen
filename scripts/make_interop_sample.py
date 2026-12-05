#!/usr/bin/env python
"""make_interop_sample —— 跨机一致性验收样例（组长席，12/06 交付）。

产出三个文件到 deliver/interop/：
    sample_110.smiles        100 条合法 + 10 条非法（非法串写死，固定顺序）
    reference_scores.csv     E1（/root/envs/molbo-lead）上 5 个 oracle 的参考分数
    README.md                复现命令、判据、以及"不一致该查哪里"

选样规则（完全确定性，不依赖随机数）：
    读 I:/论文/data/zinc250k.smiles（文档化文件，sha256 见 ZINC_SHA256），
    按文件顺序扫描，保留「可解析且首次出现」的 SMILES，取前 100 条。
    同一文件 + 同一规则 → 任何机器得到同一列表。

判据（写进 README）：
    oracle 分数（drd2/jnk3/gsk3b/qed/logp_sa）在相同权重、相同 RDKit 主版本下应逐位一致
    （abs diff ≤ 1e-9）。QED 与 logP-SA 跨 RDKit 版本允许漂移，但必须回报每列
    max_abs_diff 与 NaN 掩码是否一致；oracle 三列若漂移，属环境不一致，必须查。
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import rdkit
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "deliver" / "interop"

ZINC_SHA256 = "df0aa677c770f15c9943684d6600cba8e7076c67be6a090c12f24da3aaa55b70"
ZINC_CANDIDATES = (
    Path("data/zinc250k.smiles"),
    Path("../data/zinc250k.smiles"),
    Path("/mnt/i/论文/data/zinc250k.smiles"),
)
N_VALID = 100

# 10 条刻意非法的 SMILES，覆盖不同失败模式，顺序固定
INVALID = [
    "C1CC",                    # 环未闭合
    "c1cccc1",                 # 芳香环原子不足
    "C((C)",                   # 括号不配对
    "C[C@H](N)(C)(C)C",        # 碳超价
    "[Xx]",                    # 未知元素符号
    "N(=O)(=O)(=O)O",          # 氮超价
    "C%1CC",                   # 非法环闭合编号
    "CCCC(",
    "c1ccccc1-",               # 尾随连接符
    "not_a_smiles",            # 非 SMILES 字符
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_zinc() -> tuple[Path, str]:
    for c in ZINC_CANDIDATES:
        if c.exists():
            got = sha256_file(c)
            if got != ZINC_SHA256:
                raise SystemExit(f"{c} sha256 不符：{got} != {ZINC_SHA256}")
            return c, got
    raise SystemExit("未找到 zinc250k.smiles（候选：" + ", ".join(map(str, ZINC_CANDIDATES)) + "）")


def pick_smiles(src: Path) -> list[str]:
    out, seen = [], set()
    with src.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            smi = line.strip()
            if not smi or smi in seen:
                continue
            seen.add(smi)
            if Chem.MolFromSmiles(smi) is None:
                continue
            out.append(smi)
            if len(out) == N_VALID:
                return out
    raise SystemExit(f"{src} 有效分子不足 {N_VALID} 条")


def main() -> int:
    from molbo.oracle import make_oracle

    src, src_sha = load_zinc()
    valid = pick_smiles(src)
    smiles = valid + INVALID
    OUT.mkdir(parents=True, exist_ok=True)

    sp = OUT / "sample_110.smiles"
    sp.write_text("\n".join(smiles) + "\n", encoding="utf-8")
    sample_sha = sha256_file(sp)

    names = ("qed", "drd2", "jnk3", "gsk3b", "logp_sa")
    cols = {}
    for nm in names:
        o = make_oracle(nm)
        v = np.asarray(o.score(smiles), dtype=float)
        if v.shape != (len(smiles),):
            raise SystemExit(f"{nm}: 输出形状 {v.shape} != ({len(smiles)},)")
        cols[nm] = v
        n_nan = int(np.isnan(v).sum())
        print(f"[score] {nm:8s} valid={len(v)-n_nan:3d} nan={n_nan:2d} "
              f"min={np.nanmin(v):+.6f} max={np.nanmax(v):+.6f}")

    # 非法串必须全为 NaN，合法串必须全为有限值 —— 契约级断言
    for nm, v in cols.items():
        bad = np.isnan(v[len(valid):])
        if not bad.all():
            raise SystemExit(f"{nm}: 非法 SMILES 未被判为 NaN（契约要求 np.nan）")
        good = v[: len(valid)]
        if np.isnan(good).any():
            raise SystemExit(f"{nm}: 合法 SMILES 出现 NaN（{int(np.isnan(good).sum())} 条）")
    print("[assert] 非法串全 NaN / 合法串全有限  PASS")

    cp = OUT / "reference_scores.csv"
    with cp.open("w", encoding="utf-8", newline="") as fh:
        fh.write("idx,kind,smiles," + ",".join(names) + "\n")
        for i, smi in enumerate(smiles):
            kind = "valid" if i < len(valid) else "invalid"
            vals = ",".join("nan" if np.isnan(cols[nm][i]) else f"{cols[nm][i]:.12g}" for nm in names)
            fh.write(f"{i},{kind},{smi},{vals}\n")
    csv_sha = sha256_file(cp)

    readme = f"""# 跨机一致性验收样例（12/06 交付）

生成于 E1 = `/root/envs/molbo-lead`。**本文件由 `scripts/make_interop_sample.py` 生成，勿手改。**

## 文件与指纹

| 文件 | sha256 |
|---|---|
| `sample_110.smiles` | `{sample_sha}` |
| `reference_scores.csv` | `{csv_sha}` |

源文件 `zinc250k.smiles` sha256 = `{ZINC_SHA256}`（249,455 行，已在 `--source file:` 分支里强校验）。

## 内容

- `sample_110.smiles`：第 0–99 行合法（取自 ZINC250k，文件序首次出现的可解析分子），
  第 100–109 行**刻意非法**（10 种不同失败模式，顺序固定）。
- `reference_scores.csv`：`idx,kind,smiles,qed,drd2,jnk3,gsk3b,logp_sa`，共 110 行。
  `nan` 表示 oracle 判为不可评价——**这不是缺数据，是契约要求的行为**。

## 你（E2）要做的

1. 校验两个文件 sha256 与上表一致；不一致就停，不要继续。
2. 用**同一份 `sample_110.smiles`**、同一批 oracle 权重（`oracle/<name>_current.pkl`），
   按同一行序跑一遍，输出同格式 CSV。
3. 逐列比对：
   - **NaN 掩码必须完全一致**（哪些行是 nan，逐行相等）。不一致 = 非法/合法判定不同，
     通常是 RDKit 版本或清洗逻辑不同。
   - `drd2 / jnk3 / gsk3b`：`max_abs_diff` 必须 **≤ 1e-9**。这三个是同一 pkl 的模型输出，
     任何非零差异都是环境问题（权重不同、指纹参数不同、shim 未生效），必须查。
   - `qed / logp_sa`：允许跨 RDKit 版本漂移，但请回报每列 `max_abs_diff` 与漂移行号。
4. 回传：解释器、RDKit、Torch、CUDA、GPU、驱动、三个权重 sha256、逐列 `max_abs_diff`、
   NaN 掩码一致性布尔值。

## 已知版本差

E1 的 RDKit = `{rdkit.__version__}`；A 席清点用的 RDKit = 2026.09.3。
QED 与 logP-SA 由此可能漂移；三个 oracle 的分数**不应**漂移（同 pkl、Morgan 2048/radius 2）。

## 复现

```bash
python scripts/make_interop_sample.py
```
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print(f"[out] {sp}\n[out] {cp}\n[out] {OUT / 'README.md'}")
    print(f"[sha256] sample={sample_sha[:16]} csv={csv_sha[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
