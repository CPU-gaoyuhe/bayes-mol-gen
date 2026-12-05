# 审查：PPOLatentPolicy + VAEBackbone 修改清单

- 审查人：组长（lead）
- 日期：2026-12-05
- 被审对象：PR #4 `fix/A-ppo-test-tempfile`（`46329b0`）、PR #5 `feat/A-ppo-policy`（`32edce3`、`654e4f5`）
- 对照基线：`origin/main` = `1f2a106`
- 结论：**可以合并**。零文件碰撞，契约遵循全部正确。下面 3 条不阻塞合并，但**必须在跑正式 run 之前改完**。

---

## 0. 先说不用改的（已逐项核对通过）

以下是我按契约逐条核过的，**都对，不要动**：

| 检查项 | 结论 |
|---|---|
| 是否越界改我的文件 | **零碰撞**。6 个文件全在 `molbo/baselines/ppo/` 下，`molbo/{contracts,loop,acq,oracle,stats,_compat}.py`、`scripts/` 一行未动 |
| 是否自己写编码器 | **没有**。按 §1.2 只做适配层，`load_backbone` 从 `molbo.gen.vae` 取，找不到就 `RuntimeError`、不静默退化 |
| `baselines/ppo/controls.py` 调用采集函数 | `from molbo.acq import make_acq` 直接调用，没有重写公式 |
| GP 核 | `GPSurrogate(kernel="tanimoto")`，与 Amendment A1 一致 |
| λ 半开管 | 从 `configs/vp_ei_lambda.json` 读，文件缺失**明确报错**而不是默认填 0——这条比我自己的 `run_bo.py` 处理得干净 |
| `run_id` 前缀 | 强制 `A_` |
| `oracle_name` 命名空间 | 自动加 `ppo:` 前缀，注释里引用了裁定 |
| `n_rounds` 整除 | `budget % n_rounds == 0` 硬约束已实现 |
| β 选法 | 完全照 §2.2：calib AURC、三档 `<0.005` 退 1.0、写 `beta_selected_on="calib"` |
| UQ 方法 | isotonic + `σ=√(p(1−p))`、distance 基线 `σ=1−max Tanimoto`、分类端点不跑 mc_dropout/evidential、Caco2 不跑——四条照办 |
| 潜向量可复现 | `policy.py:193` 用 `rng.integers` 派生 torch generator seed，不是直接 `torch.manual_seed` 全局污染 |

---

## 1. [P0] `ckpt_sha256` 允许空串和 `"stub"` 流入 manifest

**位置**：`molbo/baselines/ppo/vae_backbone.py:61`、`:108`、`:138`

```python
# :61  property checkpoint_sha256
value = getattr(self.vae, "ckpt_sha256", "")
return str(value or "")          # 空串 → manifest 里 ckpt_sha256 为空

# :138  StubVAE 默认值
ckpt_sha256: str = "stub",       # → manifest 里 ckpt_sha256 == "stub"
```

**为什么是 P0**：`ckpt_sha256` 不只是元数据，它是**配对检验的前提条件之一**（见 `docs/预注册_统计分析_v1.md`「配对前提」）。我出表时会断言同一族内的 run 共用同一个 `ckpt_sha256`。空串和 `"stub"` 都**能量过这条断言**——两个都叫 `"stub"` 的 run 会被判为「同编码器」，实际上它们可能来自不同的 StubVAE 表；空串则让断言退化成恒真。

后果不是崩，是**主表和在线表用了不同编码器却通过检查**。这正是 §1.2 那条「池化与在线两张表若用了不同编码器，`ckpt_sha256` 就失去意义」要防的事。

**建议改法**：

```python
def load_backbone(ckpt_path: str, *, latent_dim: int | None = None,
                  require_ckpt_sha: bool = True) -> VAEBackbone:
    ...
    vae = load_vae(str(ckpt_path))
    if require_ckpt_sha:
        sha = str(getattr(vae, "ckpt_sha256", "") or "")
        if not sha:
            raise RuntimeError(
                f"VAE ckpt={ckpt_path} 没有 ckpt_sha256。正式 run 必须能登记"
                "骨干指纹，否则跨表配对前提无法验证。若只是联调，请显式传"
                " require_ckpt_sha=False 并在 manifest 的 note 里标 pilot。"
            )
    return VAEBackbone(vae, latent_dim=latent_dim)
```

`StubVAE` 默认值建议改成 `ckpt_sha256: str = "stub"` → `"stub:unsafe"`，或直接要求构造时显式传入。原因：`"stub"` 太像一个合法指纹，半年后没人会怀疑；带 `unsafe` 字样的字符串在 grep 报告时会被一眼看见。

**验收**：
```bash
/bin/python -c "
from molbo.baselines.ppo.vae_backbone import VAEBackbone
class Weird:
    latent_dim = 56
    ckpt_sha256 = ''
    def encode(self, s): return __import__('numpy').zeros((len(s), 56))
    def decode(self, z): return ['CCO'] * len(z)
b = VAEBackbone(Weird())
print(repr(b.checkpoint_sha256))   # 现在允许 → ''
"
```
改完后，正式路径上这一步应该抛 `RuntimeError`。

---

## 2. [P1] `StubVAE` 的 56 维里有 54 维对输出无影响，但 docstring 没写

**位置**：`molbo/baselines/ppo/vae_backbone.py:146-148`

```python
def _index(self, z):
    key = np.abs(z[:, 0]) * 1_000_003 + np.abs(z[:, 1]) * 97
    return (key.astype(np.int64)) % len(self.table)
```

只有 `z[:,0]` 和 `z[:,1]` 参与取模，**其余 54 维完全被忽略**。

**为什么是 P1**：现在的 docstring 只写了「产出的分子与潜向量没有化学意义上的关系」，这句说的是「映射无意义」，但没说的是「**映射是退化的**」。差别在于：

- 用它测「链路是否连通」→ 正确用法，没问题；
- 用它测「策略能不能学会选分子」→ **会得到假结论**。策略在有效的那 2 维上无论学得多好，输出分布都和随机探索无差别；反过来，策略在其余 54 维上乱走也不会有任何后果。「PPO 在 stub 上学不到东西」这种观察，可能是维度退化造成的，而不是策略实现有问题。

如果这份 stub 只用于 smoke，那就在 docstring 加一行：

```
.. warning::
    ``_index`` 只读取 ``z[:, 0]`` 与 ``z[:, 1]``，其余 ``latent_dim - 2`` 维
    对输出**完全无影响**。因此本替身只能验证链路连通性，**不得**用于任何
    关于「策略学习能力」的判断——在退化映射上该结论无意义。
```

**可选改进**：如果想让 stub 变成全维有效的确定性哈希（不影响链路测试，还消除假结论），把 `_index` 改成：

```python
import hashlib

def _index(self, z: np.ndarray) -> np.ndarray:
    z = np.ascontiguousarray(z, dtype=np.float32)
    out = np.empty(len(z), dtype=np.int64)
    for i, row in enumerate(z):
        digest = hashlib.blake2b(row.tobytes(), digest_size=8).digest()
        out[i] = int.from_bytes(digest, "little") % len(self.table)
    return out
```

确定性、全维有效、分布均匀。代价是每行一次哈希，对 smoke 规模无所谓。

---

## 3. [P1] `VAEBackbone.sample` 在 `rng=None` 时静默使用固定种子

**位置**：`molbo/baselines/ppo/vae_backbone.py:92-94`

```python
def sample(self, n: int, rng: Any = None) -> List[str]:
    rng = rng if rng is not None else np.random.default_rng(0)
```

调用方忘记传 `rng`，**每次 sample 返回完全相同的一批分子**。不报错，只是探索静默失效。

**不建议**改成 `np.random.default_rng()`（无种子）——那样能跑了但不可复现，对本项目的危害不比静默重复小。**建议直接要求显式传入**：

```python
def sample(self, n: int, rng: Any = None) -> List[str]:
    if rng is None:
        raise ValueError(
            "sample 必须显式传 rng：默认值会让每次抽样返回同一批分子，"
            "探索静默失效；而无种子默认值又会破坏可复现性。"
            "联调时可传 np.random.default_rng(<seed>)。"
        )
```

然后确认所有调用点都已传 `rng`。

**验收**：
```bash
grep -rn "\.sample(" molbo/baselines/ppo/ | grep -v "rng="   # 期望为空
```

---

## 4. 我这边的配合（不需要你做任何事）

`vae_backbone.py` 这份适配层实际上替我把 VAE 的接口规格写死了，我按它实现 `molbo/gen/vae.py`，契约是：

| 接口 | 形状 / 语义 |
|---|---|
| `load_vae(ckpt_path: str) -> VAE` | 加载权重，失败要抛，不许返回半成品 |
| `VAE.encode(smiles: Sequence[str]) -> (mu, logvar)` | 两者均 `(n, latent_dim) float32` |
| `VAE.decode(z: np.ndarray) -> list[str]` | 长度**必须等于** `len(z)`，解不出给 `''`（**不许过滤**） |
| `VAE.latent_dim: int` | 56 主 / 128 备（定稿 §2） |
| `VAE.ckpt_sha256: str` | 权重文件 sha256，非空 |

其中两条是硬约束，我会在实现里显式保证：

1. **`decode` 长度恒等于入参行数**。过滤掉解不出的分子会让下游潜向量与分子错位，而且不报错。`''` 交给 `AccountingScorer` 判 `invalid`、记事件、不计费——这是「合法率可从日志复算」的实现基础。
2. **`decode` 必须确定性**。你的 `sample()` 是「抽 z → 调 decode」，如果我的 decoder 用随机采样或带 dropout，同一 z 会给出不同 SMILES，可复现性直接断。所以正式 decoder 走 argmax，不走 sample。

时间点不变：12/06 晚给骨架（接口可调用、能跑通 `load_vae` → `encode` → `decode`），12/08 20:00 给正式 ckpt + `ckpt_sha256`。在此之前你继续用 `StubVAE` 测链路，产出标 pilot。

---

## 5. 优先级小结

| # | 项 | 优先级 | 必须在何时之前改完 |
|---|---|---|---|
| 1 | `ckpt_sha256` 空串 / `"stub"` 可进 manifest | **P0** | 正式 run 之前（12/10 前） |
| 2 | `StubVAE` 维度退化未文档化 | P1 | 任何人用它下结论之前（现在加一行 docstring 即可） |
| 3 | `sample` 默认固定种子 | P1 | 12/10 前 |

三条都不阻塞当前合并。改完跑一遍 `python -m pytest molbo/baselines/ppo/tests/ -q` 确认 50 项仍全绿即可。
