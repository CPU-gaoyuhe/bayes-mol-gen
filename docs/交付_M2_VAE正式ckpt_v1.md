# 交付 M2：VAE 正式 checkpoint v1

**状态**：✅ 已产出。原承诺 12/10，实际 **2026-12-05 20:29** 完成，提前 5 天。

本机独占环境 E1（`/root/envs/molbo-lead`）产出；ckpt 本体 11.9 MB，按 `.gitignore` 不入库，跨机以 **sha256 校验**。

---

## 1. ckpt 规格

| 项 | 值 |
|---|---|
| 路径 | `ckpt/vae_l56.pt` |
| 大小 | 11,902,837 B |
| **sha256** | `4295d876648599c01e4cd16864a2ffe409eeab5022f032830866e1e76a026354` |
| `latent_dim` | **56**（A 的契约主值） |
| `vocab` | 38 |
| 架构 | GRU 序列 VAE（`SmilesVAE`），encoder/decoder 双向，`pad_len=120` |
| 训练设备 | CUDA |
| 推理默认 | CPU（`load_vae(path, device="cpu")`） |

`model_sha256` 与文件 sha256 已实测一致（`sha_match_file: True`）。

## 2. 训练配置与实测曲线

- **数据**：`I:\论文\data\zinc250k.smiles`（249,455 行，sha256 `df0aa677…55b70`）
  `total=249455  train=239455  holdout=10000  invalid_dropped=0`
- **超参**：`epochs=30  latent=56  batch=256  lr=1e-3  beta=0.020  warmup=3000  pad_len=120  seed=42`
- **耗时**：`wall_min=11.63`（单卡，远快于估算的 5.6 h）

| epoch | ce | kl | 先验采样合法率 |
|---|---:|---:|---:|
| 1 | 0.8112 | 25.92 | 0.567 |
| 28 | 0.4676 | 2.896 | 0.999 |
| 29 | 0.4661 | 2.918 | 0.9975 |
| 30 | 0.4654 | 2.925 | **0.9965** |

收敛平稳，末三轮合法率在 0.9965–0.999 之间，无发散。

## 3. 与 A 席接口契约（5 条）符合性

| # | 契约要求 | 实现位置 | 实测 |
|---|---|---|---|
| 1 | `load_vae(ckpt_path) -> VAE`，缺失不得静默退化 | `molbo/gen/vae.py::load_vae` | ✅ 缺文件抛 `FileNotFoundError` |
| 2 | `encode(smiles) -> (mu, logvar)`，形状 `(n, latent_dim)` | `VAE.encode` | ✅ `(50,56)` 双输出，float32 |
| 3 | `decode(z) -> list[str]`，**长度恒等于入参行数**，解不出给 `''` | `VAE.decode` | ✅ 50→50 全 str，0 空串；一维/空/形状错误均校验 |
| 4 | `latent_dim: int` | `VAE.latent_dim` | ✅ 56 |
| 5 | `ckpt_sha256: str`，空串=未知，不许编 | `VAE.ckpt_sha256` | ✅ 与文件 sha256 一致 |
| — | `decode` 必须**确定性**（argmax 不采样） | `greedy=True` | ✅ 两次同输入输出全同 |
| — | `sample(n, rng)`，rng 必填 | `VAE.sample` | ✅ 漏传抛 `TypeError` |

契约自测：`.agents/tmp_vae_contract.py` → **11/11 PASS**。
往返自测：`.agents/tmp_vae_roundtrip.py` → `ROUNDTRIP_OK`。

## 4. 质量实测（含弱点，不粉饰）

### 4.1 生成侧：强

- **先验采样合法率 0.9965**（训练期 2000 样本）／**0.98**（50 样本独立复核）
- 重建路径合法率 50/50 = 1.000，空串 0

### 4.2 潜空间：带信息、连续、鲁棒

| 检验 | 结果 | 判读 |
|---|---|---|
| 50 个不同真实分子 → 解码唯一数 | **36/50** | z 能区分分子，非 collapse |
| 50 个随机 z → 解码唯一数 | 45/50 | 先验采样有多样性 |
| z 插值 (25%/50%/75%) | 解出不同但合法的新分子 | 空间连续，可做潜空间优化 |
| mu + 0.05 噪声（mu 逐维 std≈0.06） | **40/50 输出不变** | 解码对 z 稳定 |

若发生 posterior collapse，唯一数会逼近 1；实测 36/50，可排除。

### 4.3 重建保真度：弱（必须写进 Limitation）

- **精确重建 0/50**
- **Tanimoto(重建, 原始) 均值 0.190、中位 0.177、最大 0.446**

原因判断：`beta=0.02` 下 KL 仅 2.93，模型优先学会了「生成合法 SMILES」这一语言建模能力，未充分学会「条件于 z 复原特定分子」；argmax 贪心解码相对 teacher forcing 存在 exposure bias，也会放大偏差。

**对下游的影响**：
- 池化主矩阵**不使用** VAE（用 Morgan FP + Tanimoto 核）→ 无影响。
- A 席 PPO-latent 走 `sample()` 从先验采样再解码，**不依赖重建** → 可用；但不得据此宣称「VAE 能高保真重建」。
- 论文若需「生成质量」论述，只能用合法率与多样性，**不能引用重建指标**。

## 5. 复现

```bash
# 训练（E1，约 12 分钟）
wsl -e bash -lc 'cd "<worktree>" && /root/envs/molbo-lead/bin/python scripts/train_vae.py \
  --data "/mnt/i/论文/data/zinc250k.smiles" --epochs 30 --latent 56 --out ckpt/vae_l56.pt'

# 校验（必须看到 sha_match_file: True 与返回的 sha 与本文档一致）
wsl -e bash -lc 'cd "<worktree>" && /root/envs/molbo-lead/bin/python .agents/tmp_vae_roundtrip.py ckpt/vae_l56.pt'
```

跨机使用时，`ckpt_sha256` 进 `RunRecord.manifest`，两个 run 的该字段不等即不得判为同编码器。

## 6. 对照实验（进行中，不阻塞本文档）

`--latent 128` 对照训练于 20:31 启动（约 21:35 完成）。目的：验证增大潜维能否改善 4.3 的重建保真度。若显著改善将在 v2 中切换并更新 sha256；若不改善，维持 l56 为正式版，理由是有 56 维已满足 A 的全部契约，且 A 的 `benches`/PPO 配置按 56 编写。

## 7. 已知局限汇总

1. 重建保真度低（见 4.3），不得用于「自编码压缩」类论述。
2. 训练 30 epochs 未完全收敛（合法率仍有 ±0.002 抖动），但已满足交付门槛。
3. 仅用 ZINC250k 训练，结构域外分子（如大环、金属）性能未验证。
4. `decode` 用贪心解码，长分子（>100 token）可能截断到 `pad_len`。
