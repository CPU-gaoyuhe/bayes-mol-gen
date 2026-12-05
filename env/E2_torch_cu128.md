# E2 环境说明（任务 A 机 / RTX 5060 Laptop）

> 环境号 `env_id = "E2"`（`molbo/contracts.py: ENV_IDS=("E1","E2","E3")`）。
> E2 与 E1 **不要求逐包相同**，要求的是：`requirements.base.lock` 相同 + torch 构建被显式 pin + 产物 manifest 写 `env_id="E2"`。

## 为什么必须分层

原 `requirements.lock` 只有一行 torch：`torch==2.15.0`（无本地版本标签）。这一行有缺陷：

- PyPI 上确有 `2.15.0`，按 PEP 440，`==2.15.0` 也匹配 `2.15.0+cu132` 这类本地标签（规格符无本地标签时忽略候选的本地标签）—— **所以它"装得上"，但装出来的不是 E1 实际用的那个构建**。
- 锁的作用是记录"我实际验证过的东西"。记录的与实际不一致，等于没锁。

故拆分：**共用部分进 `requirements.base.lock`，torch 按机器 pin。**

## 安装

```bash
# 0) 两台机器共同部分（195 个包，不含 torch）
pip install -r requirements.base.lock

# E1（WSL, CUDA 13.2）
pip install "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132

# E2（本机, RTX 5060 Laptop / 算力 sm_120 / driver 616.92）
pip install "torch==2.9.1+cu128" --index-url https://download.pytorch.org/whl/cu128
```

已验证事实：

- `torch 2.15.0+cu132` 在 `https://download.pytorch.org/whl/cu132` 真实存在（E1 上 `pip index versions torch --index-url ...` 列出 `2.15.0+cu132, 2.14.1+cu132, ...`）。
- `torch 2.9.1+cu128` 由 A 在 E2 上实测 GPU 矩阵乘通过（**我未在 E2 硬件上复验**，以 A 的实测为准）。
- E1 实测：Python 3.11.18 / numpy 1.26.4 / pyarrow 14.0.2 / rdkit 2023.9.6 / scikit-learn 1.9.1 / PyTDC 0.4.17 / torch 2.15.0+cu132（`torch.cuda.is_available()=True`）。

## 为什么 E2 必须 cu128

RTX 5060 Laptop 是 Blackwell（`sm_120`）。CUDA 12.8 之前的 PyTorch 构建不含 sm_120 内核，运行时要么报 `no kernel image is available for execution on the device`，要么静默回落到 CPU。torch ≥ 2.7 的 cu128 构建才带 sm_120。

## 必须与 E1 一致、**不随 lock 走的**三件事

1. **RDKit 版本差异被允许，但划分不许重算**：E1 = 2023.09.6，E2 = 2026.09.3。实测描述符差 `≤ 4.7e-12`（qed / logp_sa / drd2），实质逐位一致。但 Murcko scaffold 的**字符串写出**会不同 → 划分一律用 `configs/splits/<ep>.json` 里的索引，**永不在 E2 本地重算**。
2. **oracle 权重按 SHA-256 对齐**，不按版本号。三个权重哈希见 `docs/答复_A待确认清单_20261205.md` §1.1。
3. **sklearn 树 pickle 兼容层**：JNK3 / GSK3β 权重由 sklearn 0.23.0 生成，sklearn ≥ 1.3 直接加载会报 dtype 错；且若"修"得不彻底会静默输出非法概率（`tree_.value` 语义在 sklearn 1.4 从计数改为比例）。E2 上加载这两个权重必须走 `molbo.oracle` 的 `_TDCOracle`（内部 `molbo/_compat.py`），与 sklearn 1.2.2 原生加载已逐位对照 `max_abs_diff = 0`。

## manifest 要求

每个 E2 产物写：

```json
{"env_id": "E2", "torch": "2.9.1+cu128", "cuda": "<driver/toolkit 版本>", "gpu": "RTX 5060 Laptop (sm_120, 8151 MiB)"}
```

`env_id` 之外的字段放在 `manifest["env"]` 子对象里，不要动 `RunRecord` 的 22 个约定字段。
