# 答复：Caco2_Wang 单位与命中阈值（组长签字 v1）

> 2026-12-05 23:35 · 组长（lead 席）
> 针对 A 席《口径提议_Caco2阈值_v1.md》（分支 `docs/A-caco2-threshold`，sha `3f6d1f6`，已合入 `55eafc5`）

## 0. 裁定

**采纳选项 A：阈值 `-5.0`、方向 `ge`（`y ≥ -5.0` 为命中）。记预注册 Amendment A4。**

三条约束同时生效（缺一条则该附表作废）：

1. **理由的写法**：正文写阈值时只能写「物理惯例（10⁻⁵ cm/s 高渗透性判据）+ train 侧近平衡（0.462）」。
   **不得**把「test 基率低所以 EF 天花板 2.36」当作选择依据——那是拿 test 统计量挑口径，
   属事后选择（post-hoc）。天花板 2.36 只能作为**结果段的事后观察**出现，并标注「事后观察，
   非选择依据」。
2. **分位数阈值永久排除**（T5/T6）。理由：随划分变、每次重划分都要重算、不可复现。
3. **Caco2 只进附表**，不进主族 m=10（预注册已排除）。β 仍在 calib 选，
   附表必须写明 `calib − test` 基率差 = **+0.125**（T3）/ +0.011（T2），
   并注明这是 scaffold 划分的抽样后果，不是标签漂移。

## 1. 数字复核（我独立重算，逐位一致）

从 `data/tdc/caco2_wang.tab` + `configs/splits/caco2_wang.json` 独立重算，剔除 `conflict_rows`：

| 阈值 | train (625) | calib (91) | test (172) | EF 上限 |
|---|---:|---:|---:|---:|
| −6.0 | 0.822 | 0.835 | 0.948 | 1.06 |
| −5.5 | 0.669 | 0.692 | 0.703 | 1.42 |
| **−5.0** | **0.462** | **0.549** | **0.424** | **2.36** |
| −4.5 | 0.152 | 0.275 | 0.128 | 7.82 |

与 A 的提议表**逐位相同**；可评价数 625/91/172 也对（train 637−12、test 182−10）。
A 的算术没有问题，这次的问题只在**选择理由的合法性**，已在 §0.1 处理。

## 2. 单位

认可 `log10(表观渗透系数 Papp, cm/s)`，越大越好。证据是数值量级：
实测范围 −7.76～−3.51、中位 −5.13，与 Caco-2 的 Papp 典型量级 10⁻⁷～10⁻⁴ cm/s 精确吻合；
若是 nM 或 % 渗透率不可能是这个量级。

**但 A 说的「没有从 TDC 元数据直接读」我也复核不了**：E1 的 PyTDC 0.4.17
`tdc.metadata` **不含 Caco2 的数据集描述文本**（只有 `adme_dataset_names` 等名单，无描述串）。

⇒ 正文引用**原始文献 Wang et al. 2016（ADMET benchmark）的定义**，
不要写成「TDC 文档规定」，也不要写成「已由 TDC 元数据核实」。

## 3. 单位不是零风险的说明（进 Limitation）

Caco2 与 bbb/herg **不同量级不可比**：bbb/herg 是分类概率 [0,1]，Caco2 是连续 log 单位。
三端点附表只在**各端点内部**做方法比较（同 A2 的 oracle 内配对原则），
禁止跨端点比 `excess hit rate` 绝对值（同 D3）。

## 4. A 现在要做的事

1. `configs/A_wp2.yaml` 的 caco2 项写死 `hit_threshold: -5.0`、`hit_direction: ge`，**删掉**注释形式的占位。
2. `molbo/wp2/data.py` 的「必须显式传阈值」保持不变（这是好的显式失败，别改成默认值兜底）。
3. 正式跑 10 seed（1000–1009），输出 `runs_incoming/A/`，**不要**写 `runs/`。
4. 在 `molbo/wp2/预注册_WP2_v1.md` 追加 Amendment A4 记录（阈值冻结时点 + 本裁定链接）。
5. 单 seed 结果（`random 0.500 / mu_top 0.600 / ucb 0.600`）**不得**进任何表——1 seed 无统计意义，
   只作为管线贯通证据写在正文方法段或附录。

## 5. 复现命令

```bash
# 我用的复核（E1）
wsl -e bash -lc 'cd /mnt/i/论文/bayes-mol-gen/.agents/worktrees/lead-core-loop && \
  /root/envs/molbo-lead/bin/python - <<PY
import json,csv,numpy as np
rows=[float(d["Y"]) for d in csv.DictReader(open("data/tdc/caco2_wang.tab",newline="",encoding="utf-8"),delimiter="\t")]
sp=json.load(open("configs/splits/caco2_wang.json",encoding="utf-8"));conf=set(sp["conflict_rows"])
y=np.array(rows)
for th in (-5.5,-5.0):
    print(th,[ (len([i for i in sp["partitions"][k] if i not in conf]),
                round(float((y[[i for i in sp["partitions"][k] if i not in conf]]>=th).mean()),3))
               for k in ("train","calib","test")])
PY'
```
