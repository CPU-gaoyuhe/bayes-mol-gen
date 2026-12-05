# 裁定：WP2 端点评估口径 —— 不引入 TDC 预训练 oracle

- 裁定人：组长（lead）
- 日期：2026-12-05
- 状态：生效，覆盖 `molbo/wp2/预注册_WP2_v1.md` §2 的相应表述
- 适用对象：实验员 A（WP2 流水线）

## 1. 作废的原文

`molbo/wp2/预注册_WP2_v1.md` §2 写作「BBB/hERG 用 TDC 官方预训练模型（`oracle/bbb_martins_current.pkl` 等）」。

**该表述作废。** WP2 全部三个端点（`bbb_martins` / `herg` / `caco2_wang`）都**不加载任何 oracle 模型**。

## 2. 裁定

WP2 的收益评估**直接使用 test 分区的真实 label**，不经过任何预训练打分器。

## 3. 理由（三条，按重要性排序）

1. **口径一致性**：WP2 的主报量是 `excess hit rate@K` 与 `AURC`，两者的定义域都是「测试集中每个分子的真实 label」。若用 oracle 预测值做评估，等于用模型 B 的输出检验模型 A 的选择，引入一层与被测对象无关的代理误差，且该误差会随端点不同而漂移。

2. **无该依赖**：`molbo/oracle.py` 的 `PMO_ORACLES` 只含 `("qed", "drd2", "jnk3", "gsk3b", "logp_sa")`。`bbb_martins` / `caco2_wang` / `herg` 不在其中，`make_oracle()` 对它们直接失败（`configs/oracle_refstats.json` 已记为 `unknown_oracles`）。引入它们需要另外下载权重、登记 sha256、并重做一遍「旧版 sklearn 树 pickle」的兼容性原生对照——为一个用不上的依赖付出上述成本，不划算。

3. **减少一条跨机约束**：E2（A 机，RTX 5060 Laptop）因此不需要任何 `.pkl` 权重文件，也不需要复用 `molbo/_compat.py`。跨机一致性只依赖数据划分与 RDKit 版本。

## 4. 落地细则

- 评估标签：`y_true = test 分区上的 label`（`label == 1` 为命中）。
- `conflict_rows`：整行剔除，不进任何指标，单独报 `N_conflict`。可评价数见 `configs/splits/*.json`，注意**只有落在 test 分区的 conflict 行才扣减**（bbb 3 / caco2 10 / herg 0）。
- 预测侧（UQ、采集函数所需的风险量）一律来自 `molbo/wp2/uq.py` 在 **train 分区**上训练的模型，与 test 标签严格隔离；β 只在 calib 分区选。
- `configs/A_wp2.yaml` 中任何指向 `oracle/*.pkl` 的配置项应**删除**，不要注释掉——注释掉的配置会在半年后被重新启用。
- 命名空间不变：`wp2:hERG` / `wp2:BBB` / `wp2:caco2_wang`（`caco2_wang` 仍为推迟项，不进主族）。

## 5. 例外与边界

若将来要做「三个 TDC 端点也进**池化**口径」的扩展实验，那时才需要 TDC 权重（如 `oracle/drd2_current.pkl` 的处理方式：登记 sha256、走 `molbo/_compat.py`）。但那属于**池化表**，与 WP2 无关；且预注册已写明三个 TDC 端点不进主检验族。

**两张表永不合并、不做跨表比较**（见 `docs/答复_A问题清单_v1.1.md`）。

## 6. 核对方式

```bash
python -c "from molbo.oracle import PMO_ORACLES; print(PMO_ORACLES)"
# ('qed', 'drd2', 'jnk3', 'gsk3b', 'logp_sa')  ← bbb/herg/caco2 不在内，符合本裁定
```
