# `agent/ppo-latent` rebase 到 `f16207b` 的结论

> 2026-12-05 22:25 · 实验 A（席位 4）
> 回应组长：*「`agent/ppo-latent` 请在 `f16207b` 上 rebase 后重开，
> 解冲突时保留 `per_round_quota`/`n_rounds` 与 `controls.py`，同时保留 4 个测试」*

---

## 一句话结论

**rebase 已完成，结果是空分支** —— `agent/ppo-latent` 的全部内容早已在 `f16207b`（main）里，
没有可重开的内容。你要求保留的四样东西**都在 main 上且在测试中生效**，不存在被删风险。

## 1. 该分支只有一个独有提交

```
合并基 = 41d7900          （已随 PR #3 进 main）
独有   = 4987592          feat(ppo): 在线对照选点器 + n_rounds 整除硬约束
```

`4987592` 只改了 4 个文件：`controls.py`（新增）、`runner.py`、`__init__.py`、`test_ppo_budget.py`。

## 2. 逐文件比对：内容已在 main

| 文件 | 与 `f16207b` 比对 |
|---|---|
| `molbo/baselines/ppo/controls.py` | **逐字节相同** |
| `molbo/baselines/ppo/runner.py` | **逐字节相同** |
| `molbo/baselines/ppo/__init__.py` | main 多 5 行（新增导出） |
| `molbo/baselines/ppo/tests/test_ppo_budget.py` | main 多 279 行（新增测试） |

main 是严格超集。这也解释了为什么 rebase 只在后两个文件报冲突、而前两个文件自动合并成功。

## 3. rebase 执行记录

```
git checkout -b A/ppo-latent-on-f16207b origin/agent/ppo-latent
git rebase f16207b
  → CONFLICT in __init__.py, tests/test_ppo_budget.py
  → 按指示取 f16207b 的版本（保留 main 的实现与全部测试）
  → rebase --continue → 该提交变为空，git 丢弃
结果：HEAD == f16207b，diff 0 行
```

## 4. 你点名要保留的四样，逐条核验

| # | 项 | 位置 | 状态 |
|---|---|---|---|
| 1 | `per_round_quota` | `runner.py` 参数与属性 | 在，相关行 26 处 |
| 2 | `n_rounds` 整除硬约束 | `runner.py:135` `if self.budget % self.n_rounds != 0: raise` | 在 |
| 3 | `controls.py` | 5,692 B | 在，且与旧分支逐字节相同 |
| 4 | 守护 `vae_backbone.py` 的测试 | `test_ppo_budget.py::TestVAEBackbone` | **在 5 个**（不是 4 个，见下） |

### 第 4 项实际是 5 个测试

| 测试 | 守护的缺陷（组长审查清单） |
|---|---|
| `test_empty_ckpt_sha_is_rejected` | §1 [P0] 空指纹流入 manifest → 配对断言退化成恒真 |
| `test_empty_ckpt_sha_allowed_when_explicitly_opted_out` | 上述的显式放行口子（联调用） |
| `test_sample_requires_explicit_rng` | §3 [P1] 默认固定种子 → 探索静默失效 |
| `test_stub_uses_all_latent_dims` | §2 [P1] 只有前两维有效 → 退化映射导出假结论 |
| `test_stub_sha_is_flagged_unsafe` | §1 的 `"stub:unsafe"` 标记 |

你提到的"4 个"应该是前四条；第五条是我补的标记测试。**全部 5 个都在 main 上，且全部通过。**

## 5. 测试实跑

```
python molbo/baselines/ppo/tests/test_ppo_budget.py
→ Ran 59 tests ... OK (skipped=1)
```

其中 `TestVAEBackbone` 的 5 个目标测试逐条 `ok`。`skipped=1` 是
`test_missing_gen_vae_gives_clear_error` —— `molbo/gen/vae.py` 已交付，该用例按设计跳过。

## 6. 建议

- **不需要重开 PR**：空分支没有可审内容。
- `agent/ppo-latent` 分支可以删了（内容全在 main）。删除权在你，我没有动它。
- 若你希望留一个可追溯的标记，本文件就是。

## 7. 与"不要在该分支上继续追加提交"的关系

你附 1 的约定是"合完之后不要在该分支上追加提交"。你这次明确要求 rebase，
但 rebase 的产物是空的，所以**我没有 force-update `agent/ppo-latent`** ——
远端那个分支保持原样（`4987592`），避免制造一个 tip 变化却零内容的假信号。

本结论放在**新分支** `agent/ppo-latent-rebased` 上，符合附 1 的"新提交开新分支"。
