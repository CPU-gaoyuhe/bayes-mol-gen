# Caco2_Wang 附表 · RunRecord 汇总

> 预注册 Amendment A4：`y = log10(Papp, cm/s)`，命中 = `y >= -5.0`，方向 `ge`
> 种子 1000–1009（正式区间），10 seed × 4 策略 × 4 K = **160 条**

| 文件 | 内容 |
|---|---|
| `records.jsonl` | 每行一条完整记录（manifest + metrics + cell 摊平） |
| `records.csv` | 扁平表，pandas 直接读 |
| `checksums.txt` | 两文件 sha256 |

## 原始 run

在 `runs_incoming/A/caco2_formal/`（**已加入本地 git exclude，未提交**）：
160 个 run 目录、332 文件、1.4 MB。本目录的两个文件是它的无信息损失扁平化，
外部复核用这两个文件即可，不需要 160 个目录。

## 结论

**负结果**：代理迁移弱（Spearman 0.06–0.11），四策略在 K≤50 无法区分，
`mu_top`/`ucb` 在 K=10 时低于随机。详见 `docs/任务A/结果_Caco2正式表_v1.md`。

## 复现

```bash
python -m molbo.wp2.run_seeds --endpoints caco2_wang \
  --seeds 1000 1001 1002 1003 1004 1005 1006 1007 1008 1009 \
  --hit-threshold -5.0 --hit-direction ge --label formal \
  --out runs_incoming/A/caco2_formal
python -m molbo.wp2.export_records --runs runs_incoming/A/caco2_formal --out deliver/wp2/records_caco2
```

## 注意种子偏移

`run_pilot` 内部 `seed = 1000 + formal_seed` 派生集成模型种子。
外部复核脚本必须复刻这个偏移，否则 top-K 会不一致。
