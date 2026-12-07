# A-1 UQ 维度描述性汇总

> 实验 A（urica001）· **只有描述量，不含 p 值**（检验归组长侧）
> 环境号 E2；划分 `configs/splits/*.json`（正式）；`tie_policy=seeded`。

来源：`runs_incoming/A/wp2_uq_records/records.csv`（480 行）

## 每格 n 与均值

| 端点 | UQ | 选点臂 | K | n | hit_rate 均值 | excess_AURC 均值 |
|---|---|---|---:|---:|---:|---:|
| bbb_martins | conformal | calibrated_ucb | 10 | 10 | 0.920 | -0.1345 |
| bbb_martins | conformal | calibrated_ucb | 25 | 10 | 0.900 | -0.1345 |
| bbb_martins | conformal | calibrated_ucb | 50 | 10 | 0.898 | -0.1345 |
| bbb_martins | conformal | calibrated_ucb | 100 | 10 | 0.921 | -0.1345 |
| bbb_martins | conformal | mu_top | 10 | 10 | 0.970 | -0.1594 |
| bbb_martins | conformal | mu_top | 25 | 10 | 0.980 | -0.1594 |
| bbb_martins | conformal | mu_top | 50 | 10 | 0.968 | -0.1594 |
| bbb_martins | conformal | mu_top | 100 | 10 | 0.956 | -0.1594 |
| bbb_martins | distance | ucb | 10 | 10 | 0.600 | +0.0378 |
| bbb_martins | distance | ucb | 25 | 10 | 0.520 | +0.0378 |
| bbb_martins | distance | ucb | 50 | 10 | 0.600 | +0.0378 |
| bbb_martins | distance | ucb | 100 | 10 | 0.686 | +0.0378 |
| bbb_martins | ensemble | mu_top | 10 | 10 | 1.000 | -0.1658 |
| bbb_martins | ensemble | mu_top | 25 | 10 | 1.000 | -0.1658 |
| bbb_martins | ensemble | mu_top | 50 | 10 | 0.998 | -0.1658 |
| bbb_martins | ensemble | mu_top | 100 | 10 | 0.960 | -0.1658 |
| bbb_martins | ensemble | ucb | 10 | 10 | 1.000 | -0.1643 |
| bbb_martins | ensemble | ucb | 25 | 10 | 1.000 | -0.1643 |
| bbb_martins | ensemble | ucb | 50 | 10 | 1.000 | -0.1643 |
| bbb_martins | ensemble | ucb | 100 | 10 | 0.959 | -0.1643 |
| bbb_martins | na | random | 10 | 10 | 0.680 | +0.0091 |
| bbb_martins | na | random | 25 | 10 | 0.744 | +0.0091 |
| bbb_martins | na | random | 50 | 10 | 0.740 | +0.0091 |
| bbb_martins | na | random | 100 | 10 | 0.738 | +0.0091 |
| herg | conformal | calibrated_ucb | 10 | 10 | 0.890 | -0.1172 |
| herg | conformal | calibrated_ucb | 25 | 10 | 0.884 | -0.1172 |
| herg | conformal | calibrated_ucb | 50 | 10 | 0.904 | -0.1172 |
| herg | conformal | calibrated_ucb | 100 | 10 | 0.825 | -0.1172 |
| herg | conformal | mu_top | 10 | 10 | 0.950 | -0.1299 |
| herg | conformal | mu_top | 25 | 10 | 0.936 | -0.1299 |
| herg | conformal | mu_top | 50 | 10 | 0.906 | -0.1299 |
| herg | conformal | mu_top | 100 | 10 | 0.825 | -0.1299 |
| herg | distance | ucb | 10 | 10 | 0.400 | +0.1145 |
| herg | distance | ucb | 25 | 10 | 0.520 | +0.1145 |
| herg | distance | ucb | 50 | 10 | 0.620 | +0.1145 |
| herg | distance | ucb | 100 | 10 | 0.700 | +0.1145 |
| herg | ensemble | mu_top | 10 | 10 | 0.960 | -0.1429 |
| herg | ensemble | mu_top | 25 | 10 | 0.948 | -0.1429 |
| herg | ensemble | mu_top | 50 | 10 | 0.908 | -0.1429 |
| herg | ensemble | mu_top | 100 | 10 | 0.844 | -0.1429 |
| herg | ensemble | ucb | 10 | 10 | 0.970 | -0.1437 |
| herg | ensemble | ucb | 25 | 10 | 0.924 | -0.1437 |
| herg | ensemble | ucb | 50 | 10 | 0.910 | -0.1437 |
| herg | ensemble | ucb | 100 | 10 | 0.842 | -0.1437 |
| herg | na | random | 10 | 10 | 0.780 | -0.0119 |
| herg | na | random | 25 | 10 | 0.752 | -0.0119 |
| herg | na | random | 50 | 10 | 0.740 | -0.0119 |
| herg | na | random | 100 | 10 | 0.738 | -0.0119 |

## 口径说明

- `hit_rate` 是 top-K 命中率；`excess_AURC = AURC − (1 − 基线阳性率)`，**越小越好**。
- 同一 `(端点, K)` 下的不同臂共享同一 test 集与 seed，可做配对比较；
  配对检验方法由组长侧按预注册执行（双侧 Wilcoxon `zero_method="wilcox"` + Holm）。
- `random` 臂与 UQ 无关，只出现一次（`uq=na`），作为各 UQ 臂的共同基线。
- 被排除的退化格（如 `mu_top@distance`）见各 run 的 `note` 与 `run_pilot.UQ_DEGENERATE`。
