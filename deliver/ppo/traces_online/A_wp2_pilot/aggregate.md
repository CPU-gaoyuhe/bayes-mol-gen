# WP2 汇总（pilot）

- 端点：bbb_martins, herg
- seeds：[0, 1, 2, 3, 4]
- 成功 run：10/10

| 端点 | 策略 | K | n_seed | hit_rate 均值 | excess_aucr 均值 | EF 均值 |
|---|---|---:|---:|---:|---:|---:|
| bbb_martins | calibrated_ucb | 10 | 5 | 0.660 | -0.0994 | 0.868 |
| bbb_martins | calibrated_ucb | 25 | 5 | 0.760 | -0.0994 | 0.999 |
| bbb_martins | calibrated_ucb | 50 | 5 | 0.856 | -0.0994 | 1.126 |
| bbb_martins | calibrated_ucb | 100 | 5 | 0.896 | -0.0994 | 1.178 |
| bbb_martins | mu_top | 10 | 5 | 1.000 | -0.1603 | 1.315 |
| bbb_martins | mu_top | 25 | 5 | 1.000 | -0.1603 | 1.315 |
| bbb_martins | mu_top | 50 | 5 | 0.980 | -0.1603 | 1.289 |
| bbb_martins | mu_top | 100 | 5 | 0.954 | -0.1603 | 1.254 |
| bbb_martins | random | 10 | 5 | 0.680 | +0.0082 | 0.894 |
| bbb_martins | random | 25 | 5 | 0.760 | +0.0082 | 0.999 |
| bbb_martins | random | 50 | 5 | 0.736 | +0.0082 | 0.968 |
| bbb_martins | random | 100 | 5 | 0.746 | +0.0082 | 0.981 |
| bbb_martins | ucb | 10 | 5 | 1.000 | -0.1593 | 1.315 |
| bbb_martins | ucb | 25 | 5 | 1.000 | -0.1593 | 1.315 |
| bbb_martins | ucb | 50 | 5 | 0.992 | -0.1593 | 1.304 |
| bbb_martins | ucb | 100 | 5 | 0.958 | -0.1593 | 1.260 |
| herg | calibrated_ucb | 10 | 5 | 0.960 | -0.1591 | 1.296 |
| herg | calibrated_ucb | 25 | 5 | 0.952 | -0.1591 | 1.286 |
| herg | calibrated_ucb | 50 | 5 | 0.944 | -0.1591 | 1.275 |
| herg | calibrated_ucb | 100 | 5 | 0.890 | -0.1591 | 1.202 |
| herg | mu_top | 10 | 5 | 0.900 | -0.1382 | 1.215 |
| herg | mu_top | 25 | 5 | 0.936 | -0.1382 | 1.264 |
| herg | mu_top | 50 | 5 | 0.904 | -0.1382 | 1.221 |
| herg | mu_top | 100 | 5 | 0.844 | -0.1382 | 1.140 |
| herg | random | 10 | 5 | 0.680 | +0.0222 | 0.918 |
| herg | random | 25 | 5 | 0.696 | +0.0222 | 0.940 |
| herg | random | 50 | 5 | 0.712 | +0.0222 | 0.962 |
| herg | random | 100 | 5 | 0.732 | +0.0222 | 0.989 |
| herg | ucb | 10 | 5 | 0.940 | -0.1445 | 1.269 |
| herg | ucb | 25 | 5 | 0.944 | -0.1445 | 1.275 |
| herg | ucb | 50 | 5 | 0.912 | -0.1445 | 1.232 |
| herg | ucb | 100 | 5 | 0.842 | -0.1445 | 1.137 |
> 仅为描述性均值；配对检验由组长单点执行。
