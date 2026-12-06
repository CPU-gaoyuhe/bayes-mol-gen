# WP2 汇总（formal）

- 端点：bbb_martins, herg
- seeds：[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009]
- 成功 run：20/20

| 端点 | 策略 | K | n_seed | hit_rate 均值 | excess AURC 均值 | EF 均值 |
|---|---|---:|---:|---:|---:|---:|
| bbb_martins | calibrated_ucb | 10 | 10 | 0.920 | -0.1345 | 1.210 |
| bbb_martins | calibrated_ucb | 25 | 10 | 0.900 | -0.1345 | 1.183 |
| bbb_martins | calibrated_ucb | 50 | 10 | 0.898 | -0.1345 | 1.181 |
| bbb_martins | calibrated_ucb | 100 | 10 | 0.921 | -0.1345 | 1.211 |
| bbb_martins | mu_top | 10 | 10 | 1.000 | -0.1658 | 1.315 |
| bbb_martins | mu_top | 25 | 10 | 1.000 | -0.1658 | 1.315 |
| bbb_martins | mu_top | 50 | 10 | 0.998 | -0.1658 | 1.312 |
| bbb_martins | mu_top | 100 | 10 | 0.960 | -0.1658 | 1.262 |
| bbb_martins | random | 10 | 10 | 0.680 | +0.0091 | 0.894 |
| bbb_martins | random | 25 | 10 | 0.744 | +0.0091 | 0.978 |
| bbb_martins | random | 50 | 10 | 0.740 | +0.0091 | 0.973 |
| bbb_martins | random | 100 | 10 | 0.738 | +0.0091 | 0.970 |
| bbb_martins | ucb | 10 | 10 | 1.000 | -0.1643 | 1.315 |
| bbb_martins | ucb | 25 | 10 | 1.000 | -0.1643 | 1.315 |
| bbb_martins | ucb | 50 | 10 | 1.000 | -0.1643 | 1.315 |
| bbb_martins | ucb | 100 | 10 | 0.959 | -0.1643 | 1.261 |
| herg | calibrated_ucb | 10 | 10 | 0.890 | -0.1172 | 1.202 |
| herg | calibrated_ucb | 25 | 10 | 0.884 | -0.1172 | 1.194 |
| herg | calibrated_ucb | 50 | 10 | 0.904 | -0.1172 | 1.221 |
| herg | calibrated_ucb | 100 | 10 | 0.825 | -0.1172 | 1.114 |
| herg | mu_top | 10 | 10 | 0.960 | -0.1429 | 1.296 |
| herg | mu_top | 25 | 10 | 0.948 | -0.1429 | 1.280 |
| herg | mu_top | 50 | 10 | 0.908 | -0.1429 | 1.226 |
| herg | mu_top | 100 | 10 | 0.844 | -0.1429 | 1.140 |
| herg | random | 10 | 10 | 0.780 | -0.0119 | 1.053 |
| herg | random | 25 | 10 | 0.752 | -0.0119 | 1.016 |
| herg | random | 50 | 10 | 0.740 | -0.0119 | 0.999 |
| herg | random | 100 | 10 | 0.738 | -0.0119 | 0.997 |
| herg | ucb | 10 | 10 | 0.970 | -0.1437 | 1.310 |
| herg | ucb | 25 | 10 | 0.924 | -0.1437 | 1.248 |
| herg | ucb | 50 | 10 | 0.910 | -0.1437 | 1.229 |
| herg | ucb | 100 | 10 | 0.842 | -0.1437 | 1.137 |
> 仅为描述性均值；配对检验由组长单点执行。
