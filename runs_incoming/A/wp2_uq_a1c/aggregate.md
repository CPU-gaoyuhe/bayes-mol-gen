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
| bbb_martins | mu_top | 10 | 20 | 0.985 | -0.1626 | 1.295 |
| bbb_martins | mu_top | 25 | 20 | 0.990 | -0.1626 | 1.302 |
| bbb_martins | mu_top | 50 | 20 | 0.983 | -0.1626 | 1.293 |
| bbb_martins | mu_top | 100 | 20 | 0.958 | -0.1626 | 1.260 |
| bbb_martins | random | 10 | 10 | 0.680 | +0.0091 | 0.894 |
| bbb_martins | random | 25 | 10 | 0.744 | +0.0091 | 0.978 |
| bbb_martins | random | 50 | 10 | 0.740 | +0.0091 | 0.973 |
| bbb_martins | random | 100 | 10 | 0.738 | +0.0091 | 0.970 |
| bbb_martins | ucb | 10 | 20 | 0.800 | -0.0633 | 1.052 |
| bbb_martins | ucb | 25 | 20 | 0.760 | -0.0633 | 0.999 |
| bbb_martins | ucb | 50 | 20 | 0.800 | -0.0633 | 1.052 |
| bbb_martins | ucb | 100 | 20 | 0.823 | -0.0633 | 1.082 |
| herg | calibrated_ucb | 10 | 10 | 0.890 | -0.1172 | 1.202 |
| herg | calibrated_ucb | 25 | 10 | 0.884 | -0.1172 | 1.194 |
| herg | calibrated_ucb | 50 | 10 | 0.904 | -0.1172 | 1.221 |
| herg | calibrated_ucb | 100 | 10 | 0.825 | -0.1172 | 1.114 |
| herg | mu_top | 10 | 20 | 0.955 | -0.1364 | 1.290 |
| herg | mu_top | 25 | 20 | 0.942 | -0.1364 | 1.272 |
| herg | mu_top | 50 | 20 | 0.907 | -0.1364 | 1.225 |
| herg | mu_top | 100 | 20 | 0.835 | -0.1364 | 1.127 |
| herg | random | 10 | 10 | 0.780 | -0.0119 | 1.053 |
| herg | random | 25 | 10 | 0.752 | -0.0119 | 1.016 |
| herg | random | 50 | 10 | 0.740 | -0.0119 | 0.999 |
| herg | random | 100 | 10 | 0.738 | -0.0119 | 0.997 |
| herg | ucb | 10 | 20 | 0.685 | -0.0146 | 0.925 |
| herg | ucb | 25 | 20 | 0.722 | -0.0146 | 0.975 |
| herg | ucb | 50 | 20 | 0.765 | -0.0146 | 1.033 |
| herg | ucb | 100 | 20 | 0.771 | -0.0146 | 1.041 |
> 仅为描述性均值；配对检验由组长单点执行。
