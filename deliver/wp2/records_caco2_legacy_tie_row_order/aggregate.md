# WP2 汇总（formal）

- 端点：caco2_wang
- seeds：[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009]
- 成功 run：10/10

| 端点 | 策略 | K | n_seed | hit_rate 均值 | excess AURC 均值 | EF 均值 |
|---|---|---:|---:|---:|---:|---:|
| caco2_wang | calibrated_ucb | 10 | 10 | 0.190 | +0.0623 | 0.448 |
| caco2_wang | calibrated_ucb | 25 | 10 | 0.184 | +0.0623 | 0.434 |
| caco2_wang | calibrated_ucb | 50 | 10 | 0.196 | +0.0623 | 0.462 |
| caco2_wang | calibrated_ucb | 100 | 10 | 0.474 | +0.0623 | 1.117 |
| caco2_wang | mu_top | 10 | 10 | 0.260 | +0.0423 | 0.613 |
| caco2_wang | mu_top | 25 | 10 | 0.180 | +0.0423 | 0.424 |
| caco2_wang | mu_top | 50 | 10 | 0.180 | +0.0423 | 0.424 |
| caco2_wang | mu_top | 100 | 10 | 0.492 | +0.0423 | 1.159 |
| caco2_wang | random | 10 | 10 | 0.460 | +0.0035 | 1.084 |
| caco2_wang | random | 25 | 10 | 0.432 | +0.0035 | 1.018 |
| caco2_wang | random | 50 | 10 | 0.422 | +0.0035 | 0.994 |
| caco2_wang | random | 100 | 10 | 0.420 | +0.0035 | 0.990 |
| caco2_wang | ucb | 10 | 10 | 0.240 | +0.0459 | 0.565 |
| caco2_wang | ucb | 25 | 10 | 0.172 | +0.0459 | 0.405 |
| caco2_wang | ucb | 50 | 10 | 0.178 | +0.0459 | 0.419 |
| caco2_wang | ucb | 100 | 10 | 0.487 | +0.0459 | 1.147 |
> 仅为描述性均值；配对检验由组长单点执行。
