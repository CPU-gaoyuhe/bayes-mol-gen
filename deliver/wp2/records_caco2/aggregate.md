# WP2 汇总（formal）

- 端点：caco2_wang
- seeds：[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009]
- 成功 run：40/40

| 端点 | 策略 | K | n_seed | hit_rate 均值 | excess AURC 均值 | EF 均值 |
|---|---|---:|---:|---:|---:|---:|
| caco2_wang | calibrated_ucb | 10 | 10 | 0.170 | +0.0620 | 0.401 |
| caco2_wang | calibrated_ucb | 25 | 10 | 0.168 | +0.0620 | 0.396 |
| caco2_wang | calibrated_ucb | 50 | 10 | 0.194 | +0.0620 | 0.457 |
| caco2_wang | calibrated_ucb | 100 | 10 | 0.474 | +0.0620 | 1.117 |
| caco2_wang | mu_top | 10 | 10 | 0.230 | +0.0450 | 0.542 |
| caco2_wang | mu_top | 25 | 10 | 0.172 | +0.0450 | 0.405 |
| caco2_wang | mu_top | 50 | 10 | 0.180 | +0.0450 | 0.424 |
| caco2_wang | mu_top | 100 | 10 | 0.491 | +0.0450 | 1.157 |
| caco2_wang | random | 10 | 10 | 0.460 | +0.0035 | 1.084 |
| caco2_wang | random | 25 | 10 | 0.432 | +0.0035 | 1.018 |
| caco2_wang | random | 50 | 10 | 0.422 | +0.0035 | 0.994 |
| caco2_wang | random | 100 | 10 | 0.420 | +0.0035 | 0.990 |
| caco2_wang | ucb | 10 | 10 | 0.230 | +0.0482 | 0.542 |
| caco2_wang | ucb | 25 | 10 | 0.164 | +0.0482 | 0.386 |
| caco2_wang | ucb | 50 | 10 | 0.178 | +0.0482 | 0.419 |
| caco2_wang | ucb | 100 | 10 | 0.485 | +0.0482 | 1.143 |
> 仅为描述性均值；配对检验由组长单点执行。
>
> 口径：protocol_revision=A7、tie_policy=seeded（逐 run 平局按该 run 的 seed 决定）。
> 本文件由 scripts/regen_caco2_aggregate.py 从权威记录投影生成，旧版（tie_seed=None）已封存于 ../records_caco2_legacy_tie_row_order/。
