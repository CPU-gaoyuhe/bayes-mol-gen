"""molbo —— 贝叶斯小分子生成实验包。

划域（谁写哪里，见 CONTRIBUTING.md）
----------------------------------
contracts.py     只读契约（组长独占）
oracle.py        oracle 适配（PMO / TDC）
gen/vae.py       SMILES VAE（组长）
gen/bfn/         2D BFN 骨干（实验 B）
gen/gflownet/    GFlowNet 外部基线（实验 B）
acq.py           采集函数，含 VP-EI（组长）
baselines/ppo/   latent PPO 基线（实验 A）
wp2/             校准-收益（实验 A）
loop.py          池化闭环（组长）
stats.py         汇总与检验（组长）
plot.py          相图与曲线（组长）
"""

__version__ = "0.1.0"
