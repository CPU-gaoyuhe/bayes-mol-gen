# 实验 B 的 E3 工作站评分一致性验收

2026-12-07 在 B 席 Windows 工作站以 CPU 运行。使用 [E1 固定样例](../../interop/README.md) 的 100 条合法和 10 条非法 SMILES，保持原始行序。输入文件按 LF 校验 SHA-256，三个模型按原始字节校验 SHA-256，随后独立评分。无效分子按项目约定记录为 NaN。

**结果**　五列 NaN 位置全部与 E1 一致。三个模型列 DRD2、JNK3、GSK3B 的最大绝对误差依次为 2.78×10⁻¹³、0、0，均满足 10⁻⁹ 阈值。QED 和 logP–SA 的最大绝对误差分别为 4.99×10⁻¹³、4.67×10⁻¹²。五列超过 10⁻⁹ 的漂移行数均为 0。[实测摘要及环境版本](report.json) · [逐行独立评分](scores.csv)

**复算**　在仓库根目录使用实验 B 的评分环境执行下列命令，权重目录内须包含三份与摘要指纹一致的 `*_current.pkl`。工作站实测解释器为 `experiment_B/.venv/Scripts/python.exe`，独立依赖目录提供 PyTDC 0.4.1、sklearn 1.2.2、NumPy 1.26.4；PyTDC 采用与[集群启动脚本](../../../molbo/gen/gflownet/submit_full.sh)相同的 six.iteritems 兼容修正。本记录覆盖工作站评分，在训练集群复核时可用同一命令输出该节点的独立报告。

```bash
python deliver/B/environment/verify_e3.py --weights /path/to/verified/oracle --out runs/interop_E3
```
