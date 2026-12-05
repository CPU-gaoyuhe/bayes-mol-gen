# 仓库获取与协作入口

> 仓库：**https://github.com/CPU-gaoyuhe/bayes-mol-gen**（private，勿公开链接，课程严禁组间抄袭）
> 本文替代旧的"推 GitHub 操作单"——推送已完成，现在只需要知道怎么拿代码和怎么回传。

## 1. 首次获取

```bash
git clone https://github.com/CPU-gaoyuhe/bayes-mol-gen.git
cd bayes-mol-gen
git log --oneline -1          # 应看到最新提交
python -m molbo.contracts     # 契约自检，需 numpy
```

连不上网时用组长给的离线包：

```bash
git clone bayes-mol-gen.bundle bayes-mol-gen
```

## 2. 提交身份与分支

```bash
git config user.name  "你的名字"
git config user.email "你的邮箱"
```

- 只往 `feat/<席位>-<主题>` 分支推，**不直接推 main**；规则见 `CONTRIBUTING.md`
- 提交前先 `git pull --rebase`，冲突不要用 `-X ours` 糊过去
- 凭据（token / 私钥）绝不进仓库，也不写进任何 `.py` 与文档

## 3. 各席位拿什么

| 席位 | 权限 | 需要的目录 |
|---|---|---|
| 组长 | Admin | 全部；`molbo/contracts.py` 独占维护 |
| 实验 A、实验 B | Write | `molbo/`、`scripts/`、`data/`（自建有草稿）、`configs/` |
| Word 席 | Read | `docs/`、`report/`、`runs_incoming/` 汇总后的图 |
| PPT 席 | Read | `docs/`、`report/`、`slides/` |

邀请成员：仓库 → Settings → Collaborators → Add people（12/06 前完成）。其他组不加、不给公开链接。

## 4. 数据与产物不进 git

`runs/`、`pools/`、`ckpt/`、`*.parquet`、`*.pth`、`*.tar.zst` 已在 `.gitignore` 里挡住。
大文件走共享网盘 `molbo/{pools,runs_incoming/{A,B},ckpt}`，git 只装代码、文档、配置与图表脚本。

## 5. 推不上去怎么办

```bash
git format-patch -1 --stdout > ../A-$(date +%m%d).patch
```

补丁发给组长，由组长在能推的机器上 `git am`。这条兜底保证网络问题不会卡住 12/09 闸门。
