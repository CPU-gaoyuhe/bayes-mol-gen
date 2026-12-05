# 推到 GitHub 的操作单（组长执行一次）

> 本机（`I:\论文\bayes-mol-gen`）已 `git init` 并完成首个提交，但**这台机器的 shell 连不出外网**
> （`curl` 对百度/码云都返回 000，`nslookup github.com` 返回 `::1`，git 报 `schannel: AcquireCredentialsHandle failed`）。
> 所以远端建仓与推送由你在**能上网的窗口**里做，全程 3 分钟。

## 0. 先确认哪台窗口能上网

```bash
nslookup github.com          # 返回 ::1 或被污染 → 这窗口不行
curl -I https://github.com   # 返回 HTTP/2 200 → 这窗口可以
```

浏览器能开 github.com 就够用（第 1 步用浏览器）；推送用官方 **Git for Windows** 的终端，别用 niugit 那个包（它的 OpenSSL 后端不可用，只剩 schannel）。

## 1. 浏览器建空仓

1. 打开 https://github.com/new
2. Repository name: **bayes-mol-gen**
3. 选 **Private**
4. **不要**勾 "Add a README file" / ".gitignore" / "license"（仓库非空会挡住首次推送）
5. Create repository

## 2. 改掉占位作者（首次推送前做，只需一次）

首个提交用了占位身份 `组内Git <group@local>`，推送前改成你自己的：

```bash
cd I:/论文/bayes-mol-gen
git config user.name  "你的名字"
git config user.email "你的GitHub邮箱（或 12345678+用户名@users.noreply.github.com）"
git commit --amend --reset-author --no-edit
```

`--amend` 会改写这一条提交的作者，历史干净、没有多余提交。

## 3. 推送（HTTPS + 令牌）

```bash
git remote add origin https://github.com/<你的用户名>/bayes-mol-gen.git
git branch -M main
git push -u origin main
```

**令牌怎么拿**：GitHub → Settings → Developer settings → Personal access tokens → **Fine-grained tokens** → Generate new token
- Repository access: 选 **Only select repositories** → 只勾 `bayes-mol-gen`
- Permissions → Repository permissions → **Contents: Read and write**（其余全 No access）
- 有效期设 90 天即可，用完随时撤销

首次 push 弹窗：用户名填 GitHub 用户名，**密码位置粘贴令牌**（不是登录密码）。Windows 凭据管理器会记住。

## 4. SSH 备选（已有 `~/.ssh/id_rsa`，更省事）

```bash
ssh -T git@github.com                                   # 认到 "Hi <用户名>!" 才继续
cat ~/.ssh/id_rsa.pub                                   # 公钥贴到 Settings → SSH and GPG keys
git remote set-url origin git@github.com:<你的用户名>/bayes-mol-gen.git
```

若 22 端口被挡，用 443：
```bash
# ~/.ssh/config
Host github.com
  HostName ssh.github.com
  Port 443
  User git
```

## 5. 邀请成员（12/06 前）

仓库 → Settings → Collaborators → **Add people**：

| 人 | 角色 | 说明 |
|---|---|---|
| 实验 A、实验 B | **Write** | 要推代码 |
| Word 席、PPT 席 | **Read** | 只取 `docs/` 与图，不需要推代码 |
| 其他组 | **不加** | 课程严禁组间抄袭，公开链接都不要给 |

## 6. 数据不进 git（这条最容易出事）

`.gitignore` 已经挡住 `runs/ pools/ ckpt/ *.tar.zst *.parquet`。数据走共享网盘，目录固定：

```
共享网盘/molbo/
├── pools/pools_v1.tar.zst
├── pools/MANIFEST.sha256          ← A/B 下载后必须 sha256 校验通过才能用
├── runs_incoming/A/runs_A_20261208.tar.zst
├── runs_incoming/B/
└── ckpt/                          ← 只有组长与 B 需要大权重时放
```

**为什么不用 Git LFS**：LFS 免费额度 1 GB、单文件超 100 MB 会直接拒收；我们的池子与 checkpoint 远不止这个量级，而且三台机器反复拉取会互相拖死。

## 7. 推不上去时的对照表

| 报错 | 原因 | 处理 |
|---|---|---|
| `schannel: AcquireCredentialsHandle failed` | 该 Git 包缺 OpenSSL 后端 | 换官方 Git for Windows，或改走 SSH |
| `nslookup github.com` → `::1` | DNS 被劫持 | 开代理后重试，或用 SSH 443 端口 |
| `SSL certificate problem` | 代理中间人证书 | 改走 SSH；**不要** `http.sslVerify=false` |
| `remote: Support for password authentication was removed` | 用了登录密码 | 换成 PAT 令牌 |
| `! [rejected] main -> main (fetch first)` | 建仓时勾了 README | `git pull --rebase origin main` 后重推，或删仓重建 |

## 8. 离线兜底（本机已生成）

仓库旁边有一个 `bayes-mol-gen.bundle`，把所有提交打包成单文件，适合"本机推不上去、换台机器推"：

```bash
# 在能上网的机器上
git clone bayes-mol-gen.bundle bayes-mol-gen
cd bayes-mol-gen && git remote add origin https://github.com/<用户名>/bayes-mol-gen.git && git push -u origin main
```

## 9. 推完做三件事

1. 把仓库链接发群里，A/B 立刻 clone 并按 `requirements.lock` 建环境（12/06 出）；
2. 回填 README 里"当前状态"的勾选，之后每天 22:00 更新；
3. 在 `docs/` 建 `贡献记录.md`，每人每周一行（做了什么、产出路径）——答辩问分工直接调出。
