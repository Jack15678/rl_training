# GPU 服务器协作接入（bowen）

这份说明可以直接发给 `bowen`。服务器公网地址、密码和私钥不写入仓库或聊天；管理员需要通过私聊单独提供 `HostName`。`bowen` 使用自己的 SSH 私钥登录，不使用服务器密码。

## 1. SSH 连接

在本机 SSH 配置文件中加入：

- Windows：`C:\Users\<你的用户名>\.ssh\config`
- Linux/macOS：`~/.ssh/config`

```sshconfig
Host paratera-bowen
  HostName <管理员私下提供的地址>
  Port 22
  User bowen
  IdentityFile ~/.ssh/id_ed25519_paratera_friend
  IdentitiesOnly yes
```

不要填写平台控制台的管理用户名，不要使用管理员的私钥。首次连接前应向管理员核对主机指纹：

```bash
ssh paratera-bowen
```

服务器上的现成项目副本位于：

```text
/home/bowen/rl_training
```

## 2. 直接上传和下载

以下命令在自己的电脑上运行。上传单个文件或目录：

```bash
scp local_file paratera-bowen:/srv/rl-share/uploads/
scp -r local_directory paratera-bowen:/srv/rl-share/uploads/
```

下载验证结果：

```bash
scp -r paratera-bowen:/srv/rl-share/results/ ./results/
```

交互式传输可使用 SFTP：

```bash
sftp paratera-bowen
```

Linux/macOS 也可以用 `rsync` 续传大目录：

```bash
rsync -av --progress local_directory/ paratera-bowen:/srv/rl-share/uploads/local_directory/
```

## 3. 通过 GitHub 传代码

服务器已经安装 Git，并验证可以访问 GitHub 公共仓库。现成的 `~/rl_training` 是服务器部署快照，不包含 `.git`；不要在里面直接执行 `git pull`。

需要标准 GitHub 工作流时，另建 Git checkout：

```bash
ssh paratera-bowen
mkdir -p ~/repos
git clone --recurse-submodules https://github.com/Jack15678/rl_training.git ~/repos/rl_training
```

拉取公共仓库不需要凭据。提交或推送时使用自己的 GitHub 账号、SSH key 或 token，不复制管理员的 GitHub 凭据。GitHub 上的代码可能落后于服务器部署快照；需要验证服务器当前代码时使用 `~/rl_training`，需要协作提交时使用 `~/repos/rl_training`。

## 4. 使用现成 Isaac Sim / Isaac Lab 环境

服务器已存在 `rl-training:isaaclab-2.3.2` 镜像，包含 Isaac Sim、Isaac Lab、RSL-RL 5.0.1、PyTorch 和 CUDA。直接复用，不需要安装 Conda、Isaac Sim 或 Isaac Lab，也不要先运行 `docker compose build`。

```bash
ssh paratera-bowen
cd ~/rl_training
nvidia-smi
docker compose run --rm rl scripts/tools/list_envs.py
```

环境枚举成功即表示 GPU、Docker、Isaac Sim/Lab 和项目代码可用。

## 5. 共享 checkpoint 和验证结果

```text
/srv/rl-share/checkpoints  管理员放置训练完成的 checkpoint
/srv/rl-share/results      bowen 放置验证结果
/srv/rl-share/uploads      双方临时交换文件
```

当前已发布的稳定上楼模型：

```text
/srv/rl-share/checkpoints/s10_stairs_stable_up_57d_model499.onnx
/srv/rl-share/checkpoints/s10_stairs_stable_up_57d_model499.pt
```

ONNX SHA-256 为 `676d45a611a665799e6f41da29b15c74d6e10e4d655cbe2fc04de3254ea003f2`。两份文件属于 `rlshare` 组，`bowen` 可以直接读取；ONNX 用于比赛 runner，`.pt` 用于 Isaac Lab 回放、评估或续训。

管理员发布 checkpoint：

```bash
cp ~/rl_training/logs/<run>/model_<iteration>.pt /srv/rl-share/checkpoints/
```

`bowen` 在容器中挂载共享目录并运行小规模验证：

```bash
cd ~/rl_training
docker compose run --rm \
  -v /srv/rl-share:/shared \
  rl scripts/reinforcement_learning/rsl_rl/play.py \
  --task=Step-Eval-Perceptive-Deeprobotics-S10-v0 \
  --headless \
  --num_envs=64 \
  --checkpoint=/shared/checkpoints/model_<iteration>.pt \
  --eval_episodes=100
```

任务名、checkpoint 文件名和评估参数按实际实验替换。验证生成的文件复制到共享结果目录：

```bash
cp <result_file> /srv/rl-share/results/
```

## 6. 同时使用 GPU

服务器只有一张 RTX 4090，训练和验证可以同时运行，但会共享显存和算力：

1. 启动前运行 `nvidia-smi`。
2. 验证先从 `--num_envs=64` 开始；显存不足或训练明显变慢时停止验证。
3. 后台容器名统一以 `bowen-` 开头，避免和训练容器重名。
4. 不停止、不删除不属于自己的容器。
5. 不运行 `docker compose down`、`docker system prune` 或 `docker volume prune`。

后台验证示例：

```bash
docker compose run -d --name bowen-validation \
  -v /srv/rl-share:/shared \
  rl <validation_command>

docker logs -f bowen-validation
```

## 7. 缺少 Python 依赖时

`bowen` 已有 Docker 权限，可以创建自己的派生镜像，但没有宿主机 `sudo`。不要覆盖共享镜像 `rl-training:isaaclab-2.3.2`；临时 `docker compose run --rm ... pip install` 在容器退出后也不会保留。

缺少依赖时，从现有镜像增加一层并使用独立标签。以下以 MuJoCo 为例，在服务器 shell 中运行：

```bash
docker build --network host -t bowen/rl-training:mujoco - <<'EOF'
FROM rl-training:isaaclab-2.3.2
RUN /workspace/isaaclab/isaaclab.sh -p -m pip install \
    --no-cache-dir \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    mujoco
EOF
```

需要让 Compose 使用派生镜像时，在 `~/rl_training/compose.override.yaml` 中写入：

```yaml
services:
  rl:
    image: bowen/rl-training:mujoco
```

随后照常运行 `docker compose run --rm rl ...`。只有确认需要某个依赖时才创建派生镜像。

## 8. 常见问题

- `Permission denied (publickey)`：确认 `User bowen`、私钥路径和 `IdentitiesOnly yes`；不要发送私钥排错。
- SSH 超时：确认使用管理员现有 SSH 配置里的 `HostName` 和端口 22，并检查云平台是否限制来源 IP。
- `permission denied` 访问 Docker：退出 SSH 后重新连接，使 `docker` 组权限生效。
- 拉取 PyPI 超时：使用上面的清华 PyPI 镜像和 `docker build --network host`。
- 主机指纹发生变化：停止连接并先联系管理员核验。
