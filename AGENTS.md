# Agent 操作说明

## 协作规则

未经用户明确同意，不使用子代理。
做AB测试前询问用户有没有这个必要。

## S10 实机硬件与传感器

涉及实机观测、感知、部署或 sim-to-real 时，先读取 [`docs/finals/s10_hardware_and_sensors.md`](docs/finals/s10_hardware_and_sensors.md)。该文档记录用户确认的前后双 AIRY、雷达 IMU、AGX／ARM 与部署环境，并区分可选 D435i、待核对接口和仿真专用信息。不要把理想高度扫描或仿真接触当成实机已提供的观测；新增硬件信息同时更新该文档及开发经验。

## 决赛本机训练

决赛默认在本机训练，需求状态和执行顺序见 [`docs/finals/development_progress.md`](docs/finals/development_progress.md)，开发中获得的新信息追加到 [`docs/finals/development_experience.md`](docs/finals/development_experience.md)。除非用户明确要求，不连接云服务器执行构建、训练或验证。

2026-09-13 用户确认：云服务器可以使用 4096 个并行环境。平地方向后续正式训练使用当前云服务器，默认 `num_envs=4096`；此前 128／256 是历史实验配置，不是用户指定上限或服务器容量上限。小规模接入检查与正式训练分开；若当前任务实测资源不足，记录具体原因与实际规模，不自动沿用 256。该约定不改变其他方向的执行位置，也不追加已结束实验的预算。

同日用户确认 M20 配方首轮为 **4096 环境 × 800 次 PPO 更新**，从官方 model0 actor 独立开始，无参考动作，使用 `Flat-M20-57D-Deeprobotics-S10-v0`。本次配置准备后由新对话启动，执行与验收见 [`docs/finals/s10_flat_m20_round1_prompt_20260913.md`](docs/finals/s10_flat_m20_round1_prompt_20260913.md)；800 是该首轮上限，不是后续各轮的默认预算。

2026-09-14 用户要求按 M20 Flat 原生配方重新训练，并确认 **4096 环境、先 1000 次观察、总上限 5000 次**；官方 model0 actor 热启动，其余全新。新任务 `Flat-M20-Native-57D-Deeprobotics-S10-v0` 直接继承官方 M20 Flat，只适配 S10 资产／关节观测顺序；恢复 .005×4、随机化与噪声、航向命令、原命令比例、lr=1e-3 adaptive、std=sqrt(.5) 跟踪尺度及原生有效奖励系数。不得沿用第三轮小学习率、残速项、额外 KL 停止规则或旧预算。用户随后明确本对话仅安排和代码验证，正式训练交给新对话；配置和4096环境零PPO检查已通过，交接见 [`docs/finals/s10_flat_m20_native_prompt_20260914.md`](docs/finals/s10_flat_m20_native_prompt_20260914.md)，详细对照见 [`docs/finals/s10_flat_m20_native_20260914.md`](docs/finals/s10_flat_m20_native_20260914.md)。

2026-09-06 起，平地、楼梯、鹅卵石、高台阶四个方向分别从官方 `pretrained/s10/policy.onnx` 的 actor 独立开始，critic、optimizer、探索分布与迭代计数按新实验建立。楼梯和高台阶使用专家参考轨迹。旧 HLC／LLC／teacher 尝试见 [`docs/archive/finals_hlc_llc_20260906/README.md`](docs/archive/finals_hlc_llc_20260906/README.md)；不从历史模型 resume，不将本轮平地 checkpoint 默认作为其他方向的起点。归档内的旧执行顺序已被本轮路线取代。

## 当前云 GPU 服务器

2026-09-14 平地 Native1000 结果后，用户明确要求对角交替转向、三轴零指令主动制动/保持、宽松最坏关节超差与实际轮速约束，并确认从Native1000完整续训 **4096环境、追加1000次后评估**（累计2000、原累计上限5000不自动用满）。新任务 `Flat-TurnStop-57D-Deeprobotics-S10-v0` 是明确的S10适配版：2.5ms×8，转向奖励独立于全局gait_level，保留M20命令/随机化/PPO；不锁轮或强制轮速目标为零。本轮用户要求覆盖原Native“无残速项”的限制，旧实验保持原样。当前对话只准备代码和零PPO验证，正式训练交给新对话，见 [`docs/finals/s10_flat_turn_stop_prompt_20260914.md`](docs/finals/s10_flat_turn_stop_prompt_20260914.md)。

2026-09-14 TurnStop2000 实机反馈后，用户确认下一轮所有运动保留适度默认姿态约束、启用有效的12腿关节action_rate/action_smooth；命令含超过死区的侧移或转向成分时，同时降低腿平滑惩罚并启用抬腿奖励，两者均覆盖混合命令，不能因vx非零或平移范数较大而关闭。新对话负责修改和训练，当前只交接prompt，代码尚未实现；详见 [`docs/finals/s10_flat_turn_stop_round2_prompt_20260914.md`](docs/finals/s10_flat_turn_stop_round2_prompt_20260914.md)。该prompt建议4096环境、TurnStop2000完整续训追加1000至累计3000，由用户发起新任务时采用，不表示本安排对话已启动或自动消耗剩余预算。

旧的容器云实例已经停用，不再连接 `paratera-isaac`，也不再使用仓库内的密码文件或连接脚本。

2026-09-06 用户新租服务器，并授权部署训练环境及小规模验收。当前服务器通过本机 `~/.ssh/config` 中的密钥别名连接。公网地址、密码和私钥不得写入仓库、日志或聊天：

```powershell
ssh paratera-rl-new
ssh paratera-rl-new "nvidia-smi"
```

服务器项目目录为 `/data/rl_training`，`/home/ubuntu/rl_training` 是指向它的符号链接。首次连接或服务器重建后，先检查系统、GPU、磁盘和 Docker：

```powershell
ssh paratera-rl-new "cat /etc/os-release; nvidia-smi; df -h / /data; docker version; docker compose version"
ssh paratera-rl-new "docker run --rm --gpus all --entrypoint nvidia-smi nvcr.io/nvidia/isaac-lab:2.3.2"
```

新服务器实测为 Ubuntu 22.04.5、单张 RTX 4090 24GB、10 vCPU、32GB 内存、50GB 系统盘和 150GB 数据盘。驱动已升级到 580.173.02，安装 Docker 29.1.3、Compose 2.40.3 和 NVIDIA Container Toolkit 1.20.0。

数据盘挂载于 `/data`。Docker `data-root` 为 `/data/docker`，containerd `root` 为 `/data/containerd`；两个服务均设置 `RequiresMountsFor=/data`。拉取镜像前检查系统盘和数据盘的可用空间。环境验收结果见 `docs/finals/development_experience.md`；正式训练预算与实验配置仍需按当前任务授权确定。

初赛服务器的 `bowen` 账户、独立项目副本和 `/srv/rl-share` 属于旧环境，并未在新服务器创建。初赛接入和并行验证说明已归档至 [`docs/archive/preliminary_20260820/server_collaboration.md`](docs/archive/preliminary_20260820/server_collaboration.md)。

构建和训练操作：

```powershell
ssh paratera-rl-new "cd /data/rl_training && docker compose build"
ssh paratera-rl-new "tail -f /data/provision/build.log"
ssh paratera-rl-new "cd /data/rl_training && docker compose run --rm rl scripts/tools/list_envs.py"
```

官方参考资料：[创建云服务器](https://ai.paratera.com/document/computer/compute/create)和[云服务器 Docker 排错](https://ai.paratera.com/document/computer/question/docker)。
