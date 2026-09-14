# S10 平地实录软参考：接入用法与短测记录

日期：2026-09-11。本次将录制状态接入既有 Isaac Lab 平地环境的奖励，使用官方 `pretrained/s10/policy.onnx` 初始化 actor，critic、optimizer 和迭代计数独立建立。入口为 `scripts/reinforcement_learning/rsl_rl/s10_flat_reference_smoke.py`。这是有限的接入检查，尚未形成可替换官方模型的策略。

## 数据范围

输入来自 `goai26-s10-racing/artifacts/s10-recording-review-20260909/basic_flat_match` 中既有 `reference.npz` 和 `source.json`，原始录制和人工标注保持原样。

| 片段 | 录制 | 原始 source 时间 | 本轮用途 |
|---|---|---|---|
| forward | 144907 | 12–18 s | 前进参考 |
| backward | 144907 | 18–24 s | 后退参考 |
| turn | 144907 | 26–34 s | 正向 yaw 参考 |
| sideways | 144907 | 62–68 s | 正向 Y 侧移参考 |
| second_recording | 151931 | 24–32 s | 独立录制留出，未参与奖励 |

四条训练候选合计 26 秒；留出 8 秒。每隔 4 帧从已有 200 Hz 导出参考中取一个离散状态，得到 1300 个训练状态、400 个留出状态。没有把取样结果宣称为新的实测时间序列，也没有重写原参考。加载器检查关节名映射、时间递增、有效帧、有限数值、重力向量单位长度，以及录制级训练/留出分离。所有包仍是待人工确认的候选，`training_ready=false`。

## 奖励与原回放的区别

`s10_flat_reference.py` 提供 `FlatReferenceBank` 和 `flat_reference_reward`。按当前**仿真指令**分前进、后退、正向 yaw、正向 Y 侧移；停止、反向 yaw、负 Y 侧移及明显混合指令没有对应参考，本项奖励为零。没有镜像制造未录制动作。

同类候选中，对每个完整状态帧计算：

```text
score(frame) = 0.5 × exp(-mean((腿角误差 / 0.25 rad)²))
             + 0.2 × exp(-mean((轮速误差 / 5 rad/s)²))
             + 0.2 × exp(-mean((机身重力向量误差 / 0.25)²))
             + 0.1 × exp(-mean((机身角速度误差 / 1 rad/s)²))
reference_score = max(score(frame))
```

四项来自同一个参考帧，不分别拼接四个最有利的时刻。忽略轮子累计转角；参考 q 已由导出端执行 SDK 方向与零位转换，本端仅按关节名称重排。

本轮外层奖励系数为 0.5，叠加到既有平地的指令跟踪、稳定性和动作约束奖励上。Isaac Lab 奖励管理器按控制步长积分。原文件中的分通道权重均匀；本原型使用上面的固定核权重，后续扩展到质量权重不同的数据包时需明确接入。

这是一种逐状态软先验：不要求策略在第 N 秒追上录制第 N 秒，不锁机身，不在 rollout 中写回专家关节状态，不重建上一动作。环境正常 reset，策略自行输出 16D 动作；57D actor 没有增加相位、未来示范、雷达或接触真值输入。

它尚未学习状态转移概率或完整步态时序，也没有实现 AMP 判别器；相似度高不保证动作连续或任务完成。原录制 STEER 的量纲/时延以及 MOTION_INFO 速度尚未标定，本轮只做方向分组，不能称为“原始指令到原厂动作”的监督学习。不同速度下参考轮速、角速度与任务目标可能冲突，目前采用小权重短测，尚未调优。

## 本机复现

从 `rl_training` 仓库根目录执行。本机镜像实际上包含 Isaac Lab，正确入口为 `/workspace/isaaclab/isaaclab.sh -p`。不要把另一个仓库挂载到整个 `/workspace`，否则会遮住这个目录。

```powershell
# 首次创建；将参考目录替换为队友自己的解包路径。
docker run -d --name s10-flat-soft-reference --gpus all --ipc=host -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N --mount "type=bind,source=$($PWD.Path),target=/workspace/rl_training" --mount "type=bind,source=D:/Desktop/Code/goai26-s10-racing/artifacts/s10-recording-review-20260909/basic_flat_match,target=/references,readonly" -w /workspace/rl_training --entrypoint /bin/bash rl-training:isaaclab-2.3.2 -lc 'sleep infinity'

# 已有同名容器时用 docker start s10-flat-soft-reference。
docker exec s10-flat-soft-reference /workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/test_s10_flat_reference.py
docker exec s10-flat-soft-reference /workspace/isaaclab/isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/s10_flat_reference_smoke.py --headless --device cpu --reference_root /references --output artifacts/s10_flat_reference_20260911/my_smoke --num_envs 8 --iterations 4
docker stop s10-flat-soft-reference
```

输出目录必须是新的空目录。默认 8 环境、4 次更新；入口限制为最多 32 环境、20 次更新，供接入短测使用。参考文件由只读挂载读取。镜像未重建，未连接云服务器。

## 验收口径与产物

本轮环境是既有 `DeeproboticsS10Flat57DEnvCfg` 的平面、CPU PhysX、2.5 ms 物理步长、20 ms 控制步长；短测关闭观测噪声和执行器延迟，沿用固定评估的初始化设置。标准重置的关节随机化使用固定种子；训练前后检查 root/q/dq 初态逐字段一致。没有沿用此前 MJCF 导入回放的自建平板接触参数。

前后各用 8 环境、每组 2 个环境、4 秒固定指令对照：`vx=+1`、`vx=-1`、`wz=+1.5`、`vy=+0.3`。这些是人为定义的仿真任务指令，不是实录命令标签。只累计第一次 episode 的有效样本，提前终止后不把自动 reset 的状态算作持续完成。

`manifest.json` 记录数据来源、分组、字段语义、模型初始化和物理配置；`before.json` / `after.json` 记录固定指令结果，对应 NPZ 保存速度、参考分数、倾角及 alive 掩码；两个 `*_initial.npz` 保存初态核验依据。`training_entry.json` 记录本轮进入训练的四类指令及参考得分，`result.json` 记录参数实际变化和完成更新数。`smoke_checkpoint.pt` 仅为接入产物。

检查包括关节重排、参考有效帧、轮相位不参与奖励、未覆盖指令零奖励、留出录制不能混入训练、真实 57D 观测数值顺序、初始上一动作置零、ONNX actor 数值一致、参考奖励非零，以及 PPO 后参数改变且有限。

## 实际结果

最终四类均覆盖的输出为 `artifacts/s10_flat_reference_20260911/smoke_all_groups/`。8 个环境完成 4 次 PPO 更新，即 768 个环境控制步样本；每次更新 24 步、2 个学习 epoch、1 个 mini-batch。actor 相对官方初始化的最大参数变化为 `0.0005656481`；随机输入上的 ONNX 初始化最大输出误差为 `1.23978e-5`。四类训练入口参考得分均非零，实际 PPO 日志中参考奖励生效。

前后各 4 秒固定指令检查均为 **0/8 提前终止**。表中为同类两个环境的目标轴速度 RMSE 均值，包含启动过程；直行/侧移单位 m/s，转向单位 rad/s：

| 指令 | 官方初始化 | 4 次更新后 | 更新后最大观察倾角 |
|---|---:|---:|---:|
| 前进 vx=1 | 0.32600 | 0.31872 | 2.85° |
| 后退 vx=-1 | 0.25237 | 0.25052 | 5.29° |
| 转向 wz=1.5 | 0.36838 | 0.39311 | 3.89° |
| 侧移 vy=0.3 | 0.10813 | 0.10065 | 2.66° |

转向误差略增，所以不能把本次短测称为性能升级。完整 JSON 还包含非目标轴误差，不以这张简表替代所有方向的验收。这些是策略按仿真指令运行的短轨迹，不是原始 8 秒转向/6 秒侧移的逐帧 PD 重放；没有宣称旧 PD 侧翻已修复。

该目录的 `result.json` 为接入通过证据。`smoke` / `smoke_v2` 为首次保存接口报错；`smoke_v3` 仅完成训练前评估，随后 reset 推理模式报错；`smoke_v4` 已完成另一次 4 更新，但随机训练入口只覆盖三类，所以最终改为四类均覆盖的 `smoke_all_groups`。所有失败和中间产物保留；本次共完成 8 次带参考 PPO 更新，另外环境预检完成 1 次不带参考更新。未从中间 checkpoint 续训，每次都重新载入官方 actor。原始日志保留，未进行长程训练、留出 rollout 验收或实机部署。

## 本次经验

- 楼梯运动学回放、直接关节 PD 动力学复现、带软奖励的策略训练是三种不同验证。本轮保留转向与侧移实录，先前 PD 侧翻不作为删除录制的依据。
- 本机 Torch CUDA 张量可用，不代表 Vulkan/PhysX GPU 环境全部可用。此次明确以 CPU 物理与 CPU PPO 完成短测，日志仍有 Vulkan 驱动错误；尚未验收 GPU 大规模训练。
- RSL-RL 5.0.1 在 `learn()` 内初始化日志 writer，首次学习前使用 `runner.alg.save()` 保存官方 actor 初态；直接 `runner.save()` 会因 writer 尚未存在而报错。
- 仿真 tensor 缓存可能在推理模式创建，评估、评估后的 reset 必须保持一致的 `torch.inference_mode()` 上下文；不能只在策略前向处打开推理模式。
- 复核按录制分组留出，不能把同一录制的随机帧同时当训练和验证。本轮留出数据未参与奖励，也尚未完成留出动作的 rollout 验证。

下一步是扩大人工确认的方向/速度覆盖，加入运动到停止的过渡，并用同一固定评估集比较有无软参考的独立实验。长程训练前需要验证速度匹配、奖励冲突和步态时序；本轮短测不证明这些问题已经解决。

同日后续：用户授权沿本参考路线在本机训练基础步态，选择 500 次／2 小时上限。后续正式实验在 50 次更新因停车退化早停，完整结果见[基础步态训练记录](s10_flat_reference_training_20260911.md)；本文件中的 CPU 接入短测结果不变。
