# S10 平地首轮验证结果与提速路线

日期：2026-09-06。结论：**训练链路与平地数值配置已验证；本轮两个 checkpoint 都存在能力退化，不替换官方 model0。**

## 1. 关键结果

以下均采用 2.5 ms 物理步长、50 Hz 策略、相同种子与名义初态、无观测噪声、零执行器延迟。31 组命令各 10 个环境，共 310 回合。model_100 是保存时 iteration=100 的中途 checkpoint，model_499 是 500 次更新后的末版。

| 指标 | 官方 B0 | model_100 | model_499 |
|---|---:|---:|---:|
| 停止判定通过 | 270/310（87.1%） | 306/310（98.7%） | 302/310（97.4%） |
| 失败回合 | 7/310 | 4/310 | 0/310 |
| 零命令平均 vx，m/s | -0.0461 | +0.0149 | -0.0400 |
| vx=+2 实际速度，m/s | 2.0025 | 1.8973 | 1.6056 |
| vx=+0.25 实际速度，m/s | 0.2109 | 0.3064 | 0.3973 |
| vy=+0.25 实际速度，m/s | -0.00016 | 0.02360 | -0.000034 |
| vy=-0.5 的 y 轴 RMSE，m/s | 0.2035 | 0.4133 | 0.2816 |
| yaw=+0.5 的 yaw RMSE，rad/s | 0.3594 | 0.4745 | 0.2698 |

model_499 的停止、失败数和部分转向误差改善，但 2 m/s 直行与部分低速控制退化；model_100 的停止较好，侧移和转向更弱。**提高纯轴采样并保留 10% 快直行样本，在本轮预算内没有得到全面改善。** 不据此断言该路线长期训练必然失败，也不自动续训来补结果。

原始分组与逐回合证据：[官方 B0](../../artifacts/s10_flat_20260906/B0_dtcheck/fixed.json)、[model_100](../../artifacts/s10_flat_20260906/B1_100/fixed.json)、[model_499](../../artifacts/s10_flat_20260906/B1_499/fixed.json)、[分组对照 JSON](../../artifacts/s10_flat_20260906/evidence/comparison.json)、[93 行对照 CSV](../../artifacts/s10_flat_20260906/comparison.csv)。完整命令和执行过程见 [执行任务原始记录](s10_flat_server_validation_20260906.md)。

停止通过只表示末段平移与 yaw 均低于 0.05，并维持至少 0.5 s；不等于前面的速度命令也完成。失败环境的有效跟踪片段仍进入分组均值，需同时阅读失败率与 sample_count。固定初态的 10 个重复不是 10 种鲁棒性工况。

## 2. 先修复了仿真步长问题

原 5 ms／decimation=4 配置在零轮速目标下也出现轮速正负交替增长。逐轮、逐物理子步限扭比例达到 83.56%；它与完整矩阵中“至少一只轮限扭”的约 97% 控制采样占比是不同统计口径。

仅改为 2.5 ms／decimation=8，保持策略周期 20 ms、原质量、惯量、增益和限值，完整 B0 的至少一轮限扭采样占比降至约 0.0854%。两秒短对照中，2.5 ms 和 1 ms 均零限扭；官方停止 actor 在 1–2 s 的轮速 RMS 分别为 0.5797、0.5573 rad/s。

首轮平地配置因此采用 2.5 ms。DelayedPD 的延迟缓存按物理子步推进，训练改用 0–2 步，保持最多 5 ms，离散值为 0／2.5／5 ms；固定评估始终零延迟。其他方向配置没有随本次整合自动改动。

证据：[5 ms](../../artifacts/s10_flat_20260906/control_5ms/trace.csv)、[2.5 ms](../../artifacts/s10_flat_20260906/control_2p5ms/trace.csv)、[1 ms](../../artifacts/s10_flat_20260906/control_1ms/trace.csv)。原 [5 ms B0](../../artifacts/s10_flat_20260906/B0/fixed.json) 保留为故障证据，不用于判断训练带来的提升。

## 3. 训练与评估范围

- 官方 actor：57→512→256→128→16，ELU，仅复制 actor。critic、optimizer、iteration 与探索分布重新建立，初始 std=0.2；[初始化记录](../../artifacts/s10_flat_20260906/training/actor_warmstart.json)。
- 平地：物理 plane、57D actor、60D critic、16D 动作。名义物理参数，训练有观测噪声和最多 5 ms 执行器延迟，评估关闭两者。自身碰撞仍关闭，未做实机、随机地形或随机初态验收。
- 命令：基础 vx／vy／yaw 均 ±0.5；停止 15%、纯 vx 15%、纯 vy 25%、纯 yaw 20%、前向 0.5–2 m/s 保持样本 10%、组合 15%。沿用原奖励及 PPO；未新增采样器或自动升档机制。
- smoke：64 环境、10 轮；正式：1024 环境、500 轮、seed=42。先评估末版，再复核现有 model_100，没有追加训练。
- 固定评估：seed=12345，3 s 起始零命令、10 s 目标命令、7 s 停止；5–13 s 统计稳态，3–5 s 单列加速过渡。每次改命令后先刷新观测，失败后排除自动重置数据。
- GPU 容器墙时：smoke 39.098 s、正式训练 839.446 s、末版评估及首次渲染编译 350.492 s、中途模型评估 85.788 s；合计 **1314.824 s＝21.914 min**。此 B1 预算口径不包含 B0 与控制诊断；[逐容器预算和命令](../../artifacts/s10_flat_20260906/evidence/budget.json)。

服务器根目录为 `/data/rl_training/s10_flat_20260906_2c9b`。正式源码为 `source_b1`，checkpoint 位于：

```text
runs/rsl_rl/s10_flat_20260906/2026-09-06_13-43-17_B1_low_speed_retention/
  model_100.pt
  model_499.pt
```

两个模型均保留为实验产物，未覆盖 `pretrained/s10/policy.onnx`，未导出为部署替代品。训练参数、检查与标量保存在 [training](../../artifacts/s10_flat_20260906/training/params/env.yaml)、[checkpoint 检查](../../artifacts/s10_flat_20260906/training/final_checkpoint_check.json)、[训练标量](../../artifacts/s10_flat_20260906/training/training_scalars.json)。

[model_499 广角视频预览](../../artifacts/s10_flat_20260906/B1_499/videos/play/review_360p.mp4) 录制时配置选择 env200，但主任务查看 10 s 帧后确认实际画面包含多个未标注环境，不能可靠地独立识别该组。该视频只作整体预览，不作为单组失败／成功的特写证据。

## 4. 下一轮先解决什么

1. **低速侧移／转向的“不响应区”。** 官方和本轮模型在 vy=0.25、部分小 yaw 指令下几乎不动。先按这些纯轴命令统计跟踪奖励与姿态／动作正则的实际贡献，再只改一个已证实冲突的奖励项。本轮只能证明命令覆盖调整不够，尚未证明具体哪个正则是根因。
2. **把能力保持写入选模依据。** 本轮 10% 的快直行样本未保住 2 m/s 表现。下一次先对已有 0.25／0.5／1／2 m/s 直行组设置可接受的误差与失败界限，再评估提高保持样本比例这一单变量；若仍遗忘，再考虑仅对官方已验证合格的直行状态加 actor 行为约束。不要约束官方本来就弱的侧移／小转向。
3. **通过后再扩速度。** 按 0–2、2–4 m/s 等区间建立独立评估与通过条件，保留低速、倒退、停止和转向。晋级依据当前区间的实际成功率与误差，不能仅按训练轮数或总 reward 自动升档。

这些是下一轮方案，尚未执行。当前不增加历史网络／更大 actor，也不把仿真数值修复记作训练成绩。

## 5. 8 m/s 与论文／开源基准

[S10 官方产品页](https://deeprobotics.cn/robot/index/lynxs10.html) 明确宣称平地极限速度 8 m/s；页面没有证明本仓库公开 ONNX 就是该演示策略，也未给出本轮可复现的持续时间和测试条件。

本轮命令矩阵最高只到 2 m/s，**没有测得 S10 或官方 actor 的最高速度**。仓库轮半径 0.081 m，65.5 rad/s 的纯滚动换算为 5.3055 m/s；8 m/s 对应约 98.77 rad/s。运行时声明 65.5，但原数值不稳时轮速瞬态曾超过该值，不能用这种超限当作高速能力。进入 6–8 m/s 研究前需要核对真实轮半径、驱动器转速、扭矩—转速关系与对应仿真实现。

| 资料／项目 | 可作为本项目什么基准 | 使用边界 |
|---|---|---|
| [Rapid Locomotion via Reinforcement Learning，RSS 2022](https://arxiv.org/abs/2205.02824)；[开源代码](https://github.com/Improbable-AI/rapid-locomotion-rl) | 优先参考速度命令的 Grid Adaptive Curriculum；论文 Mini Cheetah 持续速度达 3.9 m/s | 旧 Isaac Gym、不同机器人；参考课程与评估方法，不照搬权重或安装栈 |
| [Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots，2024](https://arxiv.org/abs/2405.01792) | 轮足系统的运动控制与导航整体评估参考 | 任务和机型不同；论文结果不能直接成为 S10 的训练目标完成证据 |
| [Hybrid Internal Model，2023](https://arxiv.org/abs/2312.11460)；[HIMLoco](https://github.com/InternRobotics/HIMLoco) | 后续状态估计／适应能力的开源方法对照 | 当前先完成 57D 基线；不因为存在该方法就立即更换网络 |
| [A Reconfigured Wheel-Legged Robot for Enhanced Steering and Adaptability，2025](https://arxiv.org/abs/2507.22345)；[FLORES](https://github.com/ZhichengSong6/FLORES) | 轮足转向与适应性研究、任务设计参考 | 重构后的转向机构与 S10 不同，动作和性能不可直接横比 |

本项目最直接的性能基准仍是**相同物理／观测条件下的官方 S10 actor**。论文提供方法和外部结果，本轮的提升或退化由上面的固定矩阵判定。

## 6. 已整合的最小实现

- [平地配置](../../source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_s10/flat_env_cfg.py) 与独立 `Flat-57D-Deeprobotics-S10-v0` 注册。
- [固定评估](../../scripts/reinforcement_learning/rsl_rl/s10_flat_eval.py) 及现有 `play.py` 的平地／官方 ONNX 分支。
- [CPU 协议检查](../../scripts/reinforcement_learning/rsl_rl/test_s10_flat_eval.py) 与 [逐子步诊断](../../scripts/reinforcement_learning/rsl_rl/s10_flat_control_diagnostic.py)。

主目录整合后的 6 个 Python 文件 AST 与 CPU 协议检查通过；物理验证来自上述服务器运行，没有在缺少 Isaac Lab 的本机伪称复跑物理测试。
