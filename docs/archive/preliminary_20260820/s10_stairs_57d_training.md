# S10 57D 连续楼梯专用策略

## 目标与场景选择

本任务训练一个独立的连续上楼策略，导航在楼梯入口前主动切入、到达顶部后切回官方策略。官方 `policy.onnx` 保持不变；新策略只复用其 actor 权重作为初始化。

训练使用参数化规则楼梯，不直接在完整比赛场景训练。原因是规则楼梯能同时覆盖台阶数量、高度和深度，避免策略记住固定入口、朝向和单一几何。比赛 MuJoCo 场景是 held-out 验收环境；规则楼梯通过后再决定是否需要少量比赛场景微调。

任务 ID：

```text
Stairs-57D-Deeprobotics-S10-v0
```

## Observation 和 action

Actor 与官方 ONNX 保持完全一致的 57 维输入：

| Slice | 维度 | 内容 |
|---|---:|---|
| `0:3` | 3 | base angular velocity × 0.25 |
| `3:6` | 3 | projected gravity |
| `6:9` | 3 | command `[vx, vy, wz]` |
| `9:25` | 16 | 相对默认关节位置；轮位置清零 |
| `25:41` | 16 | 关节速度 × 0.05 |
| `41:57` | 16 | 上一步最终动作 |

Actor 不读取高度图。Critic 在训练时保留干净高度扫描和 base linear velocity，属于 asymmetric actor-critic 的仿真特权信息，不进入部署 ONNX。

动作仍为 16 维：12 个腿关节位置目标和 4 个轮关节速度目标。部署时无需修改官方 runner 的 57D 输入契约。

## 参数化楼梯

训练地形复用 Isaac Lab `MeshPyramidStairsTerrainCfg`，但把环境原点放在左侧楼梯入口，使机器人始终沿世界 `+x` 上楼。每段楼梯内部高度和深度一致，episode 之间变化：

| 参数 | 训练范围 |
|---|---|
| 台阶数量 | 6 / 10 / 14 / 18 级 |
| 踏面深度 | 0.25 / 0.30 / 0.40 m |
| 踢面高度 | curriculum 0.08～0.18 m |
| 初始横向偏移 | ±0.10 m |
| 初始 yaw | ±3° |
| 前进命令 | 0.25～0.45 m/s |

12 种“级数 × 深度”组合在每个高度 level 并行出现；18 级、0.40 m 是最长组合。episode 已延长到 30 s。成功条件是四个轮心全部越过顶部平台边界且机身保持正立。

## 奖励

沿用官方速度跟踪和 S10 安全正则，并增加三个楼梯任务项：

| 奖励项 | 权重 | 作用 |
|---|---:|---|
| `stairs_progress` | `+2.0` | 奖励沿楼梯 `+x` 的连续速度，倒退为负 |
| `track_lin_vel_xy_exp` | `+3.0` | 软跟踪 0.25～0.45 m/s 命令 |
| `stairs_stall` | `-1.0` | 进入楼梯后速度低于 0.08 m/s 时惩罚 |
| `stairs_success_bonus` | `250.0` | 单帧成功事件；乘 `dt=0.02` 后回报为 `+5` |
| `flat_orientation_l2` | `-1.0` | 保持稳定但允许上楼所需 pitch |
| `lin_vel_z_l2` | `-0.5` | 抑制无意义弹跳，不阻断正常爬升 |

现有动作变化率、二阶平滑、关节加速度、关节限位和非轮子碰撞惩罚继续生效。不加入逐腿状态机、IK 参考轨迹或高度图奖励。

## Curriculum

11 个 terrain level 只调节踢面高度，从 0.08 m 线性增加到 0.18 m；4 种级数和 3 种踏面深度在每一级并行出现。每个 episode：

```text
到达顶部：level + 1
超时或失败：level - 1
最高级成功：保持最高级
```

第一轮只验证能否形成连续上楼行为。摩擦、质量、质心和 PD 随机化复用现有 S10 配置；外力推搡保持关闭。高度图噪声与延迟不属于 57D actor，不加入本任务。

## 训练

先运行最小 smoke：

```bash
docker compose run --rm rl \
  scripts/reinforcement_learning/rsl_rl/train.py \
  --task=Stairs-57D-Deeprobotics-S10-v0 \
  --headless --num_envs=8 --max_iterations=1 \
  --actor_onnx=pretrained/s10/policy.onnx \
  --run_name=smoke
```

RTX 4090 正式训练：

```bash
docker compose run -d --name s10-stairs-57d-v1 rl \
  scripts/reinforcement_learning/rsl_rl/train.py \
  --task=Stairs-57D-Deeprobotics-S10-v0 \
  --headless --num_envs=4096 --max_iterations=3000 \
  --actor_onnx=pretrained/s10/policy.onnx \
  --run_name=stairs_57d_v1

docker logs -f s10-stairs-57d-v1
```

训练采用 `57→512→256→128→16` actor，初始 action noise std 为 0.2，学习率 `1e-4`。Warm-start 会生成 `model_0_actor_warmstart.pt`，其 actor 在数值上与官方 ONNX 一致，但 critic 和 optimizer 是新的。

第一轮 `s10-stairs-57d-v1` 已在 iteration 2916 手动停止并保留全部 checkpoint。最后阶段成功率长期约 99.2%～99.8%，terrain level 均值约 9.997，`stairs_progress` 约 0.207～0.211，已经明显平台。交付仍采用比赛地图和 33 种规则楼梯都验证过的 `model_1800`，不把未做比赛地图回归的最后 checkpoint 冒充更优模型。

独立下楼任务 ID：

```text
Stairs-Down-57D-Deeprobotics-S10-v0
```

它同样保持 57D blind actor，使用相同的 6/10/14/18 级与三种踏面深度，从中央顶部平台沿 `+x` 下楼，命令速度为 0.15～0.35 m/s。训练容器 `s10-stairs-down-57d-v2` 使用官方 ONNX warm-start，与上楼 checkpoint 完全分开。

稳定上楼微调任务 ID：

```text
Stairs-Stable-57D-Deeprobotics-S10-v0
```

该任务从 `model_1800` actor warm-start，以 `3e-5` 学习率训练 500 iter。它把进度奖励降为 `0.5`，加强垂直速度、角速度、动作变化和接触冲击惩罚，并训练 `vy=±0.12 m/s`、`wz=±0.25 rad/s` 的导航纠偏命令。登顶必须同时满足低横向速度、低垂直速度和低倾覆角速度，避免冲过顶部阈值即算成功。实验容器为 `s10-stable-up-57d-500-v1`。

### 直行约束续训

稳定版在比赛楼梯仍有残余左右漂移。原因是原稳定微调对 `vy=±0.12 m/s` 和
`wz=±0.25 rad/s` 连续采样，几乎没有严格 `vy=wz=0` 的直线上楼样本，并且继承的
随机航向目标会让纠偏样本变成持续转向上楼。续训任务改用：

```text
Stairs-Straight-Stable-57D-Deeprobotics-S10-v0
```

- 80% 环境使用严格直行命令，仅采样 `vx=0.15～0.40 m/s`；20% 保留原范围的小侧移和小转向纠偏。
- 关闭随机航向目标，纠偏部分直接采样 `vy` 与 `wz`，保持与部署的 57D `[vx, vy, wz]` 接口一致。
- S10 默认四轮外缘宽约 0.408 m；逻辑楼梯净宽按 30%/30%/30%/10% 分配为
  0.735/0.612/0.531/0.490 m，约为轮宽的 1.8/1.5/1.3/1.2 倍。为避免旧策略一开始
  几乎全部跌落，硬终止边界先从 1.20 m 线性收窄，在 400 iterations 末到达目标分布。
- 单轮越过走廊边界只按越界距离平方连续惩罚，不终止；为避免跑远样本主导 PPO，
  单轮计入惩罚的越界距离截断到 0.20 m；该软惩罚从第一轮就按最终目标宽度计算。
  同侧两轮持续越界 0.20 s，或机身中心越过边界时才终止。前约 150 iterations
  只启用连续惩罚，不启用走廊终止，以先学直行并保留登顶正样本；非法机身接触和
  侧翻仍沿用原终止条件。
- 窄走廊把初始横向偏移收紧到 ±0.03 m，避免最窄环境在 reset 时直接越界。
- 非超时终止给予与登顶奖励等量级的约 -5 回报，避免把轻微单轮悬边误判为跌落。

从稳定上楼 `model_499.pt` 恢复完整 PPO 状态，以 `1e-5` 目标学习率续训 400 iterations；
训练后必须重新比较规则楼梯成功率、横向 RMS/峰值及比赛 WP18→19 轨迹。

### 直行走廊 400-iteration 实验结果

正式实验 `straight_corridor_400_v4` 从 `model_499.pt` 恢复，在 RTX 4090、4096 个环境上
完成 400 次更新，run 目录为：

```text
logs/rsl_rl/deeprobotics_s10_stairs_stable_57d/
2026-08-19_08-43-52_straight_corridor_400_v4
```

训练正常结束且无 OOM/CUDA 错误，但硬走廊逐步收窄后策略开始用减速、停顿规避越界。
最终 iteration 898 的训练 success rate 约 0%，terrain level 均值降到 0.49，走廊越界终止
约 85.2%。因此最后 checkpoint 不是可部署模型。

固定 `0.35 m/s` 的 132 格规则楼梯矩阵结果如下。续训早期在仿真中降低了横向漂移，
但通过时间持续变长，后期成功率明显退化：

| checkpoint | 续训次数 | 成功 | 平均到顶时间 |
|---|---:|---:|---:|
| stable `model_499` | 0 | 132/132 | 7.25 s |
| `model_600` | 101 | 126/132 | 9.65 s |
| `model_700` | 201 | 129/132 | 10.49 s |
| `model_800` | 301 | 111/132 | 15.51 s |
| `model_898` | 399 | 46/132 | 21.51 s |

真实比赛 MuJoCo 地图使用 WP18 上楼段、`0.35 m/s`、同一导航参数复测。录像器已改为在
物理仿真前启动，避免机器人在正式导航前无命令空等 12 秒。结果：

| checkpoint | 到顶 | 到顶时间 | 横向 RMS / peak | roll RMS / peak |
|---|---:|---:|---:|---:|
| stable `model_499` | 是 | 11.3 s | 0.259 / 0.506 m | 4.29° / 13.22° |
| `model_600` | 否 | — | 失稳并出现 NaN | — |
| `model_700` | 否 | — | 失稳并出现 NaN | — |
| `model_800` | 是 | 17.1 s | 0.280 / 0.540 m | 3.49° / 10.93° |
| `model_898` | 否 | — | 明显侧向漂移 | — |

`model_800` 的 roll 略小，但速度慢约 51%，横向偏移没有优于 `model_499`。结论是继续把
1.2～1.3 倍轮宽用作 blind 57D actor 的硬终止边界并不合适：actor 看不到绝对横向位置
或楼梯边缘，无法根据“离边缘还有多远”采取恢复动作，只会学到保守减速。生产上继续使用
stable `model_499`；`model_800` 仅作为实验候选保存。

四个续训 checkpoint 均已导出到本地 racing 仓库的
`policies/straight_up_compare/`，接口均验证为 57→16。`model_800.onnx` 的 SHA-256 为
`13B22645F6B8D5679EF1FDDFD3109057F4896849E2A572E33FED3F311EE3E65F`。

下一轮应从 `model_499` 重新分支，而不是接着 `model_898`：保留 80% 的严格
`vy=wz=0` 样本，但取消 1.2/1.3 倍宽的硬终止，改用较弱的稠密中心线/yaw/左右对称奖励；
保持原速度与进度权重，并在 50～100 次更新处用比赛地图早停。物理或逻辑窄楼梯仍可用于
验收，不应成为 blind actor 无法观测、却主导 PPO 回报的约束。

## 2026-08-19 训练与 WP18 A/B 结果

- 稳定上楼已完成 500 次更新。最终文件名为 `model_499.pt`（iteration 从 0 计数），最后一轮 curriculum success rate 96.1%，登顶 termination 93.7%，terrain level 均值 9.93；全程无 OOM、NaN 或 CUDA 错误。
- 已导出 `exported/s10_stairs_stable_up_57d_model499.onnx`，接口为 57→16，SHA-256 为 `676D45A611A665799E6F41DA29B15C74D6E10E4D655CBE2FC04DE3254EA003F2`。
- 下楼能力版保持停止在 `model_1000.pt`，最终 success rate 100%，terrain level 均值 9.85。该指标只表示能到达底部，不代表落地冲击和左右摇摆已经合格。

WP18→19 使用同一比赛 MJCF、`0.35 m/s`、关闭高度图和 lidar，各回放一次。轨迹只统计 WP18 到 WP19 的 8.144 m 楼梯段：

| 指标 | `model_1800` | stable `model_499` |
|---|---:|---:|
| 到顶 | 否；5.282 m 后失稳 | 是；10.4 s |
| 横向偏移 RMS / peak | 0.955 / 2.382 m | 0.268 / 0.443 m |
| roll RMS / peak | 43.57° / 207.83° | 3.24° / 11.35° |
| base 垂直速度 RMS / peak | 0.321 / 1.725 m/s | 0.288 / 0.757 m/s |
| roll/pitch 角速度 RMS / peak | 2.521 / 18.756 rad/s | 0.697 / 2.155 rad/s |

旧模型在仿真时间 10.26 s 出现控制量 NaN/Inf；稳定版无数值异常，并继续通过下一平台航点。轨迹记录保存在 racing 仓库的 `artifacts/wp18_ab_model1800.npy` 和 `artifacts/wp18_ab_stable_model499.npy`。这是确定性同条件回归，不替代不同初始横向偏移、yaw 和摩擦下的批量鲁棒性测试。

下楼采用两阶段：先让当前 `s10-stairs-down-57d-v2` 学会 6/10/14/18 级连续下楼；能力收敛后选约 iteration 1000 的 checkpoint，再做独立稳定性微调，降低冲刺奖励并加强动作平滑、角速度和接触冲击约束。最终必须在固定几何上比较成功率、横向漂移、base 垂直速度峰值和接触力峰值，不能只看 curriculum success。

iteration 952 的训练均值可反推：平均前进速度约 0.25 m/s、base 垂直速度 RMS 约 0.114 m/s、机身横滚/俯仰角速度 RMS 约 0.68 rad/s、倾斜约 9° RMS。前进速度符合命令，但角速度和动作二阶变化仍偏大，因此当前 checkpoint 是“能力版”，不是最终稳定版。

## 评估与部署

至少比较以下指标，不能只看总 reward：

```text
楼梯成功率
平均上楼速度
每一级停顿时间 / stall 比例
base 和腿部碰撞次数
动作变化率与关节加速度
比赛 MuJoCo 场景的零样本表现
```

导航应在第一阶前 0.5～0.8 m 切入楼梯策略。部署切换使用 0.3～0.5 s 的动作线性或 smoothstep 混合，并把混合后的最终动作写入两个策略共享的 `last_action`；不要在切换时把 `last_action` 清零。

只有规则楼梯在 held-out 尺寸上已经稳定、但比赛场景仍存在系统性差距时，才增加比赛几何微调。若 57D 版本成功率足够但仍明显停顿，再训练 174D 高度图对照任务。
