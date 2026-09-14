# S10 57D policy 部署契约

本文固定 `Stairs-57D-Deeprobotics-S10-v0`、`Stairs-Stable-57D-Deeprobotics-S10-v0` 和 `Stairs-Down-57D-Deeprobotics-S10-v0` 的 actor 输入输出语义。ONNX 是普通 MLP：单个 `obs: float32[1,57]` 输入和单个 `actions: float32[1,16]` 输出。

## Observation

训练配置 `empirical_normalization = False`，因此不存在 observation mean、variance、running statistics 或额外 normalization layer。部署端只执行下表中的固定缩放：

| 索引 | 长度 | 内容 | 部署值 |
|---:|---:|---|---|
| 0 | 3 | base angular velocity | 机身坐标系角速度 × `0.25` |
| 3 | 3 | projected gravity | 世界重力方向 `[0,0,-1]` 转到机身坐标系 |
| 6 | 3 | command | 机身坐标系 `[vx, vy, wz]`，不缩放 |
| 9 | 16 | relative joint position | policy order 下 `q - q_default`；最后四个轮关节位置强制为 0 |
| 25 | 16 | joint velocity | policy order 下实际关节速度 × `0.05` |
| 41 | 16 | last action | 上一控制周期缩放前、映射前的 raw ONNX 16D 输出 |

训练时 actor observation 会加入均匀噪声，但这不是部署 normalization：角速度噪声 ±0.2、projected gravity ±0.05、关节位置 ±0.01、关节速度 ±1.5，随后应用上表 scale。部署端不需要主动加入噪声。

进入 RL 状态或 episode reset 时，`last_action` 为全零。策略切换时若两个策略共享同一 57D/16D 契约，应保留上一策略的 raw action；不要保存已经乘 scale、重排或加默认姿态后的关节命令。

## Policy joint order

Observation 中的 joint position、joint velocity、last action，以及 ONNX raw output 都使用同一顺序：

```text
0  fl_hipx_joint       8  hl_knee_joint
1  fl_hipy_joint       9  hr_hipx_joint
2  fl_knee_joint      10  hr_hipy_joint
3  fr_hipx_joint      11  hr_knee_joint
4  fr_hipy_joint      12  fl_wheel_joint
5  fr_knee_joint      13  fr_wheel_joint
6  hl_hipx_joint      14  hl_wheel_joint
7  hl_hipy_joint      15  hr_wheel_joint
```

机器人 SDK 的 16D 顺序通常按每条腿交错轮关节：

```text
fl_hipx, fl_hipy, fl_knee, fl_wheel,
fr_hipx, fr_hipy, fr_knee, fr_wheel,
hl_hipx, hl_hipy, hl_knee, hl_wheel,
hr_hipx, hr_hipy, hr_knee, hr_wheel
```

因此不能直接把 ONNX 的第 0～15 项写入 SDK 第 0～15 项，必须按关节名重排。

## Default pose 与 action

Policy order 的默认姿态为：

```text
[0.0, -0.3,  0.6,
 0.0, -0.3,  0.6,
 0.0,  0.3, -0.6,
 0.0,  0.3, -0.6,
 0.0,  0.0,  0.0, 0.0]
```

raw ONNX action 的执行语义：

```text
hipx target position = default + raw * 0.125
hipy target position = default + raw * 0.25
knee target position = default + raw * 0.25
wheel target velocity = raw * 5.0
```

训练 wrapper 和 action term 都只把 raw action 裁到 `[-100, 100]`，等价于正常推理时不做窄幅裁剪。部署端不得额外裁到 `[-1,1]`。训练执行器参数为腿 `Kp=80, Kd=2`，轮 `Kp=0, Kd=0.6`；腿/轮 effort limit 分别为 50/14，velocity limit 分别为 25.76/65.5。

## 模型与验证范围

| 模型 | SHA-256 | 说明 |
|---|---|---|
| `s10_stairs_up_57d_model1800.onnx` | `232F698BC8AB4F89D84C3CD37101D3B2693AF43FF336D4D965BCFC9AA4D917A0` | 原始连续上楼能力版 |
| [`s10_stairs_stable_up_57d_model499.onnx`](../../../pretrained/s10/s10_stairs_stable_up_57d_model499.onnx) | `676D45A611A665799E6F41DA29B15C74D6E10E4D655CBE2FC04DE3254EA003F2` | WP18 比赛 MuJoCo 稳定微调版，推荐优先测试 |
| `s10_stairs_down_57d_model1000.onnx` | `53356C4258CD986456518BCA660672A92E65B3871520D780C87D234B384B4823` | 下楼能力版，尚未完成横向稳定微调 |

`model1800` 的 33/33 指 11 个高度 × 3 个踏面深度的 Isaac Lab 规则楼梯矩阵，不是比赛 MuJoCo runner 的 33/33。它在当前本地比赛 runner 的 WP18 回放中也曾在 5.28/8.14 m 后失稳；stable `model499` 在同条件下 10.4 s 到顶。因此外部 runner 摔倒不能只凭姿态角判定为张量不兼容，应先用相同 observation 比较 raw 16D，再比较重排和缩放后的 16D 命令。

## 对照源码

- Observation 与 joint order：`step_env_cfg.py`、`mdp/observations.py`
- Action scale/order：继承自 `deeprobotics_m20/rough_env_cfg.py`
- Default pose 与 actuator：`assets/deeprobotics.py`
- 无 empirical normalization、raw action clip：`agents/rsl_rl_ppo_cfg.py`
- 楼梯任务与命令范围：`stairs_env_cfg.py`
- ONNX 导出与 metadata：`scripts/tools/export_onnx_fast.py`
