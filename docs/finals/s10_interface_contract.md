# S10 决赛 174D/16D 接口契约

状态：保留的 174D 感知式接口参考。已有局部数值 trace，双仿真同初态动力学响应、传感器异常行为与完整策略切换契约待验证；四方向配置尚未全部实现。官方原始 actor 为 57D，新增感知输入的热启动说明见 [官方 model0](../../pretrained/s10/README.md)。

## Actor observation

Actor 为无 normalization 的 `float32[1,174]` MLP 输入，前 57D 与官方 actor 一致：

| 范围 | 内容 | 语义 |
|---:|---|---|
| `0:3` | base angular velocity | 机身坐标系角速度 × `0.25` |
| `3:6` | projected gravity | 世界重力 `[0,0,-1]` 转到机身坐标系 |
| `6:9` | command | 机身坐标系 `[vx, vy, wz]`，不缩放 |
| `9:25` | relative joint position | policy order 下 `q-q_default`，最后四个轮位置强制为 0 |
| `25:41` | joint velocity | policy order 下关节速度 × `0.05` |
| `41:57` | last action | 上一控制周期未经缩放、重排的 raw 16D actor 输出 |
| `57:174` | height scan | 13×9 局部高度图，展平规则见下节 |

进入 RL 状态或 episode reset 时 `last_action=0`；保存的是 raw action，不能用缩放、重排或叠加默认姿态后的命令替代。历史 SDK 的手动模型切换会清零上一动作；“跨策略保留上一动作”只是原方案意图，尚未形成已验证的切换契约。新的四策略切换行为需显式定义并验证。

## 117D height scan

- Ray caster 固定到 `base_link`，仅跟随 yaw；sensor 相对 base 的 x offset 为 `+0.3 m`。
- 网格 resolution 为 `0.15 m`，base 坐标覆盖 `x=-0.6..1.2 m`、`y=-0.6..0.6 m`，共 `13×9=117` 点。
- `ordering="yx"`：x 为外层循环、y 为内层循环；索引为 `index=x_index*9+y_index`。
- 每项为 `z_hit_world-z_base_world`，地面低于 base 时数值为负，最后裁剪到 `[-1,1]`。
- stage 0 无高度噪声，stage 1 为 ±2 cm，stage 2 为 ±3 cm；这些训练噪声不是部署 normalization。
- stale、invalid、dropout 和真实 LiDAR age 的部署行为尚未定义完整；后续需共同确定训练和部署的填充值、有效性与延迟处理，不能把历史检查编号当作已实现能力。

## Joint order 与 action decoder

Policy observation/action 顺序：

```text
fl_hipx, fl_hipy, fl_knee,
fr_hipx, fr_hipy, fr_knee,
hl_hipx, hl_hipy, hl_knee,
hr_hipx, hr_hipy, hr_knee,
fl_wheel, fr_wheel, hl_wheel, hr_wheel
```

常用 robot/SDK 顺序按每条腿插入 wheel。由 policy action 生成 robot order 时使用：

```text
robot = policy[[0,1,2,12, 3,4,5,13, 6,7,8,14, 9,10,11,15]]
```

Policy order 默认姿态：

```text
[0,-0.3,0.6, 0,-0.3,0.6, 0,0.3,-0.6, 0,0.3,-0.6, 0,0,0,0]
```

Raw action 语义：hipx position=`default+raw*0.125`，hipy/knee position=`default+raw*0.25`，wheel velocity=`raw*5.0`。训练只裁到 `[-100,100]`，部署不得额外裁到 `[-1,1]`。

## 控制与动力学

- Physics dt=`0.005 s`，decimation=`4`，actor/control frequency=`50 Hz`。
- DelayedPD 的 delay buffer 每物理子步推进；stage 0/1/2 的 `0`、`0–1`、`0–2` 是 physics steps，在上述 5 ms 配置下对应最多 0／5／10 ms，并非 control frames。
- 2026-09-06 平地独立工作区经数值诊断采用 dt=`0.0025 s`、decimation=`8`，仍为 50 Hz；训练 delay=`0–2` 个物理子步，保持最多 5 ms，固定评估为零延迟。此项不表示其他方向配置已同步修改，见 [平地进度](development_progress.md)。
- 腿：`Kp=80`、`Kd=2`、effort limit=`50`、velocity limit=`25.76`。
- 轮：`Kp=0`、`Kd=0.6`、effort limit=`14`、velocity limit=`65.5`。
- 训练 command 每 10 s 跳变一次，当前没有 command slew；部署若使用 slew，trace 必须同时记录 slew 前后命令。

## 已有检查与待交付 trace

官方 actor SHA-256 为 `0ac99f3093d4a984d7587b88d57300cbf7ec2f788401dfa1570d1e4800568f6b`。2026-09-06 整理时在本地重新运行 ONNX 热启动的 4 项测试，通过；下列命令供安装了训练环境后复核：

```powershell
docker compose run --rm rl scripts/reinforcement_learning/rsl_rl/test_onnx_actor_warmstart.py
docker compose run --rm rl scripts/reinforcement_learning/rsl_rl/test_s10_curriculum.py
```

第一项直接执行 ONNX 图并与 PyTorch actor 比较，同时验证 57D actor 扩展到 174D 时新增 117 列为零。第二项是 Isaac Lab 配置测试，清理后本次未在仿真环境重跑；此前通过记录见历史归档。

历史 MuJoCo 部署 runner 在固定物理状态导出过 raw sensors、assembled 174D observation、raw 16D actor output 和 decoded robot-order 16D command；仍需补齐 Isaac/MuJoCo 的同初态动力学响应。

部署 runner 的 3 帧真实 MuJoCo trace 已保存为 `artifacts/finals/interface_trace/mujoco_runner.jsonl`。`scripts/tools/verify_s10_runner_trace.py` 验证 observation slice 最大误差为 0、ONNX/runner raw action 最大误差为 `1.07e-6`、decoder 最大误差为 0。剩余项是 Isaac 与 MuJoCo 的同初态加速、刹停、转向和低台阶响应，不再是 observation/action 排列问题。
