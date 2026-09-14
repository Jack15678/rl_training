# S10 感知式单台阶续训练

训练实验与后续尝试记录见 [`s10_training_progress.md`](s10_training_progress.md)。

## 资产

本任务只读取相邻 `goai26-s10-racing` 的官方 SDK 资产，并复制到本训练仓库；没有修改相邻仓库。来源为：

- `upstream/goai_embodied_future_material/src/S10_sdk_deploy/S10_description/s10_mjcf/urdf/S10.urdf`
- `upstream/goai_embodied_future_material/src/S10_sdk_deploy/S10_description/s10_mjcf/meshes/`
- `upstream/goai_embodied_future_material/src/S10_sdk_deploy/policy/policy.onnx`

只复制以下 17 个机器人 mesh：

`base_link`, `fl_hipx`, `fl_hipy`, `fl_knee`, `fl_wheel`, `fr_hipx`, `fr_hipy`, `fr_knee`, `fr_wheel`, `hl_hipx`, `hl_hipy`, `hl_knee`, `hl_wheel`, `hr_hipx`, `hr_hipy`, `hr_knee`, `hr_wheel`。

官方 `policy.onnx` SHA-256：`0ac99f3093d4a984d7587b88d57300cbf7ec2f788401dfa1570d1e4800568f6b`。

S10 的 revolute joint limits 直接来自复制的 S10 URDF（hipx ±0.6109、hipy ±2.5307、knee ±2.7227 rad）；不复用 M20 的限位。轮关节为 continuous。

`assets/deeprobotics.py` 保留以 `UrdfFileCfg` 定义的 S10 转换源和零 URDF drive 增益。仓库同时保存由该配置生成的非实例化 USD；训练任务直接加载这份 USD，以规避 Isaac Sim 5.1 在“同一进程转换 S10 URDF 后立即加载”时可能出现的 Vulkan device-lost。USD 内的关节限位和动力学仍来自上述 S10 URDF，并非 M20 资产。

## 57 → 174 观测契约

actor 输入严格按以下顺序拼接：

| Slice | 维度 | 内容 |
|---|---:|---|
| `0:3` | 3 | base angular velocity × 0.25 |
| `3:6` | 3 | projected gravity |
| `6:9` | 3 | command `[vx, vy, wz]` |
| `9:25` | 16 | 相对默认位置，policy joint order，最后四个轮位置清零 |
| `25:41` | 16 | joint velocity × 0.05，policy joint order |
| `41:57` | 16 | last action |
| `57:174` | 117 | 13×9 heightmap |

policy joint order 是每条腿 `hipx, hipy, knee`，腿顺序 `fl, fr, hl, hr`，最后是 `fl, fr, hl, hr` 四个 wheel。

高度图覆盖 x `[-0.6, 1.2]`、y `[-0.6, 0.6]`，分辨率 0.15 m，`ordering="yx"`（x 外层、y 内层），yaw 对齐。每个值为 `ray_hit_z - robot_base_z` 并 clip 到 `[-1, 1]`；训练 actor 加 ±0.02 m 噪声，critic 使用同一扫描器但不加噪声。

actor 为 `174 → 512 → 256 → 128 → 16`，critic 使用现有 critic group（额外包含 base linear velocity，输入 177 维）及同一高度扫描器。activation 为 ELU，empirical normalization 关闭。

动作仍是 16 维，command 仍是 `[vx, vy, wz]` 三维。攀爬样本只是现有 command sampler 的一种三维速度取样，不需要 climb mode；保持原动作维度才能直接迁移官方 actor 的全部输出层并维持既有 WASD 能力。

## 命令

以下命令在 Isaac 环境内执行。GPU 服务器项目目录为 `/home/ubuntu/rl_training`；通过 Docker Compose 运行时，将命令开头的 `python` 换成 `docker compose run --rm rl` 即可。

新服务器或新镜像先从 64 env 冒烟，再逐级扩大。当前 RTX 4090 服务器已经通过 2048 和显式 4096 env 的容量 smoke，因此本机正式训练可将下列 `--num_envs` 改为 `4096`：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=Step-Perceptive-Deeprobotics-S10-v0 \
  --headless \
  --num_envs=64 \
  --actor_onnx pretrained/s10/policy.onnx \
  --run_name s10_step_15_to_40
```

加载 ONNX 后会立即生成 `model_0_actor_warmstart.pt`。它包含新随机 critic、新 optimizer 和 iteration 0，可正常 resume：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=Step-Perceptive-Deeprobotics-S10-v0 \
  --headless \
  --num_envs=64 \
  --resume \
  --load_run=<run-directory> \
  --checkpoint=model_<iteration>.pt
```

固定 40 cm、确定性 actor、100 episode 评估（成功率至少 90% 才返回 0）：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task=Step-Eval-Perceptive-Deeprobotics-S10-v0 \
  --headless \
  --num_envs=100 \
  --checkpoint=<checkpoint.pt> \
  --eval_episodes=100
```

未达到 90% 时退出码 1 是评估结论，不表示评估入口异常。

一次启动并行评估 `15/20/25/30/40 cm × 0.15/0.30/0.45/0.60 m/s`，下面的参数表示每格 32 个 episode：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task=Step-Eval-Perceptive-Deeprobotics-S10-v0 \
  --headless \
  --checkpoint=<checkpoint.pt> \
  --eval_s10_matrix=32
```

## 真实 checkpoint 侧视骨架 GIF

可视化分两步：先在 Isaac 中重放真实 checkpoint 并保存逐帧 body 坐标，再用 Pillow 投影为 x-z 侧视骨架。采集不渲染相机画面，也不插值或手工修改姿态。

当前脚本从 `15 cm × 0.45 m/s` 的矩阵格中选择第一个“正式几何成功且四轮同帧接触”的 episode。四轮接触只用于挑选结尾稳定、容易核验的展示样例，不会改变 curriculum 的正式成功条件。每两个 50 Hz control step 记录一帧，即 25 FPS：

```bash
docker compose run --rm rl \
  scripts/reinforcement_learning/rsl_rl/play.py \
  --task=Step-Eval-Perceptive-Deeprobotics-S10-v0 \
  --headless \
  --checkpoint=/workspace/rl_training/logs/rsl_rl/deeprobotics_s10_step/<run>/model_<iteration>.pt \
  --eval_s10_matrix=32 \
  --s10_snapshot=/workspace/rl_training/artifacts/finals/s10_step/s10_success_trajectory.json
```

将轨迹 JSON 画成 1280×720 循环 GIF；默认在真实成功帧停留 1 秒：

```bash
docker compose run --rm \
  --entrypoint /workspace/isaaclab/_isaac_sim/python.sh \
  rl scripts/tools/render_s10_skeleton_gif.py \
  artifacts/finals/s10_step/s10_success_trajectory.json \
  artifacts/finals/s10_step/s10_success_climb.gif
```

若只要成功瞬间的 PNG，轨迹 JSON 顶层仍保留最终 `body_positions_xyz`，可运行：

```bash
docker compose run --rm \
  --entrypoint /workspace/isaaclab/_isaac_sim/python.sh \
  rl scripts/tools/render_s10_skeleton.py \
  artifacts/finals/s10_step/s10_success_trajectory.json \
  artifacts/finals/s10_step/s10_success_skeleton.png
```

从当前云服务器拉回本地仓库：

```powershell
scp paratera-isaac-cloud:/home/ubuntu/rl_training/artifacts/finals/s10_step/s10_success_trajectory.json artifacts/finals/s10_step/
scp paratera-isaac-cloud:/home/ubuntu/rl_training/artifacts/finals/s10_step/s10_success_climb.gif artifacts/finals/s10_step/
```

JSON 中的坐标均为 Isaac `body_pos_w - env_origin`，包含 `base_link` 和四条腿各自的 `hipx/hipy/knee/wheel`。GIF 的蓝色实线是近侧腿、灰色虚线是远侧腿，浅蓝线是前后轮心的历史轨迹。

导出部署 ONNX：

```bash
python scripts/tools/export_onnx_fast.py \
  --checkpoint_path <checkpoint.pt> \
  --robot s10 \
  --output_path exported/finals/s10_step/policy.onnx
```

训练地形是 Isaac Lab box terrain 生成的单个中央高台，不复制比赛地图。比赛 MuJoCo 场景用于部署验收；路径 waypoint 参数按 1 开始计数，所以“路径第 16 个”对应 `course.yaml` 的 YAML `index:15`。

比赛地图从路径第 16 waypoint 重放，按课程顺序继续跟随后续 waypoint；下面示例使用 0.60 m/s，并同步保存 10 FPS 的真实 MuJoCo qpos：

```bash
cd ../goai26-s10-racing
export S10_POLICY_PATH=/absolute/path/to/s10_policy.onnx
export S10_RECORD_QPOS=/absolute/path/to/s10_path_wp16_qpos.npy
scripts/replay_waypoint.sh 16 0.60 30
```

在安装了 MuJoCo 和 ffmpeg 的环境渲染 GIF：

```bash
python scripts/render_qpos_gif.py \
  /absolute/path/to/s10_path_wp16_qpos.npy \
  /absolute/path/to/s10_path_wp16.gif \
  --xml-path upstream/goai_embodied_future_material/src/S10_sdk_deploy/S10_description/s10_mjcf/mjcf/S10_track.xml \
  --width 640 --height 360 --fps 10
```

## 已完成的最小验证

2026-08-16 在 GPU 服务器完成：

- ONNX 权重迁移测试 2/2 通过，两个 S10 task 均已注册。
- 8 env、1 iteration 的 headless warm-start 训练退出码为 0；actor/critic 输入分别为 174/177，动作维度为 16。
- 已生成 `model_0_actor_warmstart.pt`，包含 actor、随机 critic、新 optimizer 和 `iter=0`；actor 第一层新增的 117 列全零。
- 运行时确认 hipx、hipy、knee 限位分别为 ±0.6109、±2.5307、±2.7227 rad，轮关节为 continuous。
- S10 ONNX 导出 smoke 通过；固定 40 cm 评估入口能输出成功率并正确返回阈值退出码。

这些结果只验证 pipeline 可运行，不代表策略已训练到 40 cm 台阶 90% 成功率。

## 部署端状态

`goai26-s10-racing` 的 C++ runner 已改为 174 维，并线程安全订阅 `/perception/heightmap`，在 `last_action` 后追加 117 维高度图。`S10_POLICY_PATH` 可直接选择导出的 ONNX，不覆盖官方策略；已完成编译，并在比赛 MuJoCo 场景运行 `[1,174] → [1,16]` 的 `model_199` 导出策略。
