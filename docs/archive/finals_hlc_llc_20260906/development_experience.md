# S10 决赛开发经验

状态：持续追加
更新日期：2026-08-31

## 记录规则

本文件记录开发过程中得到的新信息、证据和对后续工作的影响，不记录需求完成状态；需求状态统一维护在 [`development_progress.md`](development_progress.md)。

- 得到可影响设计、训练、评估或部署的新信息后立即追加。
- 每条记录包含背景、新信息、证据、影响和待验证项。
- 已写记录原则上不删除；后续发现结论有误时，新增一条更正记录并链接旧记录。
- 初赛归档只作历史证据，不回写新结论。

## 经验记录

### 2026-08-26 — 初赛记录与决赛开发必须分开

- **背景**：原 `docs/` 同时承载初赛训练记录和决赛计划，容易把旧结论当成当前要求。
- **新信息**：历史实验文档适合冻结归档；当前需求、进度和经验应在决赛目录独立维护。
- **证据**：初赛文档已迁移到 [`../archive/preliminary_20260820/`](../archive/preliminary_20260820/)。
- **影响**：今后的需求状态只更新 `development_progress.md`，新经验只追加到本文件。
- **待验证**：新增脚本或文档时继续检查是否引用了已失效的初赛路径。

### 2026-08-26 — 本机训练容量必须从小规模实测

- **背景**：旧方案包含云端大规模并行训练设置，但决赛计划改为本机训练。
- **新信息**：本机为 RTX 4060 Laptop、8 GB 显存，不能照搬云端 4096 environments；应从 `64 → 128 → 256 → 512` 逐级测试。
- **证据**：本机 `nvidia-smi` 显示驱动 580.88；D 盘可用空间约 229 GB。Docker CLI 和 Compose 已安装，但 daemon 尚未启动。
- **影响**：先验证 Docker GPU 链路，再依据 OOM、device-lost 和实际吞吐选择最大稳定并行数。
- **待验证**：记录各并行规模的显存、steps/s 和稳定运行时间。

### 2026-08-26 — 不应直接用系统 Python 拼装 Isaac Lab 环境

- **背景**：本机系统 Python 为 3.12.4，仓库训练环境已有容器化依赖约束。
- **新信息**：`docker compose version` 成功不等于训练环境可用；Docker daemon、GPU 容器和 Isaac 环境都需要单独验收。
- **证据**：当前 Docker daemon 尚未启动，仓库环境预期使用容器内 Python 3.11。
- **影响**：默认复用现有 Docker；只有 Docker GPU 路径无法运行 Isaac Sim 时，才考虑 Isaac Sim 自带 Python 的本机安装。
- **待验证**：运行 GPU 容器、`list_envs.py` 和最小训练 smoke。

### 2026-08-26 — 第一版优先单一跨地形感知式 LLC

- **背景**：比赛同时包含坡道、碎石、狭窄楼梯和湿滑区域，存在“通用策略还是按地形路由多个策略”的选择。
- **新信息**：第一版用一个接收 proprioception 与局部高度图的跨地形 LLC 更适合当前系统；全局任务调度、局部规划和安全仲裁继续确定性实现。
- **证据**：现有代码已有 57D proprioception、117D 高度图和 16D action 接口，可组合成 174D 感知策略输入；Gate16 可继续作为极限高台阶 fallback。
- **影响**：暂不引入地形分类器、policy router、HLC RL、GRU 或 LiDAR-to-joint 端到端策略，先减少接口和切换风险。
- **待验证**：通用策略在各类 held-out 地形上的成功率，以及它与 Gate16 的 A/B 边界。

### 2026-08-26 — 更高训练 reward 不等于更强越障能力

- **背景**：初赛台阶训练曾通过增加成功奖励和延长 PPO 训练尝试改善通过率。
- **新信息**：`+5` step success bonus 曾改善单一速度下 15 cm 台阶，但没有解决 25–40 cm；后期 checkpoint 可能 reward 更高而实际通过率更低。
- **证据**：[`../archive/preliminary_20260820/s10_training_progress.md`](../archive/preliminary_20260820/s10_training_progress.md) 和 [`../archive/preliminary_20260820/s10_stairs_57d_training.md`](../archive/preliminary_20260820/s10_stairs_57d_training.md) 的历史评估记录。
- **影响**：checkpoint 必须按固定 held-out、多 seed 成功率选择；越障成功优先作为 curriculum 信号，不用大额 bonus 掩盖观测、动作或动力学问题。
- **待验证**：为每个 reward 记录平均贡献，并在一次实验中只改一个假设。

### 2026-08-26 — 跨仿真失败应先排查接口与动力学

- **背景**：部分策略在 Isaac 中改善，但没有迁移到比赛 MuJoCo 的高台阶场景。
- **新信息**：继续增加 reward 或训练轮数不能证明根因在策略容量；57D/174D observation、16D action decoder、PD、控制频率和几何差异应先对齐。
- **证据**：初赛 37.5 cm MuJoCo 片段未复现 Isaac 增益；`stairs57` 的 focused fall 还提示 decoder 或 normalization 可能不一致。
- **影响**：长训练前必须完成跨运行时 trace；接口一致性未通过时不启用问题 checkpoint。
- **待验证**：同一初始状态下比较 PyTorch、ONNX、Isaac、MuJoCo 和部署 runner 的输入及单步输出。

### 2026-08-26 — 仿真射线高度图不等同于真实 LiDAR 高度图

- **背景**：当前训练可用 13×9 局部射线高度图，实机传感器为 LiDAR。
- **新信息**：真实链路还需要点云配准、机器人中心 elevation map、variance、validity、age、外参和时间同步；只复制 13×9 数值接口不足以覆盖实景误差。
- **证据**：当前 MuJoCo 高度图来自精确 raycast，没有真实点云的遮挡、缺失、噪声和延迟。
- **影响**：训练中需要逐步加入噪声、dropout 和延迟；实机先录包离线回放，再低速闭环。现有约 1.2 m 前向覆盖适合 LLC，不应直接当作高速 HLC 的远期地图。
- **待验证**：采集平地、坡道、台阶边缘和空洞数据，测量误差与最大地图年龄并回填仿真随机化范围。

### 2026-08-26 — 本机 Docker GPU 训练链路可用

- **背景**：Docker CLI 已安装，但 daemon、容器 GPU 和 Isaac Lab 训练尚未实际验收。
- **新信息**：Docker Desktop 安装在 `D:\Docker`；daemon 启动后，CUDA 12.8 容器可见 RTX 4060，Isaac Lab 2.3.2 镜像可构建并完成 64 environments/2 iterations 训练。
- **证据**：`docker run --rm --gpus all nvcr.io/nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi`、`docker compose run --rm rl scripts/tools/list_envs.py` 均成功；`Step-Perceptive-Deeprobotics-S10-v0` smoke 日志位于 `logs/rsl_rl/deeprobotics_s10_step/2026-08-26_10-48-01/`，actor observation 为 174D、action 为 16D，共执行 3072 steps，无 NaN/OOM。
- **影响**：继续复用容器内 Python 3.11；可以开始跨运行时接口 trace 和通用感知任务注册，不需要拼装第二套本机 Python 环境。
- **待验证**：Isaac headless 启动仍报告 Vulkan/PhysX GPU 信息查询错误，但本次训练使用 `cuda:0` 正常结束；后续需要分别确认无头训练稳定性和成品渲染链路。

### 2026-08-26 — 通用感知任务可直接复用非对称 critic 高度图

- **背景**：`General-57D` 已有通用速度命令与地形配置，其父类 critic 也保留 117D 高度扫描，但 actor 主动移除了该项。
- **新信息**：复制现有 critic `height_scan` term 并仅恢复 actor 噪声即可得到 174D actor，不需要新增高度图函数或改动 57D 基线。
- **证据**：`General-Perceptive-Deeprobotics-S10-v0` smoke 显示 actor `57+117=174D`、critic 177D、action 16D；官方 57D actor 热启动成功，完成 3072 steps，无 NaN/OOM。
- **影响**：U-003 已完成；下一步只需在同一任务内替换混合地形、分类型 curriculum 和 reward/randomization 配置。
- **待验证**：当前任务仍继承旧 `General-57D` 的四类地形比例和 stairs-stable 正则项，不能作为决赛长训配置，须由 U-004/U-005 验收。

### 2026-08-26 — Isaac terrain type 是固定列号

- **背景**：默认 `terrain_levels_vel` 按单个环境的行走距离更新 level，无法输出七类地形各自的成功率。
- **新信息**：Isaac Lab 的 `terrain_types` 是 terrain generator 的列号且在环境生命周期内固定；20 列可精确承载 `4/4/3/3/3/2/1` 比例，并把相邻的上/下楼梯列合并成一个 curriculum 类别。
- **证据**：新增测试证明成功率 100% 的类别独立上升、0% 的类别独立下降、50% 的类别保持；目标任务实际生成八个 sub-terrain，并记录七组 success rate/mean level。
- **影响**：curriculum 不再由所有地形平均成功率驱动；随机粗糙地形额外按 difficulty 缩放到最大 8 cm 峰峰值。
- **待验证**：湿滑列当前只冻结了独立 terrain type，0.2–0.6 摩擦需在 U-006 接入；正式训练前还要验证异步 reset 下各类成功率的统计稳定性。

### 2026-08-26 — 本机无头训练退出存在间歇性 Vulkan 段错误

- **背景**：Docker CUDA 和 PPO 计算正常，但 Isaac headless 启动始终报告 Vulkan/PhysX 图形设备查询错误。
- **新信息**：混合地形 smoke 已完成两次 PPO iteration、checkpoint 和 TensorBoard 写入，随后在 `simulation_app.close()` 阶段发生 segmentation fault；此前相同容器的两次 smoke 正常退出。
- **证据**：`logs/rsl_rl/deeprobotics_s10_general_perceptive/2026-08-26_11-10-14/` 已包含完整训练产物，栈顶为 `simulation_app.close()`，不是 terrain、observation、action 或 PPO。
- **影响**：训练主体结果可用于配置验收，但容量和长训前必须单独解决或规避无头关机不稳定，不能把非零退出码当作成功训练队列。
- **待验证**：复现频率、Docker Desktop/WSL Vulkan 暴露和 Isaac Sim headless 关闭路径。

### 2026-08-26 — 512 environments 通过本机短时容量测试

- **背景**：RTX 4060 Laptop 只有 8 GB 显存，不能沿用云端 4096 environments。
- **新信息**：混合地形感知任务在 `64/128/256/512` environments 下均完成 2 iterations，无 OOM 或 device-lost；iteration 1 吞吐依次约为 `576/1056/1794/4137 steps/s`。
- **证据**：对应 run 为 `2026-08-26_11-15-15`、`11-16-14`、`11-17-21`、`11-18-17`，均位于 `logs/rsl_rl/deeprobotics_s10_general_perceptive/`；256/512 训练中 Windows `nvidia-smi` 采样约 5743/5836 MiB。
- **影响**：第一轮正式训练从 512 environments 开始，不再继续扩大；保留约 2.3 GB 的 WDDM 采样余量。
- **待验证**：2 iterations 不能证明长时稳定性；正式训练仍需监控峰值显存、Vulkan 关机错误、TensorBoard 写盘和多次 checkpoint 保存。

### 2026-08-26 — Domain randomization 必须显式分阶段

- **背景**：通用感知任务从旧父类一次性继承了摩擦、质量、惯量、质心、PD gain、delay 和 push，早于基础能力形成。
- **新信息**：训练入口现支持 `--domain_randomization_stage=0|1|2`；默认 stage 0 关闭物理随机化、高度噪声和 delay，stage 1 使用小范围，stage 2 才启用 0–2 帧 delay 与完整摩擦/高度噪声范围。
- **证据**：9 个最小测试通过；`2026-08-26_11-21-31/params/env.yaml` 记录 stage 0、相关 event 为 `null`、腿/轮 max delay 均为 0，Event Manager 运行时只保留 reset pose/joints。
- **影响**：第一轮基础能力训练使用 stage 0；不能再因父类默认值意外开启全量随机化。
- **待验证**：motor strength、轮半径、dropout/时间延迟和逐环境实际采样值日志尚未实现，因此 U-006 保持待解决。

### 2026-08-26 — 部署 runner 的真实 MuJoCo trace 可逐项验收接口

- **背景**：静态阅读配置不能排除部署 runner 在 observation 拼接或 action decoder 中错位。
- **新信息**：部署 runner 可通过可选环境变量写出 raw state、174D observation、raw action 和 robot-order command；默认关闭，不影响比赛运行。
- **证据**：`artifacts/finals/interface_trace/mujoco_runner.jsonl` 的 3 帧 observation slice 最大误差为 0，ONNX/runner raw action 最大误差 `1.07e-6`，decoder 最大误差为 0；检查脚本为 `scripts/tools/verify_s10_runner_trace.py`。
- **影响**：MuJoCo runner 的 observation/action 错位已排除；U-002 仍需补相同状态的 Isaac 动力学响应 trace，不能把接口数值一致扩大解释为双仿真动力学一致。
- **待验证**：平地加速、刹停、原地转向和低台阶的 Isaac/MuJoCo 同初态响应。

### 2026-08-26 — 加速度正则需按同源项整体检查

- **背景**：第一轮 Stage 0 中 `joint_acc_l2` 与 `joint_acc_wheel_l2` 合计长期大于速度跟踪奖励，策略速度误差约 `0.94`。
- **新信息**：两项权重同时降低 10 倍后，末轮速度跟踪贡献高于任何正则项，且没有引入 survival 或越障大额 bonus。
- **证据**：A/B runs 为 `11-42-36_finals-stage0-seed42` 和 `11-50-54_finals-stage0-accel-tune-seed42`；最终 `model_796` 的 tracking 为 `4.412/1.682`，joint/wheel acceleration 为 `-0.247/-0.189`。
- **影响**：U-005 完成；后续 reward 修改仍一次只改一个同源组，并按 held-out 选择 checkpoint。
- **待验证**：更强越障训练是否需要新 reward；当前证据不支持先加越障 bonus。

### 2026-08-26 — Stage 1 随机化已能记录实际采样值但范围尚未闭合

- **背景**：只有配置随机化范围而不记录运行时值，无法确认训练真正执行了随机化。
- **新信息**：Stage 1 已实际采样并记录地面静/动摩擦、机身质量、质心偏移、腿 stiffness/damping 和 action delay；湿滑列使用独立低摩擦材料。
- **证据**：`model_397` 训练末期记录 static/dynamic friction `0.941/0.767`、body mass `1.117`、COM 绝对偏移 `0.0287`、action delay `0.503`；运行时 Event Manager 包含 `terrain_friction`。
- **影响**：质量、质心、PD、摩擦和 0–1 帧延迟链路可用；U-006 仍保持待解决，避免把部分实现标成完整 DR。
- **待验证**：motor strength、轮半径、训练时 dropout/时间延迟、Stage 2 外力，以及评估 JSON 中的全部逐环境物理参数。

### 2026-08-26 — 条件化必须用反事实探针验证，不能只看混合地形成功率

- **背景**：通用策略的论文假设是同一 actor 根据 `[vx, vy, wz]` 和 13×9 脚周高度图连续改变动作，而不是外部离散切换 policy。
- **新信息**：新增 12 环境自制场地：6 组命令分别在平地和固定 15 cm 路缘闭环运行；开环探针复制同一个真实状态，仅把 `x>=0.45 m` 的高度格抬高 15 cm，严格保持 proprio 差为 0。
- **证据**：`model_397` 的平均高度/action 响应仅为命令响应的 `5.59%`；续训到 `model_796` 后升到 `8.90%`，平地 `wz=0.5` 的实际均值由错误方向 `-0.141` 改善为 `+0.387`。有效结果为 `conditioning_seed11042_v4.json` 与 `conditioning_model796_seed11042.json`；前三次探针因随机 terrain 列或出生碰撞混入 proprio 差，不作为证据。
- **影响**：当前策略已形成命令条件化，但高度条件化仍弱；今后先过反事实探针，再运行多 seed/比赛路线。Isaac Lab 只有在 curriculum terrain generation 下才按比例固定列，随机 generation 不能假设列顺序。
- **待验证**：下一轮训练需使高度响应和真实楼梯/路缘成功率同步增长，不能只追求权重范数。

### 2026-08-26 — 第一轮通用策略修复正常路段但尚不能替代楼梯 fallback

- **背景**：`model_397` 的 Isaac 三种子成功率仅 `15–25%`，MuJoCo 平地、WP7、WP18 均未通过。
- **新信息**：保持 Stage 1 配置续训至 `model_796` 后，Isaac 三种子成功率提升到 `50–60%`，MuJoCo 平地从 `0/2` 提升到 `2/2`；但 WP7 仍 `0/2`、WP18 仍 `0/3`，专用楼梯策略在相同 WP18 扰动下为 `3/3`。
- **证据**：训练 run `2026-08-26_13-27-20_finals-stage1-longer-seed42/`；Isaac JSON 为 `artifacts/finals/s10_general_perceptive/isaac_model796_seed*.json`；比赛结果位于 racing 仓库 `artifacts/finals/u009/model796_*`。
- **影响**：U-007/U-008 已完成，U-009 验收未通过；保留专用楼梯 fallback，不运行完整路线，不把 `model_796` 封装为部署 release。
- **待验证**：下一轮重点是 15–25 cm 路缘、连续楼梯和高度条件化，而不是继续单纯延长当前 Stage 1。

### 2026-08-27 — 条件化探针与 held-out 路缘结果尚未同口径

- **背景**：`model_796` 的 held-out 路缘为 `0/9`，但条件化探针中 `curb_15cm/forward` 在 500 steps 内的 x 位移约为 `3.60 m`。
- **新信息**：条件化 JSON 没有使用 held-out 的成功判定，两个入口还存在 platform 宽度、reset event 和关节初态差异；当前证据不能直接证明同一个 15 cm 路缘同时“通过”和“失败”。
- **证据**：`artifacts/finals/s10_general_perceptive/conditioning_model796_seed11042.json` 与 `isaac_model796_seed10042/10043/10044.json`；对应 evaluator 位于 `scripts/reinforcement_learning/rsl_rl/play.py`。
- **影响**：下一步必须先统一地形、初态和四轮越障成功条件；如果统一后已经通过，应修评估而不是重训。
- **待验证**：同一 terrain、spawn、joint state、`vx=0.35` 和 episode length 下的平地/15 cm 路缘 JSON 与视频。

### 2026-08-27 — 高度图依赖应由任务信息结构产生

- **背景**：`model_796` 的 `height_to_command_action_ratio` 为 `8.90%`，但这一数值只表示 action 对输入有变化，不表示变化方向能够越障。
- **新信息**：不应直接奖励 height/action 差异。更可靠的做法是随机化障碍距离、不给 actor terrain ID，并在相同命令和初态下混合平地/障碍；此时高度图才是接触前唯一可用于选择越障动作的信息。
- **证据**：现有 57D proprioception 不包含地图内绝对障碍位置，117D 高度图提供前方局部地形；固定障碍位置则可能被固定时序或持续高抬腿策略绕过。
- **影响**：Stage 2 首轮只增加小额一次性越障成功项，保留原速度跟踪和正则；用正确图、平地替换图和错位图的成功率差验证因果依赖，不把敏感度比率作为训练目标。
- **待验证**：正确高度图下路缘成功率至少 80%，且相对平地替换图下降至少 40 个百分点，同时平地/转向保持 `12/12`。

### 2026-08-27 — 旧条件化探针的 3.60 m 不是 15 cm 路缘通过证据

- **背景**：旧 `conditioning_model796_seed11042.json` 记录 `curb_15cm/forward` 位移约 `3.60 m`，而 U-008 三种子最低路缘仍为 `0/3`。
- **新信息**：旧探针在手工重写 `terrain.env_origins` 后禁用了 base/joint reset event，机器人没有可靠重置到重新分配的地块；它还只运行 10 s、只记录位移且没有成功判定。统一为 20 s、零 base/joint 初态、`vx=0.35`、4 m platform 和“四轮均越过后沿且直立”后，15 cm 路缘三种子稳定卡在前沿，平地则稳定通过。
- **证据**：`stage2_audit_model796_conditioning_seed10042/10043/10044.json` 中平地为 `3/3`，最终 base local-x `5.2461 m`、最慢轮 `5.0032 m`；路缘为 `0/3`，最终 base local-x `0.7634 m`、无跌倒/非法接触并超时。路缘前/后沿为 local-x `1/5 m`，初始 height max 从平地 `-0.50 m` 变为路缘 `-0.35 m`，证明碰撞前已看到 15 cm 高差。真实 Isaac 稀疏轨迹可视化为 `stage2_audit_model796_seed11042.mp4`；本机 Docker 原生相机录制因 Vulkan `ERROR_INCOMPATIBLE_DRIVER` 无法实时完成，因此视频使用真实 base/wheel/height trace 绘制，不是重新仿真的动画。
- **影响**：两个 evaluator 现在共用 `s10_stairs_success` 的四轮/直立判定，并记录 spawn、障碍前后沿、初始高度、最终 base/四轮、fall、illegal contact、timeout 和 termination；`model_796` 的真实 15 cm 基线确定为失败，允许进入最小 Stage 2，但原 checkpoint、ONNX 和历史 artifacts 均不覆盖。
- **待验证**：若以后改变 platform 几何或 scanner 外参，需重新核对 local-x 后沿和初始高度覆盖；当前口径不再使用 root 位移阈值替代四轮通过。

### 2026-08-27 — 异步 reset 的小样本不能直接驱动 80/20 terrain curriculum

- **背景**：第一条 Stage 2 100-iteration run 在总体 stairs 成功率仅 `12.5%` 时出现非零 `move_up_rate`，与“高于 80% 才升高”不一致。
- **新信息**：curriculum 在异步 reset 的局部 env_ids 上执行，单次 `1/1` 成功会被误当成 100%；阈值必须基于累计的同类 episode 窗口，而不是一次很小的 reset batch。
- **证据**：无效 run `2026-08-27_12-27-03_finals-stage2-100-seed42` 在全局 iteration 836 被终止并排除；改为每类累计至少 64 个 episode 后，`2026-08-27_12-32-19_finals-stage2-smoke-v2-seed42` 在样本不足时保持 `move_up_rate=0`，对应最小测试验证 curb `2/2` 升高、stairs `1/2` 保持。
- **影响**：正式证据只使用修正后的 run；terrain 升降现在严格在窗口成功率 `>80%` 或 `<20%` 时发生，初始 reset 不计入，general replay 不参与障碍高度 curriculum。
- **待验证**：更长训练若继续使用该 curriculum，应额外观察每类窗口大小和 level 分布，避免稀有类别长期等不到一次决策。

### 2026-08-27 — Stage 2 在 100 iterations 形成高度图行为差异但未达成功且破坏正常路段

- **背景**：统一口径确认 `model_796` 不能通过 15 cm 路缘后，按 25% general replay、45% 单路缘、30% 上楼梯，从专用策略能通过而通用策略失败的最低已验证边界 8 cm 开始 Stage 2。
- **新信息**：512 environments、干净高度图、DR0 的有效 100-iteration run 让最低楼梯在训练末期出现高成功窗口，也让 15 cm 正确图闭环走到障碍后沿附近；但四轮严格成功仍为 `0/3`，平地替换图和错位图同为 `0/3`，success 下降为 0 个百分点，同时 General held-out 平地/转向从 `12/12` 退化到 `6/12`、湿滑从 `6/6` 退化到 `0/6`。
- **证据**：归档的专用 stairs `model_499` 在包含 8 cm 的 11 高度矩阵为 `132/132`，而 `model_796` 的 `continuous_stairs_0` 三种子均失败，因此 8 cm 是现有证据中的最低可学习边界。有效 run 为 `2026-08-27_12-33-17_finals-stage2-100-v2-seed42`，checkpoint 为 `model_895.pt`。三种子正确图的平均 base/min-wheel local-x 为 `5.076/4.870 m`，平地图为 `0.766/0.540 m`，错位图为 `0.780/0.567 m`；三组均 `fall=0/3`、`illegal=0/3`、`timeout=3/3`、无完成时间。单独 12-env 正确图复查也为 `0/3`，但 final base 为 `-0.343 m`，说明轨迹对 terrain grid/batch layout 敏感；因果百分点以三种高度输入同时运行的 24-env 矩阵为准。前向初始 absolute action delta L2 为 `0.1044`，平均高度 action delta L2 为 `0.1023`；command response 保留 `97.6%`，但这不能抵消闭环失败。完整汇总见 `stage2_100_model895_summary.json` 和 `stage2_100_model895_causal_seed*.json`。
- **影响**：按停止条件停在 100 iterations，不进入 200/400，不运行 MuJoCo，不启动 U-010 或完整路线。`model_800` 单 seed 回退探针仍能通过平地但不能过路缘；由于它未完成正常路段全矩阵验收，正式保留的通用基线仍是完整验证过的 `model_796`。
- **待验证**：下一轮先解释 25% replay 下的正常能力干扰，并在不增加 reward、router 或新框架的前提下改进 replay/优化节奏；重新训练前继续复用当前高度覆盖、符号、缩放、障碍位置和四轮成功定义，不应直接延长本 run。

### 2026-08-28 — 二值终点成功率会掩盖高度图条件化的连续进展

- **背景**：`model_895` 在正确图、平地替换图和错位图下的严格 15 cm 路缘结果都是 `0/3`，只看成功率会得出三种输入没有区别的结论。
- **新信息**：正确图的最慢轮平均到达 local-x `4.870 m`，而平地替换图和错位图只有 `0.540/0.567 m`；正确图距 `5.0 m` 后沿仅 `0.130 m`。这证明高度图已显著改变闭环行为和推进距离，但现有日志没有单独证明四轮何时完成上台、是否在平台顶面稳定行进，以及离障后是否恢复驱动，因此不能把连续进展升级解释为论文效果已经复现。
- **证据**：`artifacts/finals/s10_general_perceptive/stage2_100_model895_summary.json` 和三种高度输入同时运行的 `stage2_100_model895_causal_seed*.json`；三组均无跌倒和非法接触，但都因旧严格后沿判定超时。
- **影响**：`model_895` 保留为研究 checkpoint，不替换比赛基线 `model_796`。后续 evaluator 必须把 `ascent_success`、`platform_traverse` 和 `segment_exit` 分开，并记录接触序列和障碍前/中/后的动作；旧严格指标保留，不能降低阈值把 `0/3` 改写为成功。
- **待验证**：在较短平台、真实变化的成对初态上运行正确图/平地图/错位图反事实矩阵，确认“平地驱动、接近障碍时跨步、越障后恢复驱动”是否实际发生。

### 2026-08-28 — 论文复现不能等同于继续训练单帧 deployable MLP

- **背景**：Stage 2 从 `model_796` 直接续训 174D 单帧 MLP，并用一次性越障成功项尝试增强高度图条件化；当前目标已转为复现论文的自适应轮腿 locomotion 效果。
- **新信息**：[论文](https://arxiv.org/abs/2405.01792) 的 LLC 先用 PPO 训练三层 MLP teacher，teacher 可访问真值运动、接触、地形属性和无噪声外感知；随后以 student rollout、teacher 标注的 DAgger 训练 GRU student，student 才只使用带噪/偏置的 IMU、关节和高度感知时序。最终设计仍由一个 LLC 输出 12 个关节位置和 4 个轮速，不使用显式 gait selector 或 CPG；HLC 是 LLC 冻结后的独立导航阶段。
- **证据**：论文的 Training Procedure、Low-level Policy Details、Privileged Training 和 Comparison of Different Architectures；当前 `model_895` run 为 `logs/rsl_rl/deeprobotics_s10_general_perceptive/2026-08-27_12-33-17_finals-stage2-100-v2-seed42/`，不包含 teacher/student 或 DAgger。
- **影响**：开发改为双轨：比赛线冻结 `model_796 + Gate16 fallback`；论文复现线按无训练行为诊断、privileged teacher、GRU student、条件触发 HLC 推进。不得将 Stage 2 的高度图响应称为论文复现，也不再直接续训 `model_895` 到 200/400 iterations。
- **待验证**：先完成 R-001 并确认单一策略确有条件化的跨步与恢复；只有该诊断通过且跨运行时接口/动力学对齐后，才制定 R-002 teacher 的具体 observation、reward、terrain filtering 和验收合同。

### 2026-08-28 — R-001 短平台证据不足以证明论文式单策略行为

- **背景**：`model_895` 在原 4 m audit terrain 上对正确、平地替换和错位高度图表现出明显进展差异，但旧记录没有四轮逐帧接触，无法区分真正上台、越过后沿和上台后的稳定恢复。本轮不训练，在同一 seed、10 个可复现 spawn-x 偏移和每模型 40 个并行环境中，对 `model_796` 与 `model_895` 使用完全相同的四条件矩阵。
- **新信息**：独立 evaluator 通过 `/World/ground` mesh 的 5 mm 密集向下 raycast 实测短平台高 `0.1499999 m`、长 `1.0050 m`，三组平台物理边界逐 case 最大差为 `0`；1 m 平台可同时容纳轴向跨度约 `0.4554 m` 的四轮。`model_895` 的正确图 `ascent/traverse/segment_exit/recovery=1/1/5/0`（各 10 次），平地替换图为 `0/0/3/0`，向后错位 0.45 m 图为 `0/0/3/0`。唯一 ascent trial 在高度可见后有持续抬轮/接触转换，但没有在平台顶面重新形成持续稳定接触和速度跟踪。因此接触与 action 证据不能支持可重复的论文式 gait switching；严格后沿通过也不能替代 ascent/recovery。
- **证据**：结论文件为 `artifacts/finals/s10_general_perceptive/paper_r0_summary.json`，完整逐帧 trace 为 `paper_r0_model796_trajectories.npz` 和 `paper_r0_model895_trajectories.npz`，另有 `paper_r0_comparison.png` 与明确标注为 “real Isaac trace visualization (not a camera render)” 的 `paper_r0_model895_trace.mp4`。物理平地上 `model_895` 无 fall、illegal contact 或 NaN/Inf；按 body-frame 前向 `vx` 与命令之差计算，其 `velocity_error_rms=0.2044 m/s`，比 `model_796` 的 `0.1353 m/s` 高 `0.0691 m/s`，超过允许差 `0.0200 m/s`。wheel-air ratio 为 `0.4344` 对 `0.5613`，mean absolute leg action 为 `0.5876` 对 `0.6253`，后两项通过各自门槛。`model_796` 三种平台输入的 ascent 均为 `0/10`。
- **影响**：`behavior_effect_pass=false`，失败分类为“没有真正 ascent / 有 ascent 但没有稳定恢复 / 平地代价不可接受”；`segment_task_pass=false`，正确图严格 `segment_exit=5/10`，不得写成完整越障成功。`model_796` 继续作为比赛正式基线，`model_895` 只保留为研究 checkpoint。R-001 保持未解决，R-002 仍需等待 R-001 与 U-002，本轮不自动修复或续训。
- **待验证**：只有出现新的、独立授权的候选策略后，才复用同一短平台合同重新检查正确图 ascent、反事实因果差、接触序列、顶面恢复和平地回归；当前证据不支持进入 teacher、MuJoCo、U-009/U-010 或完整路线。

### 2026-08-28 — R-001 的负结果应关闭旧路线而不是阻塞 teacher

- **背景**：上一条记录把 R-001 保持为未解决，并让 R-002 等待 R-001 通过；但 R-001 的实际任务是诊断现有 `model_895`，不是要求该 checkpoint 必须先成功才能建立论文中的另一种 teacher/student 训练结构。
- **新信息**：逐帧 trace 中 wheel contact state 与 `force>=1 N` 一致，平地高 wheel-air ratio 不是额外 force threshold 误杀；strict exit 只要求四轮越过后沿，而 ascent 还要求四轮在顶面持续有效接触 0.2 s，因此 `5/10 exit > 1/10 ascent` 符合定义。`model_895` 的 10 个物理平地 case 中有 4 个最终最慢轮 local-x 不超过 `1.476 m`，即使修宽 ascent 条件也不能消除平地不稳定和 recovery `0/1`。
- **证据**：`paper_r0_model895.json` 的逐 case 结果、`paper_r0_model895_trajectories.npz` 的 contact/force trace，以及 `scripts/reinforcement_learning/rsl_rl/s10_paper_r0.py` 中独立的 ascent 与 `s10_stairs_success` exit 定义。
- **影响**：R-001 改记为“实验完成、能力失败”，`model_895` 路线关闭且不再重跑；R-002 不再等待它通过。下一步仅建立 R-002A privileged teacher 合同并完成 64 environments/2 iterations smoke；完整 MuJoCo 动力学对齐仍是 R-003 导出和比赛部署前置，不阻塞这次本机 smoke。
- **待验证**：R-002A 需确认 187D 无噪声 privileged actor/critic、16D action、接触/接触力/摩擦信号和全部 reward contribution 有限且可记录；smoke 不能当作越障能力证据。

### 2026-08-28 — privileged teacher 合同可在现有 manager-based PPO 链路内闭合

- **背景**：R-001 已关闭 `model_895` 的 direct MLP 续训路线；下一步需要先验证独立 privileged MLP teacher 的 observation、reward 和从零训练链路，而不是直接开始能力训练。
- **新信息**：现有 177D critic observation 可保持顺序并在末尾追加四轮 contact state、四轮 net-force magnitude 和 static/dynamic friction，形成 actor/critic 同为 187D 的无噪声合同；resolved wheel 顺序为 `fl_wheel/fr_wheel/hl_wheel/hr_wheel`。64-env 实测 contact 为 `[0,1]`，raw force 为 `[0,2686.0815] N`、固定 `0.01` 缩放后为 `[0,26.8608]`，normal friction 为 `(1.0,1.0)`，slippery 为 `(0.5,0.4)`。Isaac 会在 reset event 前调用 observation 函数探测 shape，因此 material helper 只在 `observation_manager is None` 的探测阶段返回 NaN shape sentinel；正式 manager 存在后缺少 `s10_material_properties` 仍明确报错，实际 reset observation 全部有限。
- **证据**：`list_envs.py` 显示 `General-Privileged-Teacher-Deeprobotics-S10-v0`；`test_s10_curriculum.py` 的 15 个测试通过并实际创建 64 environments 验证 `187/187/16`、轮序、有限值和 friction 分组。唯一正式 smoke 为 `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-28_05-00-40_finals-r002a-teacher-smoke-seed42/`，seed 42、DR0、从零完成 2 iterations/3072 steps，进程退出码 0；`params/env.yaml`、`params/agent.yaml`、TensorBoard、`model_0.pt` 和 `model_1.pt` 均存在，126 个标量无 NaN/Inf。最后一轮 joint power 为 `-0.0016033`，linear+yaw tracking 为 `0.0307346+0.0183727=0.0491073`，绝对比率 `0.0326492`。
- **影响**：R-002A 合同和 smoke 通过，R-002 成为下一阶段但本轮未启动。teacher 继续复用 PPO、mixed terrain、三层 `512→256→128` MLP、16D action 和现有 active regularizers；没有加入 terrain ID、gait/CPG/stairs success reward、speed-normalized COT、GRU/DAgger/HLC/router 或 Minimal Criterion filtering。逐轮 terrain normal 因无可靠现成接口仍是与论文的明确适配差异，不用 padding 或新框架伪造。
- **待验证**：R-002 需另定能力训练 iteration、held-out 和正常路段回归门槛后再单独授权；只有出现可靠逐轮 terrain-normal 接口或 teacher 能力证据表明该信息必要时，才评估补充该论文项。

### 2026-08-29 — 100 iterations 提升训练 tracking 但没有形成可用 teacher 能力

- **背景**：R-002A 已证明 187D privileged teacher 的接口和 PPO 链路成立；R-002B 需要先修 evaluator 的 observation slice，再用唯一一条 100-iteration run 判断早期可学习性，不能据此声称复现论文最终效果。
- **新信息**：运行时 ObservationManager 显示 174D deployable policy 的 `height_scan=57:174`，187D teacher 因前置 3D `base_lin_vel` 变为 `60:177`；evaluator 必须按 active term 顺序、每项实际展开维度和 concatenate 状态动态求 slice，否则反事实会误改 3 个非高度输入并漏改 3 个高度值。修复后三个 evaluator 都能在 teacher task 运行，flat/misaligned/noise/dropout/delay 只改 height_scan，teacher 的 base velocity、contact、contact force 和 friction 保持不变。
- **证据**：真实 manager 测试得到 `174/57:174/117` 与 `187/60:177/117`，187D 哨兵只有 `60:177` 改变；15 项 `test_s10_curriculum.py`、deployable runtime 子测试和 3 项 R-001 分析测试通过。唯一正式 run 为 `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-29_02-30-07_finals-r002b-teacher-100-seed42/`，完成 `1,228,800` transitions、退出码 0，67 个 TensorBoard scalar tags 全部有限；前/后 10 iterations 的 tracking 均值为 `0.5669/4.8933`，bad-orientation 为 `-0.2486/-0.0869`，末 10 轮 joint-power/tracking 比为 `0.0206`。但是七类最终 success rate 与 mean level 均为 0。`model_0/50/99` 的 general 都为 `0/20`，短平台正确图 ascent/recovery 都为 `0/10`；按较低 physical-flat RMS 选出的 `model_50` 在 seeds `10042/10043/10044` 为 `0/60`、flat/turn `0/12`，physical-flat RMS `0.3448 m/s`。正确图、平地替换图和错位图的 ascent/traverse/segment-exit/recovery 均为 `0/0/0/0`，scaled wheel-contact force 的 `p50/p95/p99/max=0.4003/0.5724/3.4925/5.8744`。完整 JSON/NPZ 位于 `artifacts/finals/s10_privileged_teacher/r002b/`。
- **影响**：`evaluator_contract_pass/training_body_pass/process_exit_clean=true`，`early_tracking_pass/paper_behavior_pilot_pass/curriculum_progress_pass/r002b_pass=false`；失败归类为 `optimization_failure`，本轮不调 reward、scale、curriculum 或 PPO，也不自动重训。当前分类 80/20 curriculum 按固定七类地形的 episode distance 成功率升降，与论文用速度误差低于命令 20% 的 minimal criterion 过滤生成地形不同；本 run 所有 mean level 为 0，尚未把采样推进到可学习的非平地边界。当前 logger 只提供全局 move-up/down rate，未提供逐类 move rate；RSL-RL 5.0.1 计算 adaptive KL 但不写 TensorBoard KL scalar，这两项按缺失记录而未伪造。
- **待验证**：R-002 仍未最终完成。下一步只能讨论后选择继续 teacher 300-iteration gate、先修 curriculum、先修 observation scaling 或先修 reward；在新的授权和门槛前不得继续 300/600 iterations，不得启动 GRU student、DAgger 或 R-003。100 iterations 只能说明训练目标在优化，不能证明跨地形 teacher 已学会论文式“驱动—跨步—恢复”。

### 2026-08-30 — full-command 改善固定前进但没有解除 command-insensitive 局部最优

- **背景**：R-002B 的高训练 reward 和长 episode 与闭环能力矛盾；现有 linear tracking 为 `5×exp(-||v-v_des||²/0.5)`，在 `vx=0.35 m/s`、actual vx 为 0 时仍给 `3.9135/5`。R-002B 末 10 轮 linear tracking 为 `3.8418`，physical-flat mean vx 仅 `0.0056 m/s`，说明高 reward 实际对应稳定站立而非命令跟踪。command curriculum 长期停在缩小的 `vx/vy=[-0.15,0.45]/[-0.12,0.12]`，所以 R-002C 只取消该 curriculum；不同时改 reward，才能单独判断 command excitation 是否为主因。
- **新信息**：站立 reward 随 `vx=0.15/0.35/0.45/1.00/1.50` 依次为 `4.7800/3.9135/3.3349/0.6767/0.0555`，完全跟踪均为 `5.0`。历史 artifacts 重新计算得到，R-002B `model_50` 的 physical-flat mean vx/RMS/wheel action/command delta 为 `0.00560/0.34480/0.06882/0.01773`，`model_796` 为 `0.40591/0.13531/3.13652/1.37441`。关闭 command curriculum 后，teacher 确实形成部分固定前进，但没有形成足够的命令条件化或轮驱动，因此低命令 curriculum 是诱因而非完整根因。
- **证据**：唯一正式 run `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-30_02-31-20_finals-r002c-full-command-50-seed42/` 从零完成 `614,400` transitions、退出码 0，`env.yaml` 固化 `command_levels=null` 和完整 `vx/vy/wz` 范围，66 个 TensorBoard scalar tags 全部有限。前/后 10 轮 episode reward 为 `-3.3240/24.1186`、episode length 为 `74.09/850.21`、linear/yaw tracking 为 `0.2855+0.1089/2.0696+0.9768`，但 xy/yaw error 同时从 `0.1239/0.1290` 升到 `1.2221/1.0037`，七类 terrain mean level/success 始终为 0，policy std 保持约 `0.20`。`model_0/25/49` 的 physical-flat RMS 为 `0.37159/0.17736/0.17020`；候选 `model_49` mean vx 为 `0.25610 m/s`，但 command delta 仅 `0.02473`（相对 `model_50` 仅 `1.395×`，未达 `5×`）、wheel action `0.04566`、final x `1.481 m`，正确/平地替换/错位图 ascent 均为 `0/10`。seed 10042 general 为 `0/20`、flat/turn `0/4`，无 illegal/NaN，楼梯场景有 2 次 fall。完整 JSON/NPZ 位于 `artifacts/finals/s10_privileged_teacher/r002c/`。
- **影响**：`stationary_local_optimum_confirmed/full_command_contract_pass/training_body_pass/process_exit_clean=true`，`command_excitation_pass/flat_capability_pass/r002c_pass=false`。完整命令让 mean vx 与 RMS 过门槛，却让训练 reward 在速度误差恶化时继续上升；mean policy std 也未塌缩，所以主分类从宽泛 `optimization_failure` 细化为 `reward_objective_failure`，而不是把失败归因于 terrain curriculum 或单纯训练不足。本轮停在 50 iterations，不 resume，不改 reward/PPO/terrain/observation/action scale/init noise。
- **待验证**：下一轮须讨论后再授权一个单变量实验；优先验证论文式非零命令项 `exp(-2×||v-v_des||²)+v_des·v_actual` 能否同时提高 command delta、wheel action、final x 和 general flat/turn。若 reward 修正后 wheel action 仍低，再单独测试 wheel exploration/init noise；独立 flat bootstrap 只作为第三选择。不得自动延长训练、并行调参或启动 GRU/DAgger/student/HLC。

### 2026-08-30 — 论文式线速度 reward 与对称命令仍未形成双向因果控制

- **背景**：R-002C 不是只形成“部分前进”，而是 stop、forward、lateral、turn 都实现近似相同的 `[vx,vy,wz]≈[0.25,-0.11,0.25]` fixed-arc motion；四类 mean velocity 的两两 L2 仅 `0.0249–0.0571`，共同均值为 `[0.2554,-0.1120,0.2510]`，RMS spread `0.02342`。stop planar speed `0.27447 m/s`，forward-stop vx 差 `0.00876 m/s`，turn-stop wz 差 `0.00128 rad/s`，mean command action delta `0.02473`，因此 full-command 并未建立命令因果性。
- **新信息**：论文非零命令项包含 `c·v`。对 command-independent 的固定速度有 `E[c·v_fixed]=E[c]·v_fixed`；若继续使用 `vx=[-0.5,1.5]`，正均值会系统性奖励固定前进，所以该 reward 必须与 `vx=[-1,1]`、`vy=[-0.4,0.4]`、`wz=[-1,1]` 的零均值对称命令一起验证。R-002D 保持 `command_levels=null`，零命令用 `2exp(-||v||²/0.5)`，非零命令用 `exp(-||v-c||²/0.5)+c·v`；没有 clip、detach 或额外 shaping。
- **证据**：唯一正式 run `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-30_04-25-45_finals-r002d-paper-reward-symmetric-50-seed42/` 从零完成 `614,400` transitions、退出码 0，66 个 TensorBoard tags 的 3298 个标量全部有限。前/后 10 轮 episode reward 为 `-1.1887/46.3384`、episode length 为 `74.65/857.39`、linear/yaw tracking 为 `0.4546+0.1237/3.4018+0.9750`，但 xy/yaw error 同时从 `0.1186/0.1367` 增至 `0.9502/1.0054`，七类 terrain mean level/success 全为 0。三 checkpoint 均无 physical-flat fall/illegal/NaN；候选 `model_49` 的 command delta 仅 `0.04867`，forward/backward vx 为 `0.28150/0.00844 m/s`，stop planar speed `0.27751 m/s`，turn-left/right wz 为 `0.30523/0.31296 rad/s`，forward/backward wheel action为 `0.06017/0.04866`。候选 R-001 physical-flat RMS/位移/wheel action 为 `0.17185/1.770/0.06034`，三种平台输入均无 ascent/traverse/exit/recovery；完整 JSON/NPZ 位于 `artifacts/finals/s10_privileged_teacher/r002d/`。
- **影响**：训练 reward 与 episode length 的上升仍不能替代命令因果验收；策略最多学到“部分命令触发固定弧线、部分命令停住”，没有学到前后和左右转的符号对称控制。`fixed_motion_solution_confirmed/paper_reward_contract_pass/symmetric_command_contract_pass/training_body_pass/process_exit_clean=true`，`bidirectional_command_pass/flat_capability_pass/r002d_pass=false`，失败分类为 `reward_conditioning_failure`。general 因前置 gate 失败而跳过，本轮按要求停在 50 iterations。
- **待验证**：R-002 仍未完成；下一轮必须先讨论为何 50 iterations 内 reward 的命令梯度没有转化为 action 与速度的符号响应，再单独授权实验。不得自动延长本 run、调参重跑、启动 GRU/DAgger/student/HLC 或 R-003。

### 2026-08-30 — 从零动作探索尺度是主要瓶颈但不是充分条件

- **背景**：R-002D 在论文式线速度 reward 与零均值对称命令下仍只有 `0.04867` command action delta 和最高 `0.06017` wheel action，无法判断策略是没有可用 reward 梯度，还是从零训练的 `init_noise_std=0.2` 对 5.0 轮速 scale 探索不足。R-002E 因此只允许把 privileged teacher 的 PPO 初始噪声改为 `1.0`。
- **新信息**：resolved action 合同表明 raw std `0.2→1.0` 把 hipx/其余腿/轮速 target std 从 `0.025/0.05/1.0` 提高到 `0.125/0.25/5.0`，仍低于腿/轮 `25.76/65.5 rad/s` 限速且不改变 decoder、joint order 或 scale。单变量变化使候选 command delta 达到 `0.36570`（R-002D 的 `7.51×`），forward/backward wheel action 达到 `0.51020/0.47511`（`8.48×/9.76×`），stop planar speed 降到 `0.04738 m/s`，backward vx 得到正确负号。这一组因果改善强支持低探索尺度是 R-002D 的主要瓶颈；但 forward/backward 只有 `0.14718/-0.10892 m/s`，gap `0.25610`，左右转 wz 仍近零，所以它不是 50 iterations 内形成完整命令控制的充分条件。
- **证据**：64-env、2-iteration scratch smoke `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-30_05-32-03_finals-r002e-init-noise-smoke-seed42/` 退出码 0，64 个 TensorBoard tags 的 124 个标量全部有限；由于唯一正式 run 在本次审计开始时已存在，smoke 实际在正式 run 后补做并在 summary 中保留顺序偏差。唯一正式 run 为 `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-30_05-08-18_finals-r002e-init-noise1-50-seed42/`，seed 42、DR0、从零完成 `614,400` transitions，`model_0/25/49` 和参数文件均已写盘，66 个 TensorBoard tags 的 3298 个标量全部有限；训练正文完成后的本机 Isaac/Vulkan 关闭阶段返回码 1，按纪律未重跑。候选 `model_49` conditioning 无 fall/illegal/NaN；合同、完整 JSON/NPZ、训练日志、训练指标和保护哈希位于 `artifacts/finals/s10_privileged_teacher/r002e/`，model_796/model_895、11 个旧 ONNX、R-001 与 R-002A/B/C/D 均保持字节级不变。既有执行的正式 run name 少 `p0`，conditioning 使用 `height_mode=all`，且 R-002E 目录额外含一次本轮禁止的 R-001 evaluator；这些偏差均保留原始证据，本次审计未重跑或删除。
- **影响**：八个 gate 为 `exploration_scale_contract_pass/smoke_train_pass/training_body_pass/exploration_effect_pass=true`，`process_exit_clean/bidirectional_command_pass/flat_capability_pass/r002e_pass=false`。R-002D 的主要失败不能再仅归因于 reward 梯度缺失；更大训练时随机探索已形成更强 deterministic policy mean action 分离、轮驱动和前后符号响应，但残余问题集中在速度幅度和 yaw 条件化。三 checkpoint 的 command delta、轮 action 与双向强度持续改善但最终未过门槛，故失败分类为 `early_learning_progress_only`；general 因双向前置 gate 失败而跳过，R-002 仍未完成。
- **待验证**：本轮严格停在 50 iterations，不试其他 noise、reward、wheel scale、flat-only bootstrap 或延长训练。后续若要区分“仍需更多优化时间”和“yaw/速度目标仍有结构性冲突”，必须先讨论并另行授权新的单变量合同；在 R-002 通过前不得启动 R-003、GRU、DAgger、student、HLC、MuJoCo、U-009/U-010、完整路线或 release。

### 2026-08-30 — 继续优化使 linear 收敛，但 yaw 与 lateral 能力分裂

- **背景**：R-002E 的 `model_49` 已出现 command delta、轮动作和前后符号响应的单调增长，但 50 iterations 内速度幅度和 yaw 未过门槛；R-002F 只验证训练时间，不改训练代码、reward、命令、terrain、observation、action scale、PPO、noise 或 evaluator。
- **新信息**：从 `model_49.pt` 完整恢复 actor、critic、optimizer、iteration 49 和 checkpoint policy std mean `0.925629` 后，额外 100 iterations 把候选的 forward/backward vx 推到 `0.43570/-0.79993 m/s`、gap 推到 `1.23563`，linear contract 全部通过；command delta 达 `0.75778`，forward/backward 最大 wheel action 达 `0.91322`，stop planar speed 降至 `0.02064 m/s`。与此同时 turn-left/right wz 仍为 `-0.00807/-0.00026 rad/s`，lateral-left vy 仅 `0.00292 m/s`。这不是统一能力的缓慢收敛，而是 linear 已形成、yaw/lateral 仍缺失的能力分裂。
- **证据**：唯一正式 run `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-30_07-10-50_finals-r002f-continue100-seed42/` 连续记录绝对 iterations `49..148`，新增 `1,228,800` transitions，累计 `1,843,200`；`model_50/75/100/125/148` 和最终 TensorBoard 全部可读且有限。五个 checkpoint 的旧 gate 项数为 `6/8/8/8/8`，双向 linear strength 为 `0.11944/0.24497/0.39912/0.43570/0.41345`；按既定排序选择 `model_125`。完整 resume 合同、训练趋势、五个 conditioning JSON、保护哈希和总结位于 `artifacts/finals/s10_privileged_teacher/r002f/`，teacher/config `17/17` 与 evaluator `3/3` 测试通过。
- **影响**：必须把三个结论分开记录。训练完成：100 次更新、最终 checkpoint 和 TensorBoard 完整，`training_completion/artifact_integrity=true`。进程退出：启动及 ETA 0 后都有已知 Vulkan/GPU foundation 信息，但 Docker 返回 0，故 `process_exit_clean=true`、`shutdown_only_vulkan_failure=false`。模型能力：`continued_progress/linear=true`，`bidirectional/yaw/lateral/full/flat/r002f=false`；General 因旧 bidirectional gate 失败而未执行，失败分类为 `linear_converged_yaw_or_lateral_missing`。
- **待验证**：本轮已严格停止在 100 个新增 iterations，不能用更多同配置训练掩盖 yaw/lateral 缺失。下一步须先讨论这一能力分裂是否来自目标结构或命令到动作的条件化冲突，再单独授权实验；在此之前不启动 R-003、GRU、DAgger、student、HLC、MuJoCo、U-009/U-010、完整路线或 release。

### 2026-08-30 — signed wheel trace 将命令条件化、有效动作结构和物理响应分开

- **背景**：R-002F 已有前后 linear 能力，却缺失 yaw 和 lateral；旧 evaluator 只保存 mean-absolute action，不能判断 teacher 是否收到命令后改变了动作、是否形成左右轮差速、以及差速是否真的产生 yaw。R-002G 不训练，只在现有 evaluator 中补首步、全段和后半段 signed action 聚合，并以能左右转的 `model_796` 作为符号参考。
- **新信息**：resolved command 比例为 zero/only-y/only-x/only-yaw/positive-x/normal=`0.1/0/0/0.1/0/0.8`，范围为 `vx/vy/wz=[-1,1]/[-0.4,0.4]/[-1,1]`。normal 连续分布要求精确 `vx=0,wz=0,vy≠0` 的概率为 0，planar threshold 又只会同时清零 vx/vy，因此 `[0,0.25,0]` 没有专门覆盖；pure-yaw 则至少有显式 10%，normal threshold 还增加约 `6.283%`，不能把 yaw 缺失写成无样本。三个模型的 lateral vy 为 `0.00292/0.00627/-0.01436 m/s`，都低于 `0.05`，支持训练覆盖缺口但不证明硬件不支持横移。
- **新信息**：当前 reward 下 forward/backward、lateral 和 `|wz|=0.5` 的 stationary→ideal weighted gain 分别为 `1.69898/0.90002/0.78694`。yaw 命令的 zero-planar 项最大为 `10`；伴随 planar speed `0.05/0.10/0.15/0.20 m/s` 会损失 `0.04988/0.19801/0.44003/0.76884`，`0.20244 m/s` 即抵消最大 yaw gain。该 margin 支持探索障碍假设，但单靠公式不能证明训练失败的根因。
- **证据**：`model_796` 在同一 physical-flat evaluator 中实现 turn-left/right wz=`+0.43499/-0.31707 rad/s`，无 fall/illegal/NaN，排除了 evaluator、wheel order、`raw×5` decoder 和这套平地动力学完全不能 yaw。`model_125/148` 的四个 turn `|wz|` 均小于 `0.05`，但 whole 16D turn-vs-stop L2 已有 `0.4995/0.4982` 和 `0.9278/0.6275`，证明“action conditioning 存在”不等于“有效 yaw 动作结构存在”。`model_125` turn-pair wheel cosine=`-0.2760`，左右 contrast 未形成参考符号；`model_148` 已增长为 cosine=`-0.9626`，同方向对 reference cosine=`0.8440/0.7801`，但 wheel-delta L2 仅为参考的 `6.34%/8.99%`，后半段也只有 `5.70%/11.12%`。因此现有证据支持 yaw action-pattern 幅度不足；尚未达到“相似且幅度足够却无 yaw”的条件，不能转而宣称腿姿态、轮接触或摩擦是根因。
- **证据**：完整输入为 `conditioning_model125_seed12042.json`、`conditioning_model148_seed12042.json`、`conditioning_model796_seed12042.json`，比较与 gates 为 `signed_action_comparison.json` 和 `r002g_summary.json`，均位于 `artifacts/finals/s10_privileged_teacher/r002g/`。evaluator 继续从运行时 ObservationManager 解析 187D teacher 与 174D General 的 height term；17 项 teacher/config、3 项既有 evaluator analysis 和 1 项新增 signed-artifact 合同测试通过。
- **影响**：诊断 gates 除 `yaw_dynamics_or_stance_failure_supported=false` 外全部为 true，`r002g_diagnostic_pass` 只表示证据完整，不表示 teacher 能力通过。`model_125→148` 的轮 signature 明显增长，允许以后讨论续训，但实际正确方向 yaw 只改善 `0.01375/0.01768 rad/s`，仍在 plateau。唯一下一步建议为 A：讨论一个 command-axis coverage / yaw-objective 受控实验；本轮不实现、不训练 R-002H，R-002 继续未完成且 R-003 不得启动。
- **待验证**：只有后续 teacher 在两侧都达到与 `model_796` 相似且幅度足够的 wheel signature 后仍无 yaw，才优先检查腿姿态、四轮接触与轮地摩擦；在此之前不把 dynamics/stance 作为已支持根因。

### 2026-08-30 — 提高 yaw objective 只放大右转，并与 stop retention 发生竞争

- **背景**：R-002G 表明 `model_148` 已有与 `model_796` 同方向的左右差速轮 pattern，但幅度只有参考的 `6.34%/8.99%`，实际 turn-left/right wz 仅 `+0.00567/-0.01794 rad/s`。R-002H 因此保持命令、observation、action、PPO、noise、terrain、curriculum、DR、termination 和动力学全部不变，只把 teacher 的 yaw tracking weight 从 2 提到 5。
- **新信息**：更大的 yaw objective 并没有对称放大既有 pattern。`model_150` 仍保留 linear，但左右 pattern 仅为基线 `1.03×/1.40×`，实际 yaw 没有实质改善。继续到 `model_197` 时右转 pattern 增至 `3.35×`、对 model_796 cosine=`0.9198`，右转 wz 增至 `-0.12849 rad/s`；左转 pattern 仅 `1.25×`、wz 仍为 `+0.00375 rad/s`。这证明 objective gain 能影响 signed wheel amplitude 和实际 yaw，但影响是单侧且不足以建立双向能力。
- **证据**：唯一正式 run `2026-08-30_10-53-30_finals-r002h-yaw-weight5-50-seed42` 从 R-002F `model_148` full resume，完成 50 iterations/`614,400` transitions、退出码 0；`model_150/175/197`、TensorBoard 和 resolved YAML 完整，3298 个 scalars 全有限。相同 seed 12042 的六命令矩阵和 16D/4D signed action 位于 `artifacts/finals/s10_privileged_teacher/r002h/checkpoint_matrix.json` 与 `signed_wheel_action_analysis.json`。三个新 checkpoint 都无 physical-flat fall/illegal/NaN；按强制排序选出的 `model_150` forward/backward vx=`+0.43084/-0.77078 m/s`、stop planar=`0.01310 m/s`，但 turn-left/right wz=`+0.00715/-0.00013 rad/s`。
- **影响**：pattern 幅度与实际 yaw 的对应关系只在右转成立；到 `model_197`，stop planar 同时从基线 `0.00455` 增至 `0.14504 m/s`，左右 pure-turn planar 为 `0.14951/0.17668 m/s`，说明继续增强 yaw objective 已与 stop/planar retention 竞争。`reward_objective_contract/resume_contract/training_body/process_exit_clean/linear_retention=true`，`yaw_objective_effect/yaw_bidirectional/r002h=false`；实验级分类为 `linear_regression`。General 因没有 checkpoint 同时通过 strict yaw 与 linear 而跳过。
- **待验证**：lateral-left 在三个新 checkpoint 只有 `+0.00225/+0.01579/-0.00865 m/s`；本轮没有改变 pure-lateral 覆盖，所以不能从 yaw objective 结果推导 lateral 能力。R-002 仍未完成，R-002I 不自动获准；若继续，必须另行讨论并明确授权新的单变量实验，不能自动提高 weight、增加新 reward、延长训练或启动 R-003/student。

### 2026-08-30 — 增加 pure-yaw 命令覆盖没有形成可测双向 yaw

- **背景**：R-002H 保持 10% 显式 pure-yaw 覆盖并把 yaw reward weight 提到 5 后，只在训练末放大右转且伴随 stop 漂移；R-002I 因此固定 reward、PPO、terrain、DR0、noise、action scale、termination 和 lateral coverage，只把 teacher 的显式 pure-yaw 覆盖从 10% 提到 30%。
- **新信息**：resolved stop/pure-yaw/normal 比例为 `10%/30%/60%`，pure-lateral 仍为 0。真实 generator 的 1,024,000 次输出中正负 pure-yaw 数量失衡仅 `0.153%`、平均绝对幅度差 `0.010%`，排除了配置未生效或符号/幅度采样偏置；但三个新 checkpoint 的正确方向最小 yaw 最高只有 `0.00786 rad/s`，没有达到 `0.08` coverage-effect 下限。更多 pure-yaw 样本没有把已有 wheel pattern 幅度转化为实际双向 yaw。
- **证据**：唯一正式 run `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-30_12-04-05_finals-r002i-pure-yaw30-50-seed42/` 从 R-002H `model_150.pt` full resume，完成 50 iterations/`614,400` transitions、退出码 0；`model_150/175/199` 与 3298 个有限 TensorBoard scalars 完整。固定 seed 12042 的 turn-left/right wz 为 `+0.00677/-0.02237`、`+0.00786/-0.01397`、`+0.00765/+0.00125 rad/s`。强制排序选出的新 `model_150` 保留 forward/backward=`+0.41973/-0.57694 m/s`、stop planar=`0.01817 m/s`，左右 wheel-pattern cosine=`-0.96794`、对 model_796 cosine=`0.85774/0.79314`，但 pattern 幅度仅为参考的 `7.27%/8.78%`。完整证据为 `artifacts/finals/s10_privileged_teacher/r002i/` 下四个 JSON。
- **影响**：`command_coverage_contract/resume_contract/training_body/process_exit_clean/linear_retention=true`，`yaw_coverage_effect/yaw_bidirectional/r002i/r002=false`，分类为 `yaw_coverage_nonresponsive`。这次结果不支持继续提高 yaw weight；失败的新 checkpoint 不替换 R-002H `model_150`。没有 checkpoint 同时通过 strict yaw 与 linear，故跳过 General，R-003/student 仍禁止启动。
- **待验证**：若后续继续研究 yaw，应先讨论左右镜像数据或策略约束，而不是再提高 yaw weight；pure-yaw 双向实际响应与 linear 同时稳定前，不增加 pure-lateral coverage。lateral 必须另开单变量实验，且本轮没有为其提供通过证据。

### 2026-08-30 — teacher 从一开始就是 direct yaw-rate，heading/rate mismatch 不是根因

- **背景**：R-002J 原计划只把 teacher 的 `heading_command` 从 true 改为 false，用 20 秒命令 trace 先证明 heading target 与 direct yaw-rate 的语义差异，再从 R-002I `model_150` 完整续训 50 iterations。合同规定 `direct_yaw_rate_contract_pass` 不通过必须在训练前停止。
- **新信息**：实际配置继承链与假设相反。`DeeproboticsS10PrivilegedTeacherEnvCfg → GeneralPerceptive → General57D → StairsStable57D → Stairs57D → StepEnvCfg`；`StepEnvCfg` 自提交 `e2bc5164` 起已经设置 `heading_command=False`、`rel_heading_envs=0.0`。R-002A 至 R-002I 的 9 份 resolved `env.yaml` 全部为 direct yaw-rate。R-002I 的 102.4 万次 runtime audit 中正负数量失衡 `0.153%`、平均绝对幅度差 `0.010%`，审计的本来就是直接 `wz`，不是 heading target。
- **证据**：R-002I resolved 文件为 `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-30_12-04-05_finals-r002i-pure-yaw30-50-seed42/params/env.yaml`，其中 `heading_command:false`、`rel_heading_envs:0.0`；继承赋值位于 `source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_s10/step_env_cfg.py:161-162`。R-002J 合同、论文差异、未执行训练记录、历史 baseline 引用与总结位于 `artifacts/finals/s10_privileged_teacher/r002j/`。
- **影响**：当前与 R-002I 的 resolved 命令语义完全相同，重复在 teacher 子类写 `False` 只是 no-op，不是训练变量。`direct_yaw_rate_contract_pass=false`，因此未伪造两份相同配置的 20 秒 A/B trace，未启动正式 run、resume、checkpoint evaluator 或 General；分类为 `heading_rate_mismatch_not_root_cause`。R-002I 的 yaw 失败已发生在 direct yaw-rate 训练下，不能再用训练/验收语义不一致解释。
- **新信息**：论文表 S2 的单次 PPO batch 为 `500,000`，当前为 `12,288`，比例 `40.6901×`；本地 50 iterations 的 `614,400` transitions 只相当于 `1.2288` 个论文 batch 的原始样本量。R-002B/C/D/E/F/H/I 正式训练共 `5,529,600` transitions，连同 R-002A/R-002E smoke 共 `5,535,744`，分别是 `11.0592/11.071488` 个论文 batch 的样本计数等价；这不代表小 batch PPO 已复现论文同等优化阶段。论文/当前的 entropy、epochs、minibatches、episode 分别为 `0.001/0.003`、`4/5`、`20/4`、`10/20 s`，命令范围分别为 `±2.5/±1.2/±1.5` 与 `±1.0/±0.4/±1.0`。
- **待验证**：停止继续串联 50-iteration 微调。下一轮先制定论文尺度 PPO/总训练量合同，系统处理 batch、总 transitions、entropy、epochs 和 minibatches；不在本轮扩大命令范围，也不在训练规模问题排除前实现镜像 loss/PPO。lateral 仍未解决，R-003/student 继续禁止启动。

### 2026-08-30 — 8GB 本机可完成一次近论文尺度 PPO update

- **背景**：R-002J 发现此前 `512×24=12,288` 的 PPO batch 仅为论文 `500,000` 的约 1/40.69；在继续能力训练前，先单独验证 RTX 4060 Laptop 8GB 是否能承载接近论文 batch 的完整采样与更新链路。
- **新信息**：`256×1950=499,200`，相对论文 batch 误差 `0.0016`，可精确分为 20 个 `24,960` minibatch；4 epochs 共执行 80 个 optimizer minibatch steps。1950 个 20 ms control steps 是 39 s simulated time，约覆盖每个 env 3.9 个 10 s episode。General-Perceptive 的 24 steps、entropy `0.003`、5 epochs、4 minibatches 和 20 s episode 未被继承修改。
- **证据**：训练前静态合同与 64-env runtime 合同退出码 0，实测 `187/187/16`。唯一 run `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-30_15-00-43_finals-r002k-paper-batch-smoke-seed42/` 从零完成 499,200 transitions 和一次 PPO update，rollout/update/进程墙钟为 `254.294/2.205/327.429 s`，整卡峰值显存 `7055/8188 MiB`、余量 `1133 MiB`，退出码 0。`model_0.pt` 可重载，actor/critic/optimizer state 为 `9/8/17`，66 个 TensorBoard scalar 和 checkpoint 浮点 tensor 全有限；合同、指标与总结位于 `artifacts/finals/s10_privileged_teacher/r002k/`。
- **影响**：`paper_ppo_contract_pass/paper_batch_smoke_pass/process_exit_clean/r002k_pass=true`，分类为 `paper_batch_feasible`。本机显存没有触发 paper-scale batch 上限，但峰值已达 86.16%，正式多 batch 训练仍应按同一配置监控，不能把这次单 update 解释为长期稳定性或 teacher 能力。
- **待验证**：`r002_pass=false`；本轮未运行六命令 evaluator、General、第二次 smoke、自动降 batch、镜像损失或 student。R-002K 结束时 R-002L 仍需下一轮单独设计和授权；随后实际 R-002L 合同选择从 smoke checkpoint 完整续训，smoke 本身仍未替换任何历史正式基线。

### 2026-08-31 — 10 个论文尺度 batch 仍只有早期 command separation

- **背景**：R-002K 只验证一次 `256×1950=499,200` transition、4 epochs、20 minibatches 的 PPO update 能在 8GB 本机完成；R-002L 固定 reward、PPO、命令分布/范围、terrain、observation/action、noise、DR0 和 30% pure-yaw，只将 checkpoint 间隔改为 3，并从 R-002K `model_0` 完整续训 9 次。
- **新信息**：同一 lineage 累计到 10 个近论文 batch/`4,992,000` transitions 后，确定性 command action separation 已从 R-002K 的 `0.01743` 单调增至新 checkpoint 的 `0.02237/0.03474/0.06599/0.06808`，训练 mean reward 由首轮 `12.62` 到末轮 `23.15`；这支持“仍在学习”，但不支持“能力已形成”。强制排序候选新 `model_0` 的 stop planar 为 `0.2019 m/s`，forward/backward vx 为 `-0.16538/-0.15654 m/s`，turn-left/right wz 为 `-0.13837/-0.07494 rad/s`；最终 `model_8` 也没有形成 stop、前后或左右转。
- **证据**：唯一正式 run `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-30_15-33-40_finals-r002l-paper-batch-continue9-seed42/` 完成 iterations `0..8`、退出码 0，写出 `model_0/3/6/8.pt`；9 次 rollout/update 合计 `2382.400/17.504 s`，进程墙钟 `2520.952 s`，峰值显存 `7552/8188 MiB`。66 个 TensorBoard tags 的 594 个 scalar 和全部 checkpoint tensor 有限；现有 logger 未输出 exact KL，产物明确记录这一监控缺口而未推测数值。R-002K 原始 checkpoint与全部新 checkpoint 的 seed 12042 六命令 JSON、gates、resume 合同和总结位于 `artifacts/finals/s10_privileged_teacher/r002l/`。
- **影响**：`paper_resume_contract/paper_training_body/process_exit_clean=true`，`command_conditioning/stop/linear_bidirectional/yaw_bidirectional/early_teacher_capability/r002l/r002=false`，失败分类为 `paper_scale_learning_progress_insufficient`。五个 checkpoint 均无 fall/illegal/NaN；General 因 early gate 失败而跳过，失败候选不替换历史正式基线。
- **待验证**：本轮严格停止在 9 个新增 update，没有自动续训。由于 command delta 在所有保存点持续改善，下一轮可另行授权再增加 10 个论文尺度 batch；仍不得据此验收 lateral、复杂地形或启动 R-003/student。若继续要求逐 update exact KL，须在下一次训练前先把该 scalar 接入 logger，不能事后重建或用 learning-rate band 冒充。

### 2026-08-31 — 累计 20 个论文尺度 batch 形成 command/stop 但未形成 linear/yaw

- **背景**：R-002L 同一 lineage 累计 10 个 paper-scale batch 后 command delta 持续上升，但 stop、linear 和 yaw 都未形成；R-002M 固定所有训练配置，只允许从最新 `model_8` 完整续训恰好 10 个相同 batch。训练前检查发现 rsl_rl 5.0.1 加载 optimizer 后不会同步 `PPO.learning_rate`，会使 adaptive 调度从配置初值而非 checkpoint LR 继续。
- **新信息**：源 checkpoint 的 optimizer LR 为 `0.00576650390625`，resolved 初值为 `0.0001`；公共 resume 路径在 load 后同步这一状态并打印证据，未修改 PPO 超参。R-002M 记录 LR min/max/final=`0.00256289/0.00576650/0.00384434`，未触及 `1e-5/1e-2` 上下界，但 updates 3–7 出现连续 `1.5×` 上下反转。由于 exact KL 仍未输出，只能确认 adaptive 调度振荡和数值有限，不能证明 KL 因果或把 LR 当 KL。
- **证据**：唯一正式 run `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-31_03-09-53_finals-r002m-paper-batch-continue10-seed42/` 完成绝对 iterations `8..17`、新增 `4,992,000` transitions、lineage 累计 20 updates/`9,984,000` transitions，退出码 0；rollout/update/墙钟为 `2329.683/17.970/2461.443 s`，峰值显存 `6580/8188 MiB`。66 个 TensorBoard tags 的 660 个 scalar 与 `model_9/12/15/17` tensor 全有限，369 个历史 artifact/checkpoint 哈希不变。seed 12042 六命令评估全部无 fall/illegal/NaN；`model_15` 的 command delta/stop planar/`|wz|` 为 `0.11267/0.00115/0.00101`，forward/backward vx=`+0.02106/-0.19882`，turn-left/right wz=`+0.00100/-0.00157`。最终 `model_17` 对应为 `0.11645/0.00122/0.00033`、`+0.02366/-0.18504`、`+0.02243/-0.00147`。完整合同、训练指标、checkpoint matrix 与总结位于 `artifacts/finals/s10_privileged_teacher/r002m/`。
- **影响**：仅 `model_15` 同时通过 command conditioning 和 stop；四个新 checkpoint 均不通过双向 linear/yaw，所以 `early_teacher_capability/r002m/r002=false`，General 跳过，分类为 `paper_scale_command_separation_without_control`。候选排序为 `model_12→17→15→9`，失败候选不替换历史基线。`model_15/17` 的 forward、backward、left、right 数值均相对 R-002L `model_8` 改善，故任一新 checkpoint 的 physical-direction progress 为 true，但候选 `model_12` 只有 `3/4`，且任何趋势改善都不替代绝对能力门槛。
- **待验证**：累计 20 batch 后严格停止，不再建议直接追加第三个 10 batch。下一轮改为审计 adaptive LR、有效/exact KL、逐项 reward contribution 与 rollout command/return 关联；在审计前不增加 yaw weight、pure-yaw 比例或镜像损失。lateral、复杂地形、感知越障和 R-003/student 仍未获准。

### 2026-08-31 — 单 update 的 exact KL 健康，方向信号整体对齐但偏弱

- **背景**：R-002M 的 TensorBoard 只能看到逐 update LR，连续 `1.5×` 反转无法区分“每个 update 内 KL whipsaw”和“不同 rollout 间分布变化”。R-002N 从最新 `model_17` 分叉一个不计 lineage 的可丢弃 paper batch，只诊断 optimizer 与 rollout 信号，不做能力评估。
- **新信息**：4×20 个 minibatch 的 exact KL 有 78/80 位于 `[0.005,0.020]`、2 个低于 `0.005`、0 个高于 `0.020`；LR 只在第 2 个 minibatch 因 KL `0.00226379` 上调一次，之后固定在 `0.00576650`，没有下降或方向切换。移动命令中正确方向占 `45.64%`，正确相对错误方向的 storage reward/return/advantage gap 为 `+0.03485/+0.59899/+0.15419`，说明整体优化信号方向为正但优势小、正确样本不足一半；pure lateral 仅 1/0 条，无法判断该轴。
- **证据**：唯一 run `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-31_04-44-33_finals-r002n-ppo-signal-audit-seed42/` 完成 499,200 transitions，rollout/update/进程墙钟 `213.500/2.180/274.1 s`，退出码 0。80 组 KL/LR 全有限且阈值路径逐项匹配，499,200 transition 分类守恒，actor/critic/optimizer/iteration/std/LR 完整 resume；三份 JSON 位于 `artifacts/finals/s10_privileged_teacher/r002n/`。
- **影响**：`instrumentation_contract_pass/rollout_signal_contract_pass/r002n_diagnostic_pass=true`，主分类 `exploration_signal_aligned_but_weak`，次分类 `optimizer_signal_healthy_policy_still_early`；本次数据不支持 `adaptive_kl_whipsaw` 或整体 `reward_advantage_signal_misaligned`。rsl_rl 5.0.1 有 symmetry、data augmentation 与 mirror loss 接口，但本轮只审计能力，未实现 mapping 或启用。生成 checkpoint 已隔离，不评估、不晋升、不 resume，`r002=false`。
- **待验证**：observation velocity 与随后 reward 有一步偏移，storage reward 对 timeout 还含 bootstrap，不能作严格因果结论；forward-only/backward-only 各只有 499 条、pure lateral 几乎没有，混合命令正确率也只有 `41.14%`。在另行授权前不续训、不改 reward/yaw/pure-yaw/symmetry，不运行 General 或启动 R-003/student。

### 2026-08-31 — 累计 40 个 paper-scale batch 只有单向进展，未形成同 checkpoint early capability

- **背景**：R-002N 证明正式 R-002M `model_17` 的单 update exact KL 健康且整体 reward/advantage 方向为正，但移动样本正确方向不足一半。R-002O 保持 reward、command、terrain、observation、action 和 paper-scale PPO 合同不变，从正式 checkpoint 再训练恰好 20 个 batch；诊断 checkpoint 明确排除。
- **新信息**：训练 mean reward 从 `30.25` 增至 `59.24`，policy std 从 `0.86561` 降至 `0.76109`，command delta 从起点 `0.11645` 增至最终 `0.26056`。最终 `model_36` 首次达到 forward `+0.20885 m/s` 和 linear gap `0.30930 m/s`，left yaw 达 `+0.45877 rad/s`，但 backward `-0.10044 m/s`、right yaw `-0.06984 rad/s` 仍未过线；pure-turn planar 与 pattern cosine 也未通过。方向信号继续增长，但没有同一 checkpoint 的双向控制能力。
- **证据**：唯一正式 run `2026-08-31_05-09-16_finals-r002o-paper-batch-continue20-seed42` 完成 20 updates/`9,984,000` 新 transitions，lineage 累计 40/`19,968,000`；Docker 退出码 0，66×20 个 TensorBoard scalar 与七个 checkpoint 全有限。固定 seed 12042 的八次六命令评估均安全；强制排序选出 `model_36`，但 linear/yaw 硬条件仅 `3/4`、`2/6`。完整恢复合同、逐 update 指标、命令/action/pattern 矩阵与总结位于 `artifacts/finals/s10_privileged_teacher/r002o/`。
- **影响**：`resume/training/process/command/stop=true`，`linear/yaw/early/r002o/r002=false`，分类为 `paper_scale_directional_progress_below_gate`。General 因没有单一 checkpoint 通过 early gate 而跳过；不能把 `model_18/21` 的 backward 与 `model_27/30/33/36` 的 left yaw 拼成一次通过，也不替换历史基线。
- **待验证**：累计 40 batch 后严格停止，不自动追加训练或直接改 reward/LR。下一轮只能根据 backward/right-yaw/lateral 的具体缺失，另行选择原生 symmetry、轴向 curriculum 或扩大论文命令范围；复杂地形、感知越障和 R-003/student 仍未获准。

### 2026-08-31 — 追加 6 个 paper-scale batch 未确认 late breakthrough

- **背景**：R-002O 最终 `model_36` 首次同时出现 forward `+0.20885 m/s` 与 left-yaw `+0.45877 rad/s`，但 backward `-0.10044 m/s` 和 right-yaw `-0.06984 rad/s` 仍低于能力门槛；R-002P 只允许保持原配置追加 6 个 batch，确认这一末段突破是否延续。
- **新信息**：完整恢复后 command delta 继续增至 `0.31007`，later checkpoints 的 backward 增至 `-0.24001/-0.24620 m/s`，但三个新 checkpoint 的 forward 全部回落到 `+0.06060/+0.07950/+0.06635 m/s`，right-yaw 仅 `-0.00424/-0.00637/-0.00595 rad/s`；left-yaw 又在 `+0.49786→+0.00677→+0.20745` 间大幅波动。原末段 forward/left 突破没有以同 checkpoint 双向能力延续。
- **证据**：唯一正式 run `2026-08-31_08-46-50_finals-r002p-late-breakthrough-continue6-seed42` 完成绝对 iterations `36..41`、新增 `2,995,200` transitions、lineage 累计 46/`22,963,200`，Docker 退出码 0；66×6 个 TensorBoard scalar 与 `r002p_model36/39/41` tensor 全有限。固定 seed 12042、20 s、paired physical-flat 六命令复评覆盖原 `r002o_model36` 与三个新 checkpoint，四次均安全。完整恢复、训练、矩阵和总结位于 `artifacts/finals/s10_privileged_teacher/r002p/`。
- **影响**：`resume/training/process/command/stop=true`，`late_breakthrough_progress/linear/yaw/early/r002p/r002=false`，分类为 `positive_direction_regression`。按强制排序选择 `r002p_model39` 仅用于汇报；它的 forward/backward/left/right trend 差值为 `-0.07050/+0.11001/-0.14323/-0.09363`，未拼接其他 checkpoint。General 按前置 gate 跳过，lateral、复杂地形和感知越障仍未验收，未启动 R-003/student。
- **待验证**：本 lineage 已严格停在 46 batch，不再追加原配置训练。下一轮进入左右镜像 observation/action mapping 与 rsl_rl 原生 symmetry 合同；需先验证符号、轮序、关节映射和 mirror involution，再单独授权是否训练。

### 2026-08-31 — S10 张量镜像成立，但现有 Isaac 资产不满足严格左右动力学合同

- **背景**：R-002P 的 forward/backward 与 left/right yaw 在相邻 checkpoint 间发生正负方向回归；R-002Q 在不训练、不启用 symmetry 的边界内，审计 teacher 的 `187D/187D/16D` runtime、唯一左右镜像、rsl_rl 5.0.1 API、真实成对 transition 与已有策略等变性基线。
- **新信息**：runtime observation slices 精确为 `0:3/3:6/6:9/9:12/12:28/28:44/44:60/60:177/177:181/181:185/185:187`；resolved joint IDs 为 `[0,4,8,1,5,9,2,6,10,3,7,11,12,13,14,15]`。16D mapping `[3,4,5,0,1,2,9,10,11,6,7,8,13,12,15,14]` 与 hipx 负号在 URDF axis 上成立，117 个 runtime rays 的 permutation 一一对应且 involutive；但 `hl_wheel_joint` origin `y=+0.054891 m` 对应的 `hr_wheel_joint` 为 `-0.045891 m`，存在 `9 mm` 镜像误差，现有资产不是门槛要求的精确左右 MDP 对称。左右镜像保持 `vx`、反转 `vy/wz`，不能把 forward 变成 backward。
- **证据**：CPU/CUDA policy、critic 和 action involution max error 均为 `0`；height x/y mirror error 均为 `0`，permutation SHA-256 为 `022c25211b584309f9f3ae2777f7c37b29ea92cb6dad7cd2927fd686d273fb6b`。36 对 DR0/no-noise/flat 环境覆盖 16 basis、16 seed-12042 random、zero、wheel-drive、differential 与 hipx；初始 continuous observation max `3.8147e-6` 已超过 `1e-6`，1 step RMS/max=`0.014002/0.241582`，10 steps=`0.244006/5.218692`，binary contact 亦出现不一致。rsl-rl-lib `5.0.1` 的 PPO SHA-256 为 `a2d35e7ad7b884c80b7434e7d2ce785a6da1e18d93c96f1179fbd3a208669f8c`，原生 augmentation/mirror loss/API callable 合同通过。seed 12042、六命令、每模型 18,432 个 flat runtime samples 的 `model_36/model_39` 16D 等变性 RMS 为 `0.153355/0.153324`，mean cosine 为 `0.710507/0.757448`；完整证据位于 `artifacts/finals/s10_privileged_teacher/r002q/`。
- **影响**：`runtime_layout/observation_mapping/action_mapping/height_scan/involution/native_API/baseline/scope=true`，`joint_axis/isaac_transition/r002q/r002=false`，失败分类为 `joint_axis_mapping_failure`。mapping 函数保留为已验证的张量/API 实现，但没有写入 teacher `algorithm.symmetry_cfg`，不能据此执行 augmentation 或 mirror-loss training；已有策略不等变只作为 pre-training baseline，不是 mapping 失败原因。198 个历史 checkpoint/artifact/ONNX 文件的 aggregate SHA-256 前后同为 `177c6cb69d0024d9fcc9652cd57791fdfd8dfd727606ec026a3f2325ebdbea84`。
- **待验证**：需另行决定是否修正并重新转换 S10 URDF/USD，或重新定义可接受的近似对称合同；任何方案都必须重新跑固定 transition 门槛。只有 `r002q_contract_pass=true` 后，下一训练步骤才可另行授权 symmetry smoke/training；当前不运行 General、student/R-003、DAgger、GRU、HLC、MuJoCo 或 U-009/U-010。

### 2026-08-31 — 官方资产内生非对称，model_796 actor 可无损嵌入 fresh teacher

- **背景**：R-002Q 已证明 observation/action tensor mapping、hipx 关节坐标负号、117-ray permutation 和 rsl_rl 5.0.1 原生 symmetry API 正确，但把官方 S10 动力学不对称误分类为 mapping failure。R-002R 不训练、不启用 symmetry，只复核资产来源并验证 model_796 actor-only warm-start。
- **新信息**：本地 URDF 与比赛 SDK 原始 URDF 的 SHA-256 均为 `E7CC2BA72B5287088653733D805094497F974FBA8D44BD58DC22FFBCF426DF30`。base COM y=`+0.057317 m`，base inertia 的 `ixy=-0.000178`、`iyz=-0.000650` 均非零；`hl_wheel_joint/hr_wheel_joint` y=`+0.054891/-0.045891 m`，后左轮额外 `9 mm`；四个 hipx link 的 mass、COM 和 inertia 也不完全相等。训练运行时实际加载预转换 `S10.usd`。这些差异来自官方资产，强制归零 COM、移动轮 origin 或平均左右惯性只会让训练模型偏离真机，降低 sim-to-real 可信度。
- **新信息**：model_796 的完整 174D observation 恰好对应 teacher 的 `3:177`。第一层只执行 `target_weight[:,3:177]=source_weight[:,0:174]`，并把 base linear velocity `0:3` 与 contact/force/friction `177:187` 共 13 列清零；因此初态严格保留既有 actor 函数，同时给下一轮训练留下可学习的 privileged 列。CUDA 上 174/187 宽 GEMM 会因 reduction path 产生超门槛舍入差，固定首层按 `3:177`、`0:3`、`177:187` 分块计算后，共享路径与源 actor 使用同一 reduction，且所有 187 个 Parameter 仍属于原 fresh optimizer。
- **证据**：源 `model_796.pt` 为 `6,157,611` bytes、SHA-256 `0E0306…B6C`、iteration 796，9 个 actor tensor 为 `174→512→256→128→16` 加 `distribution.log_std_param`。fresh teacher runner 的 critic 在迁移前后 bitwise 不变、optimizer state entry 为 0、iteration 为 0、`symmetry_cfg=null`；teacher 继承的 `joint_mirror` reward 已关闭。CPU/CUDA 各 4096 个 seed-12042 observation 的 mean RMS/max、std max 与改变新增 13D 后 action max 均为 0。
- **证据**：本轮真实 Isaac physical-flat 同轨迹逐 step 计算 model_796 与 warm-start teacher mean，1000 steps 的 action trace RMS/max 与 final velocity pair L2 均为 0，fall/illegal/NaN 为 0。绝对能力复用受保护的 R-002G 同 seed、20 s model_796 artifact：stop `[0.08535,0.00087,0.07146]`、forward vx `+0.36716`、backward vx `-0.34604`、turn-left/right wz `+0.43499/-0.31707`；精确 action 等价使 teacher 归纳继承该轨迹。另一次新进程 replay 的绝对速度对 env batch/layout 敏感，原值完整保留在 `physical_flat_retention.json` 的 non-gate diagnostic，未伪装成独立能力复现。
- **影响**：actor-only warm-start 只复制 actor MLP 与 log std；resume 会同时恢复旧 critic、optimizer、iteration 和训练状态，两者不能混用。通过全部 gate 后保存未训练候选 `2026-08-31_14-09-57_finals-r002r-model796-actor-warmstart-seed42/model_0_actor_warmstart.pt`（`2,100,000` bytes，SHA-256 `08749D…2B17`），其中 fresh critic、empty optimizer、`iter=0`、`infos=None`；它不替换 model_796，也不是 teacher 晋升。
- **待验证**：`r002r_pass=true` 但 `r002_pass=false`；symmetry training 分支关闭，R-002Q 历史 artifacts 不重写。下一轮只有另行授权后才可讨论 R-002S 一个 paper-scale batch 的 warm-start smoke；本轮没有 PPO update、训练 transition、General、R-001、R-002P 续训、R-003/student、MuJoCo/U-009/U-010 或云服务器连接。

### 2026-08-31 — model_796 warm-start 经一次论文 batch 后保持控制且新增列梯度连通

- **背景**：R-002R 只证明 174D actor 可无损嵌入 fresh 187D teacher，没有执行 PPO。历史 R-002G 物理结果来自不同进程、seed/layout 和当时的 evaluator；即使 actor 初态函数等价，也不能替代本轮正式训练前的 fresh-process 初始化与物理能力测量，因此 R-002S 先用和 paired post-eval 相同的 seed 42、DR0、no-noise、physical-flat、零 base/joint 扰动和 20 s 六命令独立建立基线。
- **新信息**：fresh 基线 stop planar/`|wz|=0.12637/0.01544`，forward/backward vx=`+0.73797/-0.34847`，turn-left/right wz=`+0.49411/-0.10701`，全部安全。一次 update 后对应为 `0.10355/0.01226`、`+0.71147/-0.38279`、`+0.50368/-0.11547`；forward/backward/left/right retention ratio=`0.9641/1.0985/1.0194/1.0791`，initial mean command-action delta `1.01142→1.01089`（ratio `0.99947`），六命令仍无 fall/illegal/NaN。选择 paired retention 而不是要求复现历史绝对速度，可同时控制当前进程初态/terrain/seed 与硬件数值差异，并直接回答同一 update 是否遗忘 inherited command control；结果不支持 catastrophic forgetting。
- **新信息**：`S10TeacherFirstLinear` 是正式训练路径的一部分，不只是审计辅助。普通 checkpoint load 只能恢复 tensor，不会恢复 Python layer class；迁移函数原地切换第一层 class，令共享 `3:177` 保持 model_796 的 174D reduction 路径，同时让 `0:3` 和 `177:187` 仍是同一 fresh optimizer 管理的可训练 Parameter。正式 pre checkpoint 的共享列、后续层、bias/std 与 source bitwise equal，新增列精确为零，actor tensor 与 R-002R reference 完全一致，critic fresh、optimizer state 0、iteration 0、未 resume。
- **证据**：唯一 run `2026-08-31_15-41-52_finals-r002s-warmstart-paper-batch-smoke-seed42` 完成 `256×1950=499,200` transitions、4 epochs、20 minibatches、1 update，Docker 退出码 0；rollout/update/learn wall=`228.739/2.375/250.270 s`，峰值显存 `6706/8188 MiB`。mean reward/episode length=`86.023/498.93`，value/surrogate/entropy loss=`7.51660/0.013265/-2.50856`，LR=`5.0625e-5`，policy std mean `0.206895→0.206892`；65 个 TensorBoard scalar、pre/post checkpoint 与 optimizer tensor 全有限。pre `model_0_actor_warmstart.pt` SHA-256=`3AFE58…FFFF`、optimizer entries 0；post `model_0.pt` SHA-256=`92E685…EA14`、entries 17。rsl_rl 把首次完成的 update 编号为 iteration 0，故通过 optimizer/actor 内容与单个 TensorBoard step 区分 pre/post，而不凭文件名或 iteration 猜测。
- **证据**：第一层 base linear velocity `0:3` 的 pre/post/update L2=`0/0.009403/0.009403`，privileged `177:187` 为 `0/0.012086/0.012086`，共享 `3:177` update L2=`0.039856`，全部 finite。新增两组非零只证明新增 observation 已进入梯度路径，不证明 teacher 已学会利用接触、摩擦或感知完成复杂地形；完整 JSON 位于 `artifacts/finals/s10_privileged_teacher/r002s/`。paired evaluator 首次尝试因 `env.step()` 的 `inference_mode` 污染 Isaac 内部 tensor，在 post reset 前退出且没有产生 paired artifact；改为 `no_grad` 后同一不可变 checkpoint 对在第二个 fresh evaluator 中完成，root/joint 初态 max delta 全为 0，未重跑 PPO。
- **影响**：`source_integrity/preflight/warmstart/paper_batch/training/process/checkpoint_reload/new_observation/post_absolute/paired_retention/r002s=true`，分类 `warmstart_one_batch_healthy`；204 个受保护历史文件前后 aggregate SHA-256 同为 `09EB6C…EEFF`。本轮只排除了“一次 update 立即灾难性遗忘”和“新增列没有梯度”两类失败，不构成 R-002 能力验收或 checkpoint 晋升。
- **待验证**：`r002_pass=false`，不运行 General、R-001、student/GRU/DAgger/HLC、MuJoCo、U-009/U-010，也不自动追加第二个 batch。只有另行授权后才可讨论 3 个相同论文 batch 的短续训；届时仍需能力而非单纯权重非零的证据。

### 2026-09-01 — 三轮 warm-start 已产生可测 actor input dependence，但未通过 R-002T

- **为什么独立训练**：R-002T 要回答的是固定 model_796 actor 嵌入 fresh 187D teacher 后，三个论文 batch 本身会发生什么；从 R-002S resume 会恢复已更新 actor、critic、optimizer 和 iteration，把问题变成累计第 2–4 个 update。为仅做三个 batch 新增一种“只恢复 actor、再重置其余状态”的 resume 语义既重复现有 warm-start，也扩大恢复面，所以直接复用 `--s10_teacher_actor_checkpoint` 从 source 独立建 fresh runner，lineage 明确不是 R-002S 累计 4 updates。
- **权重非零不等于输入依赖**：final 第一层 base-linear/privileged 更新 L2=`0.027308/0.032775` 只说明梯度走到了新列。把同一批真实 observation 的 `0:3`、`177:187` 置零或循环错配后，final action RMS 分别达到 `0.001023/0.003035`，contact/force/friction 子块也分别为 `0.001055/0.002489/0.000851`；这才证明 deterministic actor 输出已依赖这些输入。initial 所有对应 effect 精确为 0，排除了 evaluator 自身差异。
- **为什么必须共享真实 observation**：1500 条样本全部来自 initial warm-start actor 驱动的 Isaac `env.step`，并同时交给 initial、update-1、final 三个 actor；这样 actor 与反事实之间只改变被消融的 observation block，不混入各策略造成的轨迹、接触或摩擦分布差异。数据实际覆盖 stop/forward/backward/lateral/双向 turn，base velocity、binary contact、contact force 均变化，并用现有 slippery patch 让 friction 出现 normal/slippery 两种 row。
- **因果结论的边界**：该消融证明的是给定 observation batch 上的 `actor_input_dependence`，不证明 actor 对输入使用正确，更不证明已经学会防滑、越障或复杂地形控制。R-002 仍必须通过独立能力与 held-out 验收，不能用权重或 action sensitivity 代替。
- **三个 updates 的遗忘与运行失败**：final 的 forward/backward/left/right retention 为 `95.46%/121.72%/97.85%/75.80%`，command-action delta retention 为 `99.93%`，且 final 绝对控制和安全门槛全过；但 stop planar 从 `0.11746` 增至 `0.18154 m/s`，超过相对上限 `+0.05`，所以合同上已经出现短期 stop regression。另有训练后 JSON 聚合的 step 选择 bug 使唯一正式 Docker 命令在三轮训练完成后退出 1；修复后只从不可变 checkpoint/TensorBoard 复算，没有违规重跑。故 `process_exit_clean=false`、`paired_retention=false`、`r002t/r002=false`，优先分类 `three_batch_training_failure`，不晋升 checkpoint、不追加训练。

### 2026-09-01 — fresh-process 复核排除 R-002T 单 trace stop regression

- **PPO 完成与后处理失败必须分开**：R-002T 的 3 个 PPO update、最终 checkpoint 与 TensorBoard 已完成，但同一正式命令随后在 JSON 聚合中因 optional tag 的额外 step/`None` 失败，所以训练事实成立而 `process_exit_clean=false` 也必须保持。修复只允许以 `Train/mean_reward` 定义 required steps，对 reward/loss/LR/std/timing 缺失 fail-fast，optional 缺失保留 `null`；不可变离线重建退出 0 不可追溯改写正式训练进程状态。
- **同 checkpoint 必须 fresh-process 隔离**：R-002S、R-002T 对同一 update-1 得到 stop planar `0.10355/0.17115 m/s`。两者都在同一进程的 earlier rollout 后才加载 update-1；R-002T 还先跑了 250-step observation collection。R-002U 的 update-1/seed-42 两个独立进程均为 `0.142813 m/s`，六命令方向、safety 和规定速度差全部精确一致，说明策略 tensor 本身可重复，历史两条结果混入了 evaluator 执行历史/顺序条件。
- **root/joint 相同不足以证明 reset 相同**：旧 paired evaluator 只比较 root/joint，并在后续 actor 前写回这些 tensor；这不能证明 187D observation 相同，因为其中还含 previous action、height scan、binary contact、contact force 和 friction。本轮在首个 action 前保存完整 root pose/velocity、16D joint state、command、action-manager current/previous、187D actor observation、height、contact/force、friction 与 episode/reset/termination buffers；同 seed 的 initial/update-1/final 全部 max delta 为 0，action history 全零，才允许 checkpoint 间比较。
- **contact/action history 会直接影响 privileged actor**：R-002T 已证明 final 对 contact/force/friction block 有非零 action effect；observation 又显式包含 16D previous action。因此仅恢复物理 root/joint 而不证明 sensor/history 一致，会把输入差异误记为 checkpoint 差异。不要手工清空未知 Isaac buffer；一个 checkpoint 一个 fresh process 是更小且可审计的隔离合同。
- **stop regression 结论**：10 个 evaluator 全退出 0，三保护 checkpoint 前后 SHA 不变，初态与 repeatability 前置 gate 全过。initial/update-1/final stop planar 在三个 seed 均为 `0.12637/0.14281/0.12258 m/s`；final-initial 均为 `-0.003786 m/s`，故 `stop_regression_confirmed=false`、`stop_retention_multiseed_pass=true`，分类 `single_trace_stop_regression_not_reproduced`。final 绝对平地控制通过，但 backward retention 仅 `62.31%`，且 lateral/复杂地形/感知越障未验收，所以不晋升 teacher、不自动训练，`r002=false`。

### 2026-09-01 — action sensitivity 已出现，但三 updates 尚未形成平台或湿滑任务收益

- **action sensitivity 与 task benefit 必须分开**：final 在同一批真实 slippery/correct observation 上把 friction、contact state、contact force 置换/置零后，deterministic action RMS 分别为 `3.53e-4/6.98e-4/2.15e-3`，privileged 全零为 `2.43e-3`；initial friction replacement 精确为 0。前者证明 actor 已依赖新增列，不能证明依赖方向正确或足以改善闭环任务。最初把 correct action 从 20/60-row actor batch、反事实从 10-row batch取得，会因后续 CUDA GEMM batch shape 留下约 `4e-7` 假 effect；因果比较必须让 correct/changed 使用相同 batch shape，physical paired divergence 则必须使用同步大 batch 中的 correct row，两者不可混用。
- **physical observation ablation 必须保持物理不变**：friction-observation replacement、`177:187` privileged-zero、`177:181` contact-zero 与 `181:185` force-zero 的环境仍全部使用现有 slippery plane 和物理 friction `(0.5,0.4)`；只有送入 actor 的 tensor 改变。若同时把材质改回 normal，就无法区分策略读到了什么与真实接触动力学改变了什么，也无法把 action/task 差异归因给 conditioning。
- **correct friction 尚未达到实用改善 gate**：final slippery/correct 相对 friction-replaced 的 success=`8/10` 对 `6/10`、fall=`0` 对 `1`、mean final displacement 多 `0.52695 m`；但 vx error RMS 仅从 `0.363902` 降至 `0.361564`，改善约 `0.64%`，远低于合同要求的 10%。因此这些较好的辅助结果只作信息记录，不能替代 `slippery_conditioning_useful_pass=false`，也没有把 contact/force/privileged 不同 ablation 的最佳项拼接。
- **未形成 rolling→stepping→recovery**：沿用 R-001 未放宽的 0.2 s ascent、0.3 s recovery、四轮过后沿且 upright 定义，initial 与 final 的 correct-height ascent/traverse/strict exit/recovery/gait evidence 均为 `0/10`。final mean base/slowest-wheel progress 只比 initial 多 `0.00947/0.01593 m`；flat wheel-air ratio 还增加 `0.02453`，超过允许的 `+0.02`。progress 与显著 action divergence 都不能替代严格平台成功。
- **三 updates 是否值得 bounded continuation**：本轮可信完成两套矩阵且分类为 `actor_dependence_without_task_benefit`；它建立了“输入已进入 actor、任务能力尚未出现”的早期基线，但没有复现论文效果，也不支持立即晋升或自动续训。下一轮只有另行授权后，才值得讨论最小 `S10TeacherFirstLinear` resume 合同与 bounded 10-paper-batch continuation；应保留本轮 exact evaluator 作固定 gate，并预先约定若 correct observation 稳定劣于 ablation 就停止检查 reward/observation 语义。

### 2026-09-01 — 完整 resume 合同成立，但累计 10 batches 仍未转化为任务收益

- **checkpoint tensor 与 runtime class 必须分开恢复**：PyTorch state dict 能逐 tensor 恢复 actor/critic/std，却不会把普通 `nn.Linear` 变回 R-002T 计算图中的 `S10TeacherFirstLinear`。最小正确做法是在 `runner.load()` 前原地改第一层 `__class__`，并验证 weight/bias object 与 optimizer Parameter ID 不变；零 update preflight 再以 CPU/CUDA 4096 条输入证明 action bitwise equal。
- **为什么只新增 7 而不是 10**：R-002T 已完成 3 个 paper batches；R-002W 的单变量是把同一 lineage 延长到累计 10，所以只允许 7 个新 update，即 `3×499,200 + 7×499,200 = 4,992,000` transitions。重新跑 10 个会把问题改成累计 13 batches。
- **训练退出码不能被后处理绑架**：正式命令只做 env/runner、class restore、checkpoint load、7 updates、save、close 并退出 0。TensorBoard、GPU、checkpoint 与 JSON 在退出后离线聚合；一次离线字段键错误只令后处理退出 1，修正后重算，不改变正式 Docker exit code。
- **累计 10 batches 的结论**：三个新 checkpoint 均保留 flat 控制；固定排序选中的 `model_6` 仍只有 action dependence。平台 correct 的 ascent/exit/recovery 为 `0/10`；湿滑 correct 虽为 `8/10`、replaced 为 `7/10`，但 vx RMS 反而是 `0.349859` 对 `0.343044`，不满足 10% 改善，因此没有 platform 或 slippery task benefit。
- **为什么不能继续靠训练量解决**：3→10 batches 已是预先 bounded 的单变量检验，结果只保持/增强输入敏感度，没有出现严格任务行为。继续追加会重复同一失败机制且失去停止规则；该低 std（约 0.207）warm-start lineage 冻结，下一轮只能另行设计 exploration std、terrain/reward learning signal 或 curriculum 的单变量实验。

### 2026-09-01 — 提高 warm-start 初始探索会迅速放大 action dependence，但三 batch 内没有任务进展

- **单变量因果合同**：model_796 deterministic actor、fresh critic/optimizer、terrain、reward、curriculum、command、PPO、DR0、网络与 evaluator gate 全部保持不变，只让 warm-start 不复制 source log-std，使 teacher 配置的 std 精确保留为 `1.0`；低探索对照为 `0.206895`。相同 mean 与随机噪声下 sampled residual RMS 提升 `4.8329×`，所以后续差异可归因于初始 exploration scale，而不是 actor mean 或恢复状态。
- **action dependence 不是 early progress**：候选在平台 flat-height/misaligned/privileged-zero/base-linear-zero 的 paired action RMS 已达 `0.758/0.745/0.733/0.893`，湿滑 friction/contact/force shared-observation effect 也达 `0.00182/0.00738/0.00680`；这比低探索 R-002V 明显大，但 correct 平台 ascent/strict-exit/recovery 仍全为 `0/10`，slowest-wheel progress 还下降 `0.04616 m`。更强输入敏感度不能写成越障进展。
- **early progress 不是 task benefit**：候选 slippery correct 相对 friction-replaced success 为 `4/10` 对 `2/10`，但固定 progress 门槛要求 advantage 至少 `3/10`，实际只有 `2/10`；vx RMS 只从 `0.375525` 降到 `0.374161`（约 `0.36%`），远低于 strict useful gate 的 10%。因此 `exploration_progress_pass=false` 与 `slippery_conditioning_useful_pass=false` 同时成立，不能以 success 辅助差异替代严格收益。
- **训练与能力必须分开**：唯一三 batch run 干净退出，reward `24.29→26.28→31.38`、policy std `0.9924→0.9836→0.9745`，但 update 1/3 因 backward retention 低于 70% 被 flat gate 排除；只有 update 2 可进入完整矩阵。训练数值健康不代表任务学习信号有效。
- **影响**：主分类为 `high_exploration_without_task_benefit`。高探索已排除“source std 太低导致三 batch 内完全没有动作变化”这一狭义解释，却没有产生平台或湿滑 early progress；不值得直接把该 lineage 延长到 10 batches。下一步只应另行审计 terrain/reward learning signal，并继续严格区分 action dependence、early progress 与 task benefit。

### 2026-09-01 — R-002Y 在首个 transition 前暴露 instrumentation/runtime 字段错配

- **背景**：R-002X 的 action dependence 与任务收益失败无法回答训练中是否真正遇到障碍，因此授权一次 disposable paper-scale terrain/reward audit。
- **新信息**：配置比例不等于有效 obstacle encounter 比例；只有 rollout 中真实 terrain tensor、命令、preview、edge encounter 与 episode 事件能给出 exposure。action std 也不等于障碍附近的有效探索，必须观察 preview 后是否抵达前沿并形成碰撞、抬轮或 ascent。
- **新信息**：immediate reward、return、advantage 和 curriculum success 是四个不同信号。即时项只描述当前 transition，return 包含后续轨迹，advantage 相对 critic baseline，`distance>4 m` curriculum success 还可能与严格跨越语义不同，任何一个都不能替代另外三个。
- **证据**：唯一正式 R-002Y 尝试正确完整恢复固定 `model_1.pt`，但 audit 在首个 actor call 因 `RayCasterData.ray_starts_w` 不存在而退出；没有执行首个 `env.step`，所以 transitions、encounter、reward gap 与 curriculum confusion matrix 均不可用。证据位于 `artifacts/finals/s10_privileged_teacher/r002y/`。
- **影响**：正式 diagnostic run 不因 instrumentation bug 自动重跑；分类必须是 `terrain_reward_audit_contract_failure`。runtime height-preview recorder 改为使用已解析 observation height slice，未来若另行授权新的 audit ID，需先用非正式 runtime smoke 验证 recorder 字段，再消耗唯一正式尝试。
- **待验证**：R-002Y 本身已严格停止。只有新的明确授权才能重新取得 499,200-transition terrain/reward signal；本轮不得依据空样本修改 reward、terrain、command 或 curriculum。

### 2026-09-01 — 純函數通過不能替代 Isaac runtime hook smoke

- **背景**：R-002Y 的純函數與 resume/runtime 回歸通過，但正式 instrumentation 仍在首個 transition 前讀取不存在的 `RayCasterData.ray_starts_w`。
- **新信息**：recorder hook 必須用 fresh Isaac process 實際走過 `alg.act → pre → env.step → reward.compute → post → finish` 才能驗證 API、時序、row 對齊與 `pending` 狀態；直接呼叫純函數或 `_capture_pre` 都不能覆蓋這個合同。
- **證據**：R-002Z 唯一 20-env/1-step smoke 的 18 個 runtime checks 全部通過，raw reward 與 19 個 weighted term sum 最大誤差為 `2.97e-8`，storage step 保持 0，沒有 checkpoint 或 TensorBoard；證據為 `artifacts/finals/s10_privileged_teacher/r002z/runtime_smoke.json`。
- **影響**：R-002Y 應永久解讀為 instrumentation contract failure，不是 RL 方法失敗。learning-signal audit 的 height preview 應由 runtime ObservationManager 證明後讀 actor observation `60:177`；它是 actor 看見的相對高度，不是 ray world origin，也不應依賴未驗證的 RayCasterData 私有/版本字段。
- **待驗證**：R-002Z 的 terrain、curb、reward、curriculum 與 slippery 科學結論只能來自非空 Phase-B rollout。本輪因 SHA-256 gate 無法在「禁止重新計算 SHA-256」的專案約束下驗證，正式 run 未啟動，不能從 smoke 推斷 learning-signal 根因。

### 2026-09-01 — R-002Z 非空 rollout 區分了前進信號、抬輪信號與 curriculum 語義

- **背景**：使用者在 smoke 通過後另行明確授權直接執行唯一 Phase B；這項後續授權取代的只有 R-002Z 先前「未啟動正式 run」的暫停狀態，不改寫 R-002Y 的永久 instrumentation-failure 結論。
- **新信息**：terrain 配置比例確實轉化為 rollout exposure，curb 的 distribution、toward-command、edge encounter 與 lift-exploration coverage 均足夠，因此不能再把本次診斷歸因為空樣本或單純 underexposure。actor height preview 由 ObservationManager runtime 證明為 187D observation 的 `height_scan[60:177]→13×9`，代表 actor-visible relative height，不是 ray world origin。
- **證據**：499,200 transitions 中，curb 的 progress 相對 stall 在 immediate reward、return、advantage 都為正 gap；相反，lift 相對 no-lift 三者均為負 gap。這使固定優先序選出 `curb_reward_advantage_misaligned`，而不是 exposure、command 或 encounter failure。reward-manager raw、weighted terms 與 timeout-bootstrapped storage reward 的兩段重建都在既有 tolerance 內，排除了 timeout bootstrap 被誤算成 reward term。
- **新信息**：official curriculum success 與 strict traverse 並不等價；150 個 curb completed episodes 只有 4 個 official success 且都不是 strict traverse，另有 1 個 strict traverse 被 official 判失敗。這是獨立的 curriculum semantic misalignment 證據，但按預先鎖定的分類優先序，不能覆蓋更早出現的 lift reward/advantage misalignment。
- **影響**：slippery matched signal 同時呈現 exposure、正確 friction observation 與 reward/return/advantage 正向排序，PPO KL/LR 也穩定且可重建；因此不應把整體問題泛化成 recorder、PPO 或所有 terrain signal 都失效。下一步若另行授權，只能把一個 task-reward variable 當作單變量討論，不能在本輪修改 reward、curriculum 或追加 capability training。
- **待驗證**：本輪 checkpoint 僅供診斷且禁止 evaluate/promote/resume；R-002 仍為 false。任何 reward 單變量方案都必須在新任務中預先鎖定，不能回頭改寫這次 audit thresholds 或分類。

## 追加模板

```markdown
### YYYY-MM-DD — 标题

- **背景**：为什么会调查或遇到这个问题。
- **新信息**：本次开发实际得知了什么。
- **证据**：日志、实验、代码位置、文档或可重复命令。
- **影响**：它改变了哪些设计、训练、评估或部署决定。
- **待验证**：仍需什么实验才能确认边界。
```
### 2026-09-01 — R-002AA dense lift signal 能翻正 credit，但未保住固定 flat retention

- **定位**：這是 S10/比賽 adaptation，不是論文原始 LLC reward。論文原始 LLC 仍是 velocity/yaw tracking 加 regularization，並以 MC terrain filtering 控制可學難度；本輪只測試額外 dense task signal 是否能抵消 S10 前軸 lift 的 tracking penalty。
- **因果結果**：在 terrain/command/curriculum/std/PPO/network/termination 等均不變時，新增 term 對 lift/no-lift 提供 `+0.012465` contribution gap，足以把 final raw/return/advantage 從 R-002Z 的負方向翻成 `+0.002216/+0.081470/+0.110940`。這證明額外 dense signal 能改寫本 batch 的 credit assignment，但不等於平台能力形成。
- **行為結果**：candidate correct platform ascent 仍為 0，slowest-wheel progress 反而比 model_1/model_2 低 `0.017594/0.018878 m`；更早因相對 model_1 的 turn-right 70% retention 失敗而觸發 flat regression 停止。即使 slippery retention 通過，也不能覆蓋固定分類優先序。
- **後續邊界**：本 candidate 應棄用，且不值得累積到 3 reward batches。若另輪重新討論，應回到論文式 MC terrain curriculum/filtering，而不是本輪自動提高 reward weight、追加 batch 或同時改 curriculum。

### 2026-09-01 — R-002AB MC score 在低探索 teacher 下沒有產生可行帶

- **語義差異**：論文式 MC 是 moving transition 上的相對速度跟蹤事件 `||v_body_xy-command_xy|| < 0.20||command_xy||` 的 parameter-level 比例；現行 curriculum 的 `distance_from_origin>4m` 是 completed episode 位移判定，strict traverse 又要求保持 upright 且所有輪越過實測 curb 後緣。三者不可互換：本輪 curb 87 episodes 中 distance success=10、strict=2，只有 2 個重疊。
- **threshold provenance**：`t_l=0.20/t_h=0.80` 是既有 S10 curriculum adaptation，固定記為 `existing_s10_curriculum_adaptation_not_paper_value`，不是論文公開值；本輪沒有依結果搜索、放寬或調整 threshold。
- **探索尺度影響**：source checkpoint 的 stochastic std mean=`0.206861`，在這個低探索訓練時分布下，20 個樣本充足 level-0 parameters 的 MC score 只落在 `0.050305–0.135338`，全部是 hard。MC band 是 policy distribution 與 terrain parameter 的聯合結果；用 deterministic mean 或改 std 都會直接改變可行帶，不能視為同一診斷。
- **parameter-level 優先**：七類 aggregate score 僅為診斷（本輪 `0.055824–0.099954`），不能替代 `(terrain_type, terrain_level)` selection。完整 200 cells 中 20 個 adequate、180 個 insufficient；即使 category exposure 與 curb funnel coverage 都充足，也沒有任何 feasible parameter，故分類只能是 `mc_band_empty`，不能由類別平均宣稱存在可學 terrain。
- **影響**：`r002ab_diagnostic_pass=true` 只表示 source/resume/zero-update/rollout/matrix/process 證據可信；`mc_training_ready_pass=false` 表示尚無資格討論一個 MC curriculum batch。本輪沒有 PPO update、checkpoint、curriculum/reward 修改或後續能力測試。

### 2026-09-01 — MC band 空值是二維 command tracking 的重疊失敗，不是單一 axis 或 burn-in 假象

- **MC filtering failure 與 policy failure 要分層**：R-002AB 的 `mc_band_empty` 是 terrain parameter filtering 結果；R-002AC 則在同一 stochastic runtime rollout 內把 MC transition 按 command axis、速度與 episode age 分解，說明空 band 背後的 policy 二維速度跟蹤失敗。後者解釋前者，但不能把某個 aggregate partition 超過 `0.20` 當成 terrain parameter feasible。
- **lateral、longitudinal、低速原因可同時成立**：near-longitudinal 對 lateral-dominant 的 MC=`0.142271/0.015139`、y_ok=`0.566024/0.066561`，lateral 差異很強；但 near 本身仍低於 `0.20`，backward-clean 更只有 `0.102261`，所以 longitudinal 也失敗。最高/最低速度 bin MC=`0.118461/0.032027`，低命令速度的 normalized x/y error=`0.601914/0.701356`，又獨立支持相對誤差瓶頸。三者重疊時只能分類 `multi_axis_velocity_tracking_failure`，不能自動挑一個 reward、command、std 或 curriculum 變量。
- **initial transient 不是主要解釋**：前 25 steps MC=`0.031157` 的確較差，但移除後 overall 只從 `0.082058` 到 `0.084864`，差值 `0.002805` 遠低於固定 `0.05` gate。大量後續 transition 仍失敗，不能用 step alignment 或 episode burn-in 消解 tracking 根因。
- **parameter 樣本充分性不能由 aggregate 補足**：curb 14–16 aggregate near-longitudinal 有 `5,002` 條，score=`0.091363`；分 cell 後只有 type 16 達 2,000 條且 score=`0.096916`，types 14/15 仍 insufficient。因此 aggregate 只能描述 curb 群體，不能讓三個 cell 各自通過或改寫 MC band。
- **deterministic 六命令 gate 不可替代 stochastic MC**：六命令 evaluator 檢查固定 deterministic mean-action 情境；本輪 MC 使用 checkpoint stochastic training-distribution rollout、二維隨機 command 與逐 transition post-step body-frame velocity。兩者的 sampling、command coverage 與統計單位不同，不能以 deterministic gate 推斷 MC score，也不能用 MC aggregate 反向替代六命令控制驗收。
- **影響**：輸入、anchors、partition、finite、terrain matrix 與 adequacy report 全部可信，但三個 bottleneck gates 同時為 true，故 `single_training_variable_ready_pass=false`、`r002=false`。下一輪若要選訓練變量，必須另行授權並設計能區分重疊原因的單變量合同；本輪不作方案選擇。

### 2026-09-01 — deterministic intervention 必須先驗證實際 distribution API

- **背景**：R-002AD 要保留 `alg.act(obs)` 的 stochastic sampling/value/RNG 路徑，但把同一 observation 的 `actor.mlp(obs)` mean 傳給物理，以區分 sampled noise 與 mean-policy failure。
- **新信息**：目前 RSL-RL actor 是 `MLPModel`；可持久化探索參數為 `actor.distribution.log_std_param`，不是 `actor.std`。checkpoint state key 已證實為 `distribution.log_std_param`。std 不變合同應比較 log-std Parameter 與其 `exp()`，不能假設舊版 convenience property 存在。
- **證據**：唯一 20-env smoke 在第一個 actor/env step 前觸發 `AttributeError` 並退出 1；runtime class/resume、source hash、baseline hash 與 anchors 已通過，但 executed action、actor/critic/optimizer 前後與 clean exit 沒有形成完整 runtime 證據。修正後純合約測試 3 項通過，不能替代已消耗的 smoke。
- **影響**：停止邊界優先於完成數據表；禁止用第二次 smoke 或正式 rollout 補救，也不能從 0 transition 推斷 sampled noise 或 deterministic mean 能力。failure artifacts 保留 baseline anchors，deterministic/distribution/terrain/curb 欄位標為 unavailable。
- **待驗證**：只有新的明確實驗授權才能重新取得 runtime smoke 與 full-distribution deterministic MC。該 MC 是 matched-distribution A/B，不是 exact paired trajectory；固定六命令 deterministic gate 仍不能替代它。

### 2026-09-02 — runner observation 容器不等於 actor policy tensor

- **背景**：R-002AD retry-1 在修正 log-std API 後，獲准重新驗證 stochastic-sample/deterministic-mean intervention。
- **新信息**：当前 RSL-RL `alg.act` 接受带 policy/critic groups 的 `TensorDict`，但 `actor.mlp` 只接受 resolved 187D actor tensor。`alg.act` 后用于同一 actor observation 的权威来源是 `alg.transition.observations["policy"]`，也是既有 recorder 保存 sampled action、value 并计算 mean 时使用的 tensor。
- **證據**：retry-1 的第一個 stochastic sample 已生成，随后 `S10TeacherFirstLinear.forward → F.linear` 收到 `tensordict.TensorDict` 并抛出 multiple-dispatch `TypeError`；失败发生在 mean 完成与首个 `env.step` 前，physics transitions=0。
- **影響**：executed-action contract 的纯测试必须模拟 grouped observation 与 transition policy extraction；只用裸 tensor 会漏掉真实 runner API 边界。静态修正已完成，但不能以此回填 retry-1 runtime smoke。
- **待驗證**：本轮停止。若未来另有新授权，必须先证明 `alg.act(grouped_obs) → transition.observations["policy"] → actor.mlp(policy_obs) → env.step(mean)` 完整 1-step 路径，再讨论 full-distribution deterministic MC。

### 2026-09-02 — deterministic physics 会改变 reset 混合，分布 gate 必须先于因果解释

- **背景**：R-002AD retry-2 首次完整执行 stochastic-sample/deterministic-mean intervention；每步 sample/value/RNG 路径保留，只有 physics action 改为同 observation mean。
- **新信息**：即使初始 seed、terrain generator、command process 与 rollout 长度相同，deterministic physics 仍会改变 termination/reset 时刻，进而改变后续 terrain type 混合。本次 command 与 speed proportions 合同通过，但 terrain type 最大差达到 `0.013604`，超过固定 `0.01`。
- **證據**：runtime 的 executed action 与 recorder mean 在 499,200 transitions 上 bitwise 相同，sampled action 明显不同，所有 policy/optimizer/source 与 zero-update 合同通过；因此分布差不是错误执行 sampled action 或训练状态漂移。type 6/8 proportion 差分别为 `0.012840/0.013604`，构成明确 distribution mismatch。
- **影響**：raw deterministic overall 与关键 command scores 可以报告，但不能用于 `sampling_noise_primary`、`sampling_noise_contributes_but_mean_policy_insufficient` 或 `deterministic_mean_multi_axis_failure` 主分类。固定优先序必须停在 `command_terrain_distribution_mismatch`，即使四个 raw deterministic axis/speed scores 都低于 0.20。
- **待驗證**：本轮不具备单一 std schedule 资格。若另立实验，需要预先解决 terrain exposure 的匹配方式，而不能回头放宽 `0.01`、重跑挑选有利 seed，或把本次非 exact paired trajectory 当成逐轨迹配对。

### 2026-09-02 — R-002AE 離線分布標準化排除 sampled noise 共同根因

- **Terrain-type estimator**：以 stochastic level-0 eligible terrain-type 分布作權重，stochastic/deterministic score=`0.082392/0.077124`，delta=`-0.005269`，未達 `+0.05`。
- **Joint common-support estimator**：固定 `terrain_type×command_partition×speed_bin` 共 240 個候選 strata，115 個兩側 count 均至少 200；stochastic baseline-mass coverage=`0.940640`，通過 `0.90` gate。標準化 stochastic/deterministic score=`0.084119/0.069885`，delta=`-0.014234`，未達 `+0.05`。
- **Deterministic band**：20 個 level-0 terrain type 均不在 `0.20<score<0.80`，feasible type count=`0`；curb types 14–16 feasible count=`0`，band 仍為空。
- **共同根因與下一步**：兩個 estimator 都不支持 deterministic 改善，sampled noise 不是共同根因；唯一分類為 `deterministic_mean_multi_axis_failure`，不取得 std schedule 實驗資格，後續若另獲授權應轉向 policy-mean 多軸命令學習設計問題。

### 2026-09-02 — 單 batch relative reward 不足以形成 lateral tracking

- **新信息**：command-normalized xy reward 在同一 batch 內只把六個 xy command 的平均 relative-error RMS 改善 `2.513%`；lateral-left/right 的 vy 仍為錯誤方向，且絕對值只有 `0.002361/0.015947 m/s`。這個共同尺度修正沒有同時解決 longitudinal、lateral、low-speed tracking。
- **保留與回歸**：forward/backward/left-yaw/right-yaw magnitude retention 均高於 70%，兩側評估也無 fall/illegal/NaN；但 stop planar 從 `0.097552` 增至 `0.156114 m/s`，增量 `0.058562 m/s`，超過固定 `0.05` gate。
- **執行語義**：RSL 在從 iteration 6 resume 並完成一次 update後仍以 iteration 6 命名 checkpoint；以 `current_learning_iteration==7` 作 post-check 會造成假 training-completion failure。應以 transitions、TensorBoard update、actor 變化及可載入 finite checkpoint判定 update 是否完成，並把程序退出另列 gate。
- **影響**：本輪按優先序分類 `relative_reward_training_failure`；即使忽略退出 gate也會同時失敗 flat retention 與 multi-axis progress，沒有理由追加第二 batch或啟動 terrain curriculum。

### 2026-09-06 — 新云服务器的实际容量与容器存储位置

- **背景**：用户重新租用云服务器并授权部署训练环境；通过本机 SSH 别名 `paratera-rl-new` 接入。
- **新信息**：实际配置为 Ubuntu 22.04.5、10 vCPU、32GB 内存、RTX 4090 24GB、50GB 系统盘和空白的 150GB 数据盘。预装的 525.105.17 驱动来自 NVIDIA `.run` 安装器；先卸载该安装，再用 Ubuntu 软件包安装 580.173.02，重启后 GPU 正常识别。
- **存储与运行时**：新数据盘经 `lsblk`、`wipefs --no-act` 和 `fdisk -l` 确认无分区、文件系统签名后初始化为 ext4，按 UUID 挂载到 `/data`。项目为 `/data/rl_training`，原约定路径 `/home/ubuntu/rl_training` 用符号链接兼容。Docker 29.1.3 的 `data-root=/data/docker` 不会迁移 containerd 镜像存储，因此另设 `/etc/containerd/config.toml` 的 `root=/data/containerd`，两个服务均设置 `RequiresMountsFor=/data`；网络 MTU 依据实际网卡设为 1442。Compose 为 2.40.3，NVIDIA Container Toolkit 为 1.20.0。
- **证据**：服务器 `/home/ubuntu/rl-prepare-host.log`、`/data/provision/install-host.log` 和 `/data/provision/finish-host.log`；重启后驱动、Docker/containerd 服务和数据盘均正常。Ubuntu 的 containerd 包没有默认生成 `/etc/containerd/config.toml`，部署时需显式创建，不能假设文件已经存在。
- **影响**：50GB 系统盘可用于本次部署，但镜像、缓存和训练产物必须落在数据盘。32GB 内存先用于小规模环境验收，后续并行环境数另行实测。保持当前训练代码和实验参数；本次环境 smoke 不代表 teacher 能力通过。
- **待验证**：Isaac Lab 2.3.2 镜像下载与项目构建、容器 CUDA 计算、环境枚举、64 environments/2 PPO iterations，以及 checkpoint/TensorBoard 完整性。

### 2026-09-06 — 新云服务器 S10 训练环境验收通过

- **新信息**：复用仓库 Dockerfile 和 Compose，成功构建 `rl-training:isaaclab-2.3.2`。容器内为 Python 3.11.13、PyTorch 2.7.0+cu128、CUDA 12.8、RSL-RL 5.0.1；CUDA 容器 GPU 识别、PyTorch CUDA 矩阵计算和环境枚举均通过。
- **训练验收**：`General-Privileged-Teacher-Deeprobotics-S10-v0` 从零运行 64 environments、2 PPO iterations、seed 42、DR0；仅在命令行把 rollout 缩为 24 steps/env、minibatches 设为 4，用于环境 smoke。actor/critic observation 均为 187D，共完成 3072 transitions，训练进程退出码 0。最终 `model_1.pt` 的 68 个张量、TensorBoard 的 128 个标量全部有限。
- **后处理修正**：首次部署校验将全部 TensorBoard tag 的 step 都当作 PPO iteration，遇到 `Train/*/time` 的秒数步号而失败，使最初编排进程退出 1。改为用 `Loss/value` 核对 iterations 0/1，同时继续验证全部 scalar 有限；独立复核退出 0，没有重跑训练。
- **证据**：本机 `artifacts/finals/cloud_environment_20260906/` 保存摘要、日志、校验脚本和 smoke checkpoint；服务器原始日志在 `/data/provision/`。训练 run 为 `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-09-05_18-00-06_cloud-env-smoke-20260906/`，目录时间使用容器 UTC，对应北京时间 2026-09-06。
- **资产与容量边界**：已部署完整 S10 资产，以及资产模块导入时必需的 DR02 URDF；其他机器人网格未部署。首次基础镜像压缩下载约 7.8GiB，服务器下载约 2.5MB/s；本机上传较慢，因此没有同步历史训练产物。完成验收后系统盘约剩 33GB，数据盘约剩 120GB。
- **影响**：新云服务器已具备 S10 训练环境，本次只验证运行链路；未启动正式训练，不改变 R-002 的能力结论。更大的并行环境数和正式训练预算需在后续具体实验中确定。

### 2026-09-06 — 子健哥关于 specialist 与参考轨迹的交流思路

- **背景**：用户就连续楼梯、单级高台和碎石路的 specialist 训练请教子健哥，并要求整理交流内容。
- **新信息**：子健哥建议楼梯从平地 policy 接着训练，先连续等高楼梯、再不规则微调；高台通常另做策略。缓解遗忘可考虑冻结已有部分并新增模块，或全网络微调并约束偏离原策略。他强调参考步态的重要性，建议先调一版专家轨迹，并提出参考轨迹初始化、MPC 生成攀爬轨迹后由 RL 修正扭矩和落点的思路；随机化类别包括摩擦、质量、惯性、扰动及速度／转向指令分布。
- **证据**：用户在本次对话提供的聊天截图；完整整理见 [specialist 训练思路](specialist_training_ideas_zijian_20260906.md)。这是交流经验，不是本项目实验结果。
- **影响**：为后续 specialist 方案讨论提供候选方向；本次仅记录文档，当前开发顺序、训练配置和能力结论保持原状态。
- **待验证**：“参考轨迹初始化”的含义、MPC 的训练／部署分工、专家轨迹来源和质量要求，以及感知需求、随机化安排、基础能力保持效果在 S10 上的适用性；鹅卵石建模和部署指标尚未获得具体答复。

### 2026-09-06 — Specialist 近期论文与最小实验方向

- **新信息**：结合 CTBC（2025／2026）、FLORES（2025／2026）、高台约束 RL（2026-08）、APT-RL（2026-07）和 MPC-Injection（2026-06），整理出接触触发抬轮引导、高台参考动作加阶段引导、碎石与坡道共训三个候选方向。优先用现有楼梯环境和 PPO 对照验证简单抬轮引导，并在撤去引导时评估能力。
- **实现判断**：FLORES 提供依赖 HIMLoco／Isaac Gym 的环境配置与部署资料；APT-RL 的公开材料为实验数据与绘图材料；本次未找到 CTBC、MPC-Injection 和高台约束 RL 的官方训练仓库。MPC-Injection 使用离策略经验回放，不能直接接入普通 PPO rollout；MPC 扭矩也不能直接叠加到当前 S10 的关节位置／轮速 action。
- **证据**：[训练方向与论文文档](specialist_training_ideas_zijian_20260906.md) 包含论文原文、作者仓库及本项目配置链接；高台约束 RL 核验范围为出版社摘要与引言。
- **影响与待验证**：补充候选实验设计和评估方法；具体收益、参考动作可执行性及基础能力保持效果需要在 S10 上验证。本次只更新文档。

### 2026-09-06 — 四类地形训练方案与专家轨迹主线

- **新信息**：形成 [平地](training_plan_flat.md)、[楼梯](training_plan_stairs.md)、[鹅卵石](training_plan_cobblestone.md)、[高台阶](training_plan_high_step.md) 四份独立训练文档。平地以多轴跟踪和停止能力建立 base；鹅卵石先覆盖固定石面与各坡向，并按滚动接触计算滑移。
- **专家路线**：按用户要求，楼梯与高台阶明确采用完整专家轨迹，经 IK／控制器回放或离线轨迹优化验证，再用参考 reward 和专家中间状态 reset 引导 PPO。最终从正常入口、以部署观测独立评估；专家阶段和真实接触信息留在训练侧。
- **接口与复用**：四份方案默认统一为 174D 感知式 actor 与 16D 关节位置／轮速 action。现有楼梯 task 为 57D，感知式专家配置需后续接入；已有低速停滞奖励也不能直接代表阶段无进展检测。物理可达、接触和执行器可行性先于目标高度的学习结论。
- **影响**：本次创建四份方案并更新文档索引和方向总览；具体实现、训练预算与实验结果后续单独记录。
