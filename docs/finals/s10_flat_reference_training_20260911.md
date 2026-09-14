# S10 实录软参考基础步态训练

日期：2026-09-11。用户要求沿用 [平地实录软参考接入](s10_flat_reference_smoke_20260911.md) 训练基础步态，并选择本机 **500 次 PPO 更新／2 小时**上限。时间包含本轮预检、训练和评估；出现退化提前停止，不因预算剩余自动追加实验。不使用子代理或云服务器。

## 本轮配置

- 数据仍为只读挂载的 `basic_flat_match`：四条方向参考共 26 s，另一录制 8 s 留出。人工确认／`training_ready=false` 保持原样；参考只进奖励，不是动作标签或世界路径跟踪。
- 官方 `pretrained/s10/policy.onnx` 独立初始化 57D actor；60D critic、optimizer、std=0.1、iteration 0 全新。不续接 smoke 或历史平地模型。
- 复用正式 `train.py`、`Flat-57D-Deeprobotics-S10-v0` 和现有 checkpoint 暂停机制；软参考系数 0.5。GPU PhysX 2.5 ms，控制周期 20 ms，128 环境，24 步／更新，4 epoch、4 mini-batch，固定学习率 3e-5。
- 保留环境既有观测噪声和 0–2 物理子步执行器延迟。指令为 vx∈[-1,1]、vy∈[-0.5,0.5]、wz∈[-1.5,1.5]；纯零／纯 x／纯 y／纯 yaw／正向较快 x 的采样概率为 20%／20%／25%／20%／10%，余下 5% 为混合命令。较快 x 仍为 [0.5,2] m/s，5–8 s 重采样，30 s 回合内可发生运动到停车。
- 停止、负 Y、负 yaw 与混合指令继续使用任务奖励，没有镜像伪造对应实录；该实验不证明步态时序已学会。

## 评估与停止规则（训练前确定）

先复用 `play.py --s10_flat_eval` 测官方 actor，再每 50 次更新暂停同一训练循环评估。各次均 seed=12345，31 组指令×10 次，共 310 个回合；3 s 静止、10 s 指令、7 s 停车，跟踪取 5–13 s。自动 reset 后样本不计为连续成功。固定评估关闭噪声、延迟，属于名义仿真验收。

基础范围为 stop、vx=±0.25/±0.5/±1/+2、vy=±0.25/±0.5、yaw=±0.25/±0.5/±1；更高侧移、弧线、斜行仍完整报告。

1. 非有限值、基础范围内新增失败直接停止。
2. 基础范围每组停稳数比官方少超过 1/10，或碰撞数增加超过 1/10，停止。
3. 任一基础运动组目标轴 RMSE 比官方增加超过 `max(0.03, 20%×官方RMSE)`，停止；若官方 vx=2 平均达到 1.9 m/s，则候选也需 ≥1.9 m/s。
4. 通过保持门槛的候选才比较基础运动组目标轴 RMSE／目标幅值的均值；至少改善 2% 才标为本轮仿真候选。完整基础能力仍需逐组跟踪、停车和失败报告，不能只凭平均分晋升。

## 运行记录

产物根目录：`artifacts/s10_flat_reference_train_20260911`。容器为本机 `s10-flat-soft-reference`，参考目录 `/references` 只读挂载，项目挂载 `/workspace/rl_training`，没有遮住镜像自带 Isaac Lab。

- 参考加载／映射／留出隔离 CPU 检查通过；checkpoint 暂停／继续／停止检查通过。
- 本机 GPU 接入短测 8 环境×4 更新通过：actor 最大参数变化 0.000566602，前后固定初态检查通过。GPU headless 物理和 PPO 可用，Vulkan 图形初始化仍有错误，不能据此承诺录像渲染可用。
- 官方完整矩阵完成：277/310 停稳、5/310 失败、0/310 非轮碰撞；vx=2 平均 2.002426 m/s、目标轴 RMSE 0.018564。低速侧移／转向仍弱，基线 JSON 与逐时 CSV 均保留。
- 正式配置短测 128 环境×4 更新通过：`2026-09-11_06-36-46_formal_smoke/model_3.pt` 的 actor MLP 最大变化 0.001642115，参考奖励非零；新增显式 checkpoint 检查覆盖官方初始权重逐参数一致、新 optimizer、有限参数和 57D→16D。
- 正式 run 为 `logs/rsl_rl/s10_flat_reference_20260911/2026-09-11_06-38-55_basic_soft_reference`，已从官方重新开始，未续接任一短测。两次预检共 8 次更新单列并计入总 500 次上限；达到预算前的检查点即停止，不为凑数追加更新。

实际正式训练命令采用以下固定参数，外层使用 `timeout -k 10s 5700s` 限制含暂停的进程寿命，并预留收尾时间；本轮在第 50 次收到停止标记，未达到超时或迭代上限。

```text
train.py --headless --device cuda:0 --task Flat-57D-Deeprobotics-S10-v0
  --num_envs 128 --max_iterations 500 --seed 42 --run_name basic_soft_reference
  --actor_onnx pretrained/s10/policy.onnx
  --flat_reference_root /references --flat_reference_weight 0.5
  --iteration_chunk 50 --pause_dir artifacts/s10_flat_reference_train_20260911/control
  agent.experiment_name=s10_flat_reference_20260911
  agent.policy.init_noise_std=0.1 agent.algorithm.learning_rate=0.00003
  agent.algorithm.schedule=fixed agent.algorithm.num_learning_epochs=4
  agent.algorithm.num_mini_batches=4 agent.num_steps_per_env=24 agent.save_interval=50
  env.scene.sky_light.spawn.texture_file=null
  env.commands.base_velocity.ranges.lin_vel_x=[-1.0,1.0]
  env.commands.base_velocity.ranges.ang_vel_z=[-1.5,1.5]
  env.commands.base_velocity.rel_zero_vel_envs=0.2
  env.commands.base_velocity.rel_only_lin_x_envs=0.2
```

## 最终结果：50 次更新早停，未得到合格基础步态升级

第 50 次保存点为 `model_49.pt`（索引从 0 开始）。初始权重逐参数与官方一致，正式 actor MLP 最大变化 0.005866170；有限参数与实际优化器更新检查通过。训练日志收到 `Stop marker received after 50 completed iterations` 后正常结束。

| 指标 | 本轮官方基线 | 50 次更新后 |
|---|---:|---:|
| 全矩阵停稳 | 277/310 | **2/310** |
| 零命令单组停稳 | 10/10 | **0/10** |
| 零命令单组末段平均 \|vx\|（19–20 s） | 0.046983 m/s | 0.069489 m/s |
| 全矩阵失败 | 5/310 | 1/310 |
| 非轮碰撞 | 0/310 | 0/310 |
| vx=2 实际速度 | 2.002426 m/s | 1.931077 m/s |
| vx=2 目标轴 RMSE | 0.018564 m/s | 0.068957 m/s |
| vy=-0.25 目标轴 RMSE | 0.200866 m/s | 0.153231 m/s |
| vy=+0.25 目标轴 RMSE | 0.250140 m/s | 0.232204 m/s |
| yaw=-0.25 目标轴 RMSE | 0.249754 rad/s | 0.249888 rad/s |
| yaw=+0.25 目标轴 RMSE | 0.249183 rad/s | 0.248392 rad/s |

基础运动组目标轴 RMSE／目标幅值的均值从 0.439861 降至 0.407228，改善约 7.42%；但基础范围所有分组的停车均触发保持门槛，vx=2 的 RMSE 增量也超过 0.03。失败均来自扩展范围 vy=+2，不能用失败减少掩盖停车退化。完整各轴、非目标轴漂移、倾角与力矩指标保留在 JSON／CSV。

零指令的参考项本身为零，但更新后的共享 actor 出现约 0.0695 m/s 残余前后速度，超过 0.05 m/s 停稳门槛。当前证据说明这次联合 PPO 更新未保住停车，**不能单独归因于软参考**：本轮没有无软参考对照，也未进行留出录制 rollout。没有把状态相似度或更好的平均跟踪分数当成合格步态。

本轮保留官方模型；拒绝模型未覆盖 `pretrained/s10/policy.onnx`，也未用作其他方向训练起点。后续若继续，应先解决零指令漂移及运动到停车过渡，再扩长训练；本轮未追加奖励搜索或新的训练分支。

## 交付与资源

- [完整 checkpoint](../../logs/rsl_rl/s10_flat_reference_20260911/2026-09-11_06-38-55_basic_soft_reference/model_49.pt)；[未通过验收的 ONNX](../../artifacts/s10_flat_reference_train_20260911/rejected_model_0050.onnx)。均仅保留为本轮研究产物。
- [结果汇总](../../artifacts/s10_flat_reference_train_20260911/result.json)、[官方基线](../../artifacts/s10_flat_reference_train_20260911/baseline.json)、[50 次评估](../../artifacts/s10_flat_reference_train_20260911/eval_0050.json)、[逐组比较及停止原因](../../artifacts/s10_flat_reference_train_20260911/eval_0050.comparison.json)。同名 CSV 是逐时物理观测；日志保留 Vulkan 警告。
- [导出核验](../../artifacts/s10_flat_reference_train_20260911/export_check.json)：ONNX checker 通过，固定输入 [1,57]／输出 [1,16]；256 个随机输入对 PyTorch CPU 最大绝对误差 9.1553e-5，小于预设 1e-4。不是实际 rollout 动作误差，也不替代闭环验收。
- 正式训练 **50 次／153,600 条在线转移**；两次短测共 **8 次／13,056 条**。本轮合计 **58 次／166,656 条**，没有超过 500 次上限。
- 本机容器本次启动至停止为 **1004.685282 s（16.7448 min）**，包含预检、训练、暂停、评估、导出与空闲等待，低于 7200 s；这是容器墙钟时间，不是各进程并行计时相加。结束状态为 exited、OOMKilled=false，训练与评估进程均已结束。
- 可运行检查：`test_s10_flat_reference.py --checkpoint <上述明确 checkpoint>` 检查参考语义、录制隔离、官方初始化、优化器与参数更新；本轮 artifact 中 `compare.py` 和 `verify_export.py` 可重算分组结论及导出误差。

同日后续，用户追问原因并授权使用服务器。补充的有／无参考对照均出现停车退化，见[服务器诊断](s10_flat_reference_server_diagnosis_20260911.md)；本机首轮的统计与边界保持原样。
