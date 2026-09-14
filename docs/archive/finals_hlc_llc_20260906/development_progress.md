# S10 决赛开发进度

状态：当前执行文档
更新日期：2026-09-06

## 1. 记录规则

本文件只维护开发需求的状态、完成证据和执行顺序。开发过程中获得的新信息统一追加到 [`development_experience.md`](development_experience.md)。

- **已解决**：已经有代码、文档或可重复检查作为证据。
- **待解决**：尚未达到完成条件，按优先级继续开发。
- **条件触发**：目前不开发；只有前置条件成立后才进入待解决列表。
- 状态变化时更新对应条目，不用训练 reward 或“代码已写”代替验收结果。

## 2. 已解决的开发需求

| ID | 开发需求 | 结果与证据 | 完成日期 |
|---|---|---|---|
| P-001 | 初赛与决赛文档分离 | 初赛文档已归档到 [`../archive/preliminary_20260820/`](../archive/preliminary_20260820/)，决赛文档独立维护在当前目录 | 2026-08-26 |
| P-002 | 确定决赛第一版策略架构 | 先训练一个跨地形感知式 LLC；保留确定性导航、安全仲裁和 Gate16 fallback，不先做地形 policy router | 2026-08-26 |
| P-003 | 明确本机训练边界 | 已记录 GPU、驱动、Python、Docker 和磁盘现状，并确定从 64 environments 逐级容量测试 | 2026-08-26 |
| P-004 | 识别可复用接口 | 已确定复用现有 57D proprioception、117D 高度图、174D actor observation、16D action、官方 actor 热启动和 ONNX 导出路径；跨运行时一致性仍需验收 | 2026-08-26 |
| P-005 | 确定本机初始并行数 | `64/128/256/512` environments 均完成 2 iterations；512 无 OOM/device-lost，iteration 1 约 4137 steps/s，作为第一轮正式训练起点 | 2026-08-26 |
| P-006 | 分离比赛交付线与论文复现线 | 比赛线冻结 `model_796 + Gate16 fallback`；论文复现线按 `R-001 无训练诊断 → R-002A teacher contract/smoke → R-002 privileged teacher → R-003 GRU student → R-004 HLC` 推进，不再直接延长 Stage 2 | 2026-08-28 |
| U-001 | 启动本机 Docker GPU 训练环境 | Docker daemon、CUDA GPU 容器和环境枚举通过；`Step-Perceptive-Deeprobotics-S10-v0` 完成 64 environments/2 iterations smoke，日志位于 `logs/rsl_rl/deeprobotics_s10_step/2026-08-26_10-48-01/` | 2026-08-26 |
| U-012 | 部署并验收用户新租云服务器的 S10 训练环境 | SSH 别名 `paratera-rl-new`；Ubuntu 22.04.5、4090 24GB、10 vCPU/32GB、50GB 系统盘/150GB 数据盘。驱动 580.173.02、Docker/Compose/Container Toolkit 和数据盘持久化通过；Isaac Lab 2.3.2 项目镜像、CUDA 计算、环境枚举通过。64-env/2-iteration teacher smoke 完成 3072 transitions 并退出 0，68 个 checkpoint 张量和 128 个 TensorBoard 标量有限；证据见 `artifacts/finals/cloud_environment_20260906/`。未启动正式训练，不改变 R-002 状态 | 2026-09-06 |
| U-003 | 注册通用感知式训练任务 | `General-Perceptive-Deeprobotics-S10-v0` 已注册并完成 64 environments/2 iterations smoke；actor observation 174D、action 16D，无 NaN/OOM，日志位于 `logs/rsl_rl/deeprobotics_s10_general_perceptive/2026-08-26_10-51-39/` | 2026-08-26 |
| U-004 | 实现混合地形和分类型 curriculum | 20 列按 `4/4/3/3/3/2/1` 覆盖七类地形；每类按自身成功率 `>80%` 升、`<20%` 降，7 个最小测试通过，运行日志位于 `logs/rsl_rl/deeprobotics_s10_general_perceptive/2026-08-26_11-10-14/` | 2026-08-26 |
| U-005 | 建立 reward 最小闭环 | 关节/轮加速度正则降低 10 倍后不再压过速度跟踪；`model_796` 末轮跟踪贡献 `4.412+1.682`，最大同源加速度正则合计约 `-0.436`，各项均由 TensorBoard 记录 | 2026-08-26 |
| U-007 | 完成本机第一轮通用 LLC 训练 | 512 environments、Stage 0/1 共训练至 `model_796.pt`，checkpoint、TensorBoard、`params/agent.yaml`、`params/env.yaml`、ONNX 和 held-out JSON 均已产出；最终 run 为 `2026-08-26_13-27-20_finals-stage1-longer-seed42/` | 2026-08-26 |
| U-008 | 完成 Isaac 分类型 held-out 验收 | `model_796` 在 seeds `10042/10043/10044` 的 20 场景成功率为 `55%/50%/60%`；平地/转向 `12/12`、坡道 `8/9`、湿滑 `6/6`，楼梯 `1/9`、路缘 `0/9`、窄边缘 `0/3`，逐场景指标位于 `artifacts/finals/s10_general_perceptive/isaac_model796_seed*.json` | 2026-08-26 |
| R-001 | 完成论文式单策略行为诊断 | 无训练短平台评估已完成，`behavior_effect_pass=false`、`segment_task_pass=false`；`model_895` 正确图 `ascent/traverse/segment_exit/recovery=1/1/5/0`（各 10 次），且平地速度回归超限。结论是现有 direct MLP 路线能力失败，不是评估任务未完成；证据见 `artifacts/finals/s10_general_perceptive/paper_r0_summary.json` | 2026-08-28 |
| R-002A | 建立 privileged teacher 合同并完成最小 smoke | 独立 task `General-Privileged-Teacher-Deeprobotics-S10-v0` 使用无噪声 `187D/187D/16D` actor/critic/action；64 environments、DR0、seed 42 从零完成 2 PPO iterations，126 个 TensorBoard 标量均有限，joint-power/tracking 比率 `0.03265`；run 位于 `logs/rsl_rl/deeprobotics_s10_privileged_teacher/2026-08-28_05-00-40_finals-r002a-teacher-smoke-seed42/` | 2026-08-28 |
| R-002B | 完成 privileged teacher 100-iteration 早期能力门槛 | evaluator 已按运行时 ObservationManager 求得 deployable `57:174` 和 teacher `60:177`；唯一正式 run 从零完成 `512×24×100=1,228,800` transitions 并干净退出，但候选 `model_50` 三种子 general 为 `0/60`、平地/转向 `0/12`，短平台正确图 ascent/recovery 为 `0/10`，七类 mean level 全为 0。`r002b_pass=false`，按 `optimization_failure` 停止，证据见 `artifacts/finals/s10_privileged_teacher/r002b/` | 2026-08-29 |
| R-002C | 完成 privileged teacher full-command excitation 诊断 | teacher 从首步使用完整 `vx/vy/wz=[-0.5,1.5]/[-0.4,0.4]/[-1,1]`；唯一正式 run 从零完成 `512×24×50=614,400` transitions 并干净退出。候选 `model_49` 的 physical-flat mean vx/RMS 为 `0.2561/0.1702 m/s`，但 command delta、wheel action、final x 仅 `0.02473/0.04566/1.481 m`，general 为 `0/20`。`r002c_pass=false`，失败细化为 `reward_objective_failure`，证据见 `artifacts/finals/s10_privileged_teacher/r002c/` | 2026-08-30 |
| R-002D | 完成论文式线速度 reward 与对称命令的 50-iteration 诊断 | teacher 使用零命令 `2exp(-||v||²/0.5)`、非零命令 `exp(-||v-c||²/0.5)+c·v`，并令 `vx/vy/wz=[-1,1]/[-0.4,0.4]/[-1,1]`。唯一正式 run 从零完成 `614,400` transitions 并干净退出；候选 `model_49` 的 action delta/forward-backward vx gap 为 `0.04867/0.27306`，但 backward vx `0.00844`、stop planar speed `0.27751`、wheel action最高 `0.06017`，双向 gate 未通过。`r002d_pass=false`，按 `reward_conditioning_failure` 停止，证据见 `artifacts/finals/s10_privileged_teacher/r002d/` | 2026-08-30 |
| R-002E | 完成 privileged teacher 初始动作噪声单变量诊断 | 只将 PPO `init_noise_std` 从 `0.2` 改为 `1.0`；64-env/2-iteration scratch smoke 退出码 0，唯一从零正式 run 完成 `512×24×50=614,400` transitions，但 Isaac/Vulkan 关闭阶段退出码 1。候选 `model_49` 的 command delta 相对 R-002D 提升 `7.51×` 至 `0.36570`，forward/backward wheel action 提升到 `0.51020/0.47511`，backward 符号和 stop speed `0.04738 m/s` 均改善；但 forward/backward vx 仅 `0.14718/-0.10892 m/s`、gap `0.25610`，左右转仍近零。`exploration_effect_pass=true`，`process_exit_clean/bidirectional_command_pass/r002e_pass=false`，按 `early_learning_progress_only` 停止；证据见 `artifacts/finals/s10_privileged_teacher/r002e/` | 2026-08-30 |
| R-002F | 完成 R-002E 完整 resume 的 100-iteration 收敛验证 | 从 R-002E `model_49.pt` 完整恢复 actor、critic、optimizer、policy std `0.92563` 与 iteration 49；唯一正式 run 新增 `512×24×100=1,228,800` transitions，累计 `1,843,200`，写出 `model_50/75/100/125/148` 并退出码 0。按固定六命令排序选出 `model_125`：linear contract 通过，forward/backward vx 为 `0.43570/-0.79993 m/s`、gap `1.23563`、command delta `0.75778`，但 turn-left/right wz 为 `-0.00807/-0.00026 rad/s`，lateral-left vy 仅 `0.00292 m/s`。`resume/training/artifact/continued_progress/linear=true`，`bidirectional/yaw/lateral/full/flat/r002f=false`；General 因旧 bidirectional gate 失败而跳过，按 `linear_converged_yaw_or_lateral_missing` 停止，证据见 `artifacts/finals/s10_privileged_teacher/r002f/` | 2026-08-30 |
| R-002G | 完成 R-002F yaw/lateral 无训练诊断 | resolved sampling 为 stop/pure-yaw/normal=`10%/10%/80%`，pure-lateral=`0%`；`[0,0.25,0]` 无专项覆盖，但 yaw 不能归因于无样本。三模型同口径 signed-action 评估中，`model_796` 左/右 yaw=`+0.43499/-0.31707 rad/s`，证明 evaluator、16D decoder 和相同平地动力学可产生双向 yaw；`model_125/148` 四个 yaw 均 `|wz|<0.05`，虽有 `0.498–0.928` 的 whole-action delta，轮 signature 幅度仅为参考的约 `4–11%`。`model_148` 已形成相反 turn pair，但实际 yaw 正向改善仅 `0.01375/0.01768 rad/s`。全部诊断 gate 除 `yaw_dynamics_or_stance_failure_supported=false` 外为 true；根因支持 yaw action-pattern 幅度不足与 lateral command coverage gap，reward margin 只支持探索障碍而未证明根因。唯一下一步建议为 A：讨论一个 command-axis coverage / yaw-objective 受控实验，本轮未实现或训练；证据见 `artifacts/finals/s10_privileged_teacher/r002g/` | 2026-08-30 |
| R-002I | 完成 pure-yaw 30% coverage 单变量实验 | 只把 teacher 显式 pure-yaw 覆盖 `10%→30%`，stop/normal=`10%/60%`、pure-lateral=`0%`；102.4 万次真实 generator 采样正负 yaw 数量失衡仅 `0.153%`、平均绝对幅度差 `0.010%`。从 R-002H `model_150` 完整续训唯一 50 iterations；三个新 checkpoint 均安全，`model_150/175` 保留 linear，但最佳正确方向最小 yaw 仅 `0.00786 rad/s`，均未达到 `0.08` effect 门槛。按强制排序选择新 `model_150`，其 turn-left/right=`+0.00677/-0.02237 rad/s`、forward/backward=`+0.41973/-0.57694 m/s`、stop planar=`0.01817 m/s`；`yaw_coverage_effect/yaw_bidirectional/r002i=false`，分类为 `yaw_coverage_nonresponsive`，证据见 `artifacts/finals/s10_privileged_teacher/r002i/` | 2026-08-30 |
| R-002J | 完成 direct yaw-rate 语义合同审计并在训练前停止 | R-002A 至 R-002I 的 9 份 resolved `env.yaml` 均已是 `heading_command=false`、`rel_heading_envs=0.0`；该值由 `DeeproboticsS10StepEnvCfg` 自提交 `e2bc5164` 起沿继承链进入 teacher。R-002I 因而本来就使用 direct yaw-rate，所需“旧 heading target→新 direct yaw-rate”单变量不存在，`direct_yaw_rate_contract_pass=false`。按 fail-fast 合同未生成 20 秒伪 A/B trace、未启动正式 run、resume、checkpoint evaluator 或 General；分类为 `heading_rate_mismatch_not_root_cause`。下一步停止 50-iteration 微调链，先制定论文尺度 PPO/训练量合同，证据见 `artifacts/finals/s10_privileged_teacher/r002j/` | 2026-08-30 |
| R-002K | 完成 paper-scale PPO 本机可行性 smoke | teacher-only PPO 改为 `1950 steps/env`、entropy `0.001`、4 epochs、20 minibatches，episode 改为 10 s；唯一 `256×1950=499,200` scratch run 完成一次完整 update 并退出码 0。rollout/update/进程墙钟为 `254.294/2.205/327.429 s`，峰值显存 `7055/8188 MiB`；checkpoint 可重载，66 个 TensorBoard scalar 全有限。`r002k_pass=true`、`r002_pass=false`，分类为 `paper_batch_feasible`，证据见 `artifacts/finals/s10_privileged_teacher/r002k/` | 2026-08-30 |
| R-002L | 完成 10 个 paper-scale PPO batch 的早期能力门槛 | 从 R-002K `model_0.pt` 完整恢复 actor、critic、optimizer、iteration 与 policy std，唯一正式 run 新增 9 updates/`4,492,800` transitions，同一 lineage 累计 `4,992,000`；退出码 0，峰值显存 `7552/8188 MiB`，594 个已记录 TensorBoard scalar 全有限。四个新 checkpoint 的 command delta 为 `0.02237→0.03474→0.06599→0.06808`，但 stop、双向 linear 与双向 yaw 均未形成；General 按 gate 跳过，失败 checkpoint 不替换历史基线。`resume/training/process=true`，`early/r002l/r002=false`，分类为 `paper_scale_learning_progress_insufficient`，证据见 `artifacts/finals/s10_privileged_teacher/r002l/` | 2026-08-31 |
| R-002M | 完成累计 20 个 paper-scale PPO batch 门槛并严格停止 | 从 R-002L 最新 `model_8.pt` 完整恢复 actor、critic、optimizer、iteration、policy std 和 optimizer 内 adaptive LR `0.0057665`；唯一正式 run 新增 10 updates/`4,992,000` transitions，同一 lineage 累计 `9,984,000`，退出码 0，峰值显存 `6580/8188 MiB`，660 个 TensorBoard scalar 与四个新 checkpoint 全有限。`model_15` 首次同时通过 command conditioning 与 stop，但所有新 checkpoint 均未通过 linear/yaw，General 跳过；按强制排序选出的 `model_12` 不替换历史基线。`resume/training/process=true`，`early/r002m/r002=false`，分类为 `paper_scale_command_separation_without_control`，证据见 `artifacts/finals/s10_privileged_teacher/r002m/` | 2026-08-31 |
| R-002N | 完成一次可丢弃的 PPO optimization-signal 诊断 | 从 R-002M `model_17.pt` 完整恢复并执行唯一 `256×1950=499,200` batch；用 instance-local 包装记录恰好 80 组 exact KL/LR，97.5% KL 位于 `[0.005,0.020]`、无高 KL、LR 仅增一次且路径可由 KL 精确重建。499,200 transitions 全部分组，移动命令正确方向占 `45.64%`，正确方向 reward/advantage gap 为 `+0.03485/+0.15419`；pure lateral 仅 1/0 条，不能据此形成 lateral 结论。`instrumentation/rollout/r002n_diagnostic=true`、`r002=false`，主/次分类为 `exploration_signal_aligned_but_weak` / `optimizer_signal_healthy_policy_still_early`；新 checkpoint 隔离且不评估、不晋升、不续训，证据见 `artifacts/finals/s10_privileged_teacher/r002n/` | 2026-08-31 |
| R-002O | 完成正式 lineage 累计 40 个 paper-scale batch 并严格停止 | 从正式 R-002M `model_17.pt`（不是 R-002N 诊断 checkpoint）完整恢复 actor、critic、optimizer、iteration、policy std、optimizer LR 和 runner 同步 LR；唯一正式 run 新增 20 updates/`9,984,000` transitions，lineage 累计 40/`19,968,000`，Docker 退出码 0。七个新 checkpoint 全部安全并通过 command/stop，但没有单一 checkpoint 通过完整 linear/yaw；排序选中 `model_36`，其 forward/backward=`+0.20885/-0.10044 m/s`、turn-left/right=`+0.45877/-0.06984 rad/s`。`resume/training/process=true`，`early/r002o/r002=false`，分类为 `paper_scale_directional_progress_below_gate`；General 跳过，证据见 `artifacts/finals/s10_privileged_teacher/r002o/` | 2026-08-31 |
| R-002P | 完成 late-breakthrough confirmation 并严格停止 | 从 R-002O `model_36.pt` 完整恢复 actor、critic、optimizer、iteration、policy std、optimizer LR 和 runner 同步 LR；唯一正式 run 新增 6 updates/`2,995,200` transitions，lineage 累计 46/`22,963,200`，Docker 退出码 0。三个新 checkpoint 全部安全并通过 command/stop，但没有单一 checkpoint 同时保留 forward/left，right-yaw 也均未到 `-0.10` 趋势门槛；按强制排序选中 `model_39`，forward/backward=`+0.07950/-0.24001 m/s`、turn-left/right=`+0.00677/-0.00637 rad/s`。`resume/training/process=true`，`late_breakthrough_progress/early/r002p/r002=false`，分类为 `positive_direction_regression`；General 跳过，下一轮进入左右镜像 mapping 与原生 symmetry 合同，证据见 `artifacts/finals/s10_privileged_teacher/r002p/` | 2026-08-31 |
| R-002Q | 完成 S10 左右镜像 mapping、原生 symmetry API 与真实动力学合同审计 | runtime `187D/187D/16D` layout、16D observation/action mapping、117-ray permutation、CPU/CUDA involution 与 rsl_rl 5.0.1 原生接口均通过；但 URDF 的 `hl_wheel_joint` origin 相对 `hr_wheel_joint` 的左右镜像误差为 `9 mm`，成对 Isaac transition 在初始/1/10 step 的 observation max/RMS 分别为 `3.81e-6`、`0.01400/0.24158`、`0.24401/5.21869`，固定门槛失败。`joint_axis/isaac_transition/r002q/r002=false`，分类为 `joint_axis_mapping_failure`；mapping 未接入 runner，未训练，证据见 `artifacts/finals/s10_privileged_teacher/r002q/` | 2026-08-31 |
| R-002R | 确认官方资产内生非对称并建立 model_796 actor-only teacher warm-start | post-audit 确认本地与比赛 SDK 原始 URDF SHA-256 同为 `E7CC…DF30`：base COM y=`+57.317 mm`、base `ixy/iyz` 非零、后左轮相对后右轮多 `9 mm`，hipx 惯性也不严格相等；训练实际加载预转换 USD。为保持 sim-to-real，不修改官方 URDF/USD，关闭 teacher 的 `symmetry_cfg`、augmentation、mirror loss 与 `joint_mirror` reward。固定映射 `target[:,3:177]=source[:,0:174]`，新增 13D 权重清零；CPU/CUDA 各 4096 样本 mean/std/新增输入等价误差全为 0，真实 Isaac 同轨迹六命令 action RMS/max 与 final velocity pair L2 均为 0。fresh critic、空 optimizer、iteration 0 的未训练候选为 `2026-08-31_14-09-57_finals-r002r-model796-actor-warmstart-seed42/model_0_actor_warmstart.pt`；`r002r=true`、`r002=false`，证据见 `artifacts/finals/s10_privileged_teacher/r002r/` | 2026-08-31 |
| R-002S | 完成 model_796 warm-start teacher 的单论文 batch smoke | fresh-process seed-42/DR0/no-noise physical-flat 基线通过：stop planar/`|wz|=0.12637/0.01544`、forward/backward vx=`+0.73797/-0.34847`、turn-left/right wz=`+0.49411/-0.10701`，六命令无 fall/illegal/NaN。唯一正式 run `2026-08-31_15-41-52_finals-r002s-warmstart-paper-batch-smoke-seed42` 以 `S10TeacherFirstLinear` 从固定 SHA 的 model_796 构造 actor，pre checkpoint 与 R-002R actor tensor 完全一致，fresh critic/空 optimizer/iter 0；随后只执行 `256×1950=499,200` transitions、4 epochs、20 minibatches、1 PPO update，退出码 0，rollout/update=`228.739/2.375 s`，峰值显存 `6706/8188 MiB`，65 个 TensorBoard scalar 与 checkpoint 全有限。新增 base-lin/privileged 列 update L2=`0.009403/0.012086`；同进程同初态 pre→post 六命令绝对控制与 70% retention 全通过，forward/backward/left/right 比率=`0.964/1.098/1.019/1.079`，command-action delta 比率=`0.9995`。全部 gate true、`r002s=true`、分类 `warmstart_one_batch_healthy`；`r002=false`，证据见 `artifacts/finals/s10_privileged_teacher/r002s/` | 2026-08-31 |
| R-002U | 完成 R-002T checkpoint 的 fresh-process 可重复性与 stop regression 零训练复核 | required TensorBoard step 聚合回归与不可变 R-002T 离线重建通过，原 `process_exit_clean=false` 保持不变。initial/update-1/final×seeds 42/43/44 加 update-1/42 重复共 10 个独立 Docker/Isaac 进程全部退出 0；每进程只加载一个 checkpoint、恢复 `S10TeacherFirstLinear`、`max_iterations=0`、零 PPO transition。三 seed 的 root/joint/height/187D observation/contact/friction/action history/reset buffers 跨 checkpoint 差值均为 0，update-1/42 A/B 六项控制差均为 0。final stop planar=`0.12258 m/s`，相对 initial 三 seed 均为 `-0.003786 m/s`；绝对控制门槛全过，分类 `single_trace_stop_regression_not_reproduced`，`r002u_diagnostic_pass=true`、`r002=false`。证据见 `artifacts/finals/s10_privileged_teacher/r002u/` | 2026-09-01 |
| R-002V | 完成 R-002T final 的平台与湿滑零训练能力探针 | 固定 seed 12042、DR0/no-noise、20 s、deterministic mean，以 initial/final×平台/湿滑四个 accepted fresh Docker/Isaac 进程分别加载一个保护 checkpoint，均 `max_iterations=0`、PPO transitions 0、退出码 0。平台 correct-height initial/final 的 ascent/traverse/strict-exit/recovery 均为 `0/10`，仅 mean base/min-wheel progress 增加 `0.00947/0.01593 m`；flat wheel-air ratio `0.56130→0.58583` 超过 `+0.02` 限制，`paper_segment_behavior_pass=false`。final shared-observation friction/contact-state/contact-force action RMS=`3.53e-4/6.98e-4/2.15e-3`，但 slippery correct 相对 friction-replaced 的 vx RMS 只从 `0.36390` 降至 `0.36156`（`0.64%`，未达 10%），故 `slippery_conditioning_useful_pass=false`。`r002v_probe_complete=true`、分类 `actor_dependence_without_task_benefit`、`r002=false`，证据见 `artifacts/finals/s10_privileged_teacher/r002v/` | 2026-09-01 |
| R-002X | 完成 model_796 warm-start 初始 std `0.2069→1.0` 的严格三 batch 单变量实验 | preflight 的 CPU/CUDA 4096×187D deterministic mean 差均为 0，除 log-std 外 actor bitwise equal，sample spread 提升 `4.8329×`；唯一正式 run 完成 `1,497,600` transitions、退出码 0。三 checkpoint 仅 update 2 通过 flat gate并被唯一选中；其平台 correct ascent/traverse/strict-exit/recovery/gait 均 `0/10`，相对 R-002V final 最慢轮 progress `-0.04616 m`；湿滑 correct/replaced success=`4/10` 对 `2/10`，但 advantage 未达 `3/10` 且 vx RMS 只改善 `0.36%`。`contract/training/process/candidate-flat=true`，`progress/platform/slippery/task-benefit/r002x/r002=false`，分类 `high_exploration_without_task_benefit`；停止且不建议累积到 10 batches，证据见 `artifacts/finals/s10_privileged_teacher/r002x/` | 2026-09-01 |

## 3. 未解决的开发需求

| ID | 优先级 | 开发需求 | 完成条件 | 状态 |
|---|---|---|---|---|
| U-002 | P0 | 对齐 57D/174D/16D 跨运行时接口与动力学 | trace 验证 PyTorch、ONNX、Isaac、MuJoCo 和部署 runner 不存在观测/action 错位 | 待解决；不阻塞本机 R-002A smoke，R-003 导出及比赛部署前必须完成 |
| U-006 | P1 | 加入逐级 domain randomization | 随机化范围可配置，训练与评估均记录实际参数 | 待解决 |
| R-002 | P1 | 训练跨地形 privileged LLC teacher | 单一三层 MLP 以 PPO 学习速度跟踪，使用仿真真值运动、接触、摩擦和无噪声外感知；不使用 terrain ID、policy router、CPG 或 gait target。通过 R-001 同类切换验收和分类型 held-out，且正常路段不发生 Stage 2 式退化 | 未完成；旧正式、低探索 warm-start 与高探索 lineage 均继续冻结。R-002AF 唯一 relative-reward batch 的正式程序退出、flat retention 与 multi-axis progress 均失败，分類 `relative_reward_training_failure`；`r002af_pass=false`、`r002_pass=false`，不追加 batch或 terrain curriculum |
| R-003 | P2 | 以 DAgger 训练可部署 GRU LLC student | student 仅接收带噪/偏置的 IMU、关节、命令和高度图时序，模仿冻结 teacher；hidden state reset、teacher/student action error、缺图/延迟/滑移测试和跨运行时导出均通过 | 待 R-002 |
| U-009 | P2 | 完成比赛 MuJoCo 分段与多 seed 验收 | 候选通用策略在 Isaac 正确高度图下 15 cm 路缘成功率至少 80%、相对平地替换图下降至少 40 个百分点、平地/转向保持 `12/12`；随后 MuJoCo 平地保持 `2/2`、WP7 至少 `4/5`，WP18 可继续使用 `3/3` 的专用 fallback | 暂停：场地未确定且暂无新候选。`model_796` 同条件平地 `3/3`、15 cm 路缘 `0/3`；`model_895` Stage 2 在 100 iterations 同时触发路缘未通过和正常路段退化，故未进入 MuJoCo，证据见 `artifacts/finals/s10_general_perceptive/stage2_100_model895_summary.json` |
| U-010 | P3 | 导出并封装决赛部署候选 | ONNX 数值、shape、fallback、joint owner 和 manifest 全部通过检查 | 暂停：U-009 未通过前不得启动 |
| U-011 | P3 | 接入真实 LiDAR 高度图 | 静止平地、斜坡、台阶边缘和空洞测量可重复，噪声/延迟范围进入仿真 | 待解决 |
| R-004 | 条件触发 | 训练 mobility-aware HLC | 冻结通过验收的 GRU LLC；真实局部高度图稳定，且赛场导航需求证明确定性局部规划不足后，HLC 才以较低频率输出受限 `[vx, vy, wz]` | 暂不开发 |

## 4. 开发顺序与验收细节

以下阶段是未解决需求的实施顺序；P0 未通过前不开始长训练。

### 4.1 决赛双轨主线

比赛场地尚未确定，当前分成两条互不覆盖的路线：

1. **比赛交付线**：冻结完整验收过的 `model_796`，保留 Gate16/WP18 专用 fallback；暂不运行 U-009、U-010、完整路线或部署 release，历史 checkpoint、ONNX 和 artifacts 保持只读。
2. **论文复现线**：以 [Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots](https://arxiv.org/abs/2405.01792) 的 LLC 训练结构为目标。R-001 已用负结果关闭现有 direct MLP 路线；当前顺序为 R-002A teacher contract/smoke、R-002 privileged MLP teacher、R-003 DAgger GRU student，只有 LLC 冻结且赛场需求明确后才考虑 R-004 HLC。

论文复现线仍只训练一个跨地形 LLC，不训练每种地形一个 policy，也不增加 terrain policy router。最终 LLC 不引入显式 gait selector、CPG 或 gait target；全局任务调度和安全仲裁继续使用确定性实现，不做 LiDAR 到关节的单网络端到端控制。

`model_895` 只保留为研究 checkpoint：它在正确高度图下表现出明显不同于反事实高度图的连续进展，但严格成功仍为 `0/3`，且破坏平地/转向和湿滑能力。因此不得从它继续 200/400 iterations，也不得替换比赛基线。

### 4.2 本机训练边界

2026-08-26 本机检查结果：

- GPU：RTX 4060 Laptop，8 GB 显存；
- NVIDIA 驱动：580.88；
- 系统 Python：3.12.4，不作为 Isaac Lab 训练解释器；
- Docker CLI、Compose 和 daemon 已通过本机 smoke；
- D 盘可用空间约 229 GB。

默认复用仓库现有 Docker 环境。先启动 Docker Desktop，再执行：

```powershell
nvidia-smi
docker version
docker compose version
docker compose build
docker compose run --rm rl scripts/tools/list_envs.py
```

如果本机 Docker GPU 路径无法运行 Isaac Sim，再改用 Isaac Sim 自带 Python 的本机安装；不要直接用系统 Python 3.12 拼装第二套环境。

8 GB 显存不沿用云端的 4096 environments。容量按 `64 → 128 → 256 → 512` 逐级测试，以无 OOM、无 device-lost 的最大稳定值为准。

### 4.3 阶段 0：冻结初赛基线（已解决）

目标：保留可回归的旧策略，不在决赛开发中继续修改历史记录。

工作：

1. 初赛文档只保留在 `docs/archive/preliminary_20260820/`。
2. 初赛大型产物只保留在 `archive/preliminary_20260820/`。
3. `pretrained/s10/` 中的官方 actor 和已选基线保持只读。
4. 决赛输出使用：
   - `logs/`：训练 checkpoint 和 TensorBoard；
   - `artifacts/finals/<experiment>/`：评估指标和成品媒体；
   - `exported/finals/<experiment>/`：ONNX/JIT 候选；
   - `releases/finals/<candidate>/`：最终候选及 manifest。

完成条件：旧模型、旧记录和决赛实验不会写入同一输出目录。

### 4.4 阶段 1：先对齐接口和动力学

目标：确认同一个策略在 Isaac、MuJoCo 和部署 runner 中收到相同输入并产生相同控制目标。完成前不开始长训练。

依次核对：

1. 57D proprioception 的顺序、缩放、默认关节位置和 `last_action`。
2. 117D 高度图的坐标轴、展平顺序、符号、裁剪和无效值。
3. 16D action 的 policy order、robot order、腿关节位置缩放和轮速缩放。
4. PD gains、控制频率、action delay 和 command slew。
5. 相同初始状态下，PyTorch、ONNX 和部署 runner 的单步输出误差。
6. Isaac 与比赛 MuJoCo 的平地加速、刹停、原地转向和低台阶响应。

最小回归集：

- 零命令站立；
- `vx=0.3/0.6/1.2 m/s` 直行；
- `wz=±0.5 rad/s` 原地转向；
- 15 cm 和 20 cm 单台阶；
- 初赛 Gate16 片段只作为对照，不作为通用策略的首个训练目标。

完成条件：ONNX 与 PyTorch 输出数值一致，Isaac/MuJoCo 的失败不再来自观测或 action decoder 错位。

### 4.5 阶段 2：建立通用感知式训练任务

目标 task ID：`General-Perceptive-Deeprobotics-S10-v0`。

直接复用已有实现：

- `Step-Perceptive-Deeprobotics-S10-v0` 的 174D actor 观测；
- `General-57D-Deeprobotics-S10-v0` 的速度命令分布和普通地形能力；
- 当前 16D action、官方 57D actor 热启动和 ONNX 导出路径。

第一版保持 MLP：

```text
174 → 512 → 256 → 128 → 16
```

训练 batch 同时包含：

| 地形 | 初始比例 | 首轮范围 |
|---|---:|---|
| 平地和缓坡 | 20% | 坡度 0–12° |
| 随机粗糙/碎石近似 | 20% | 高差 0–8 cm |
| 连续坡道 | 15% | 坡度 8–20° |
| 连续上下楼梯 | 15% | 阶高 8–15 cm |
| 单台阶/路沿 | 15% | 8–20 cm |
| 局部湿滑块 | 10% | 动摩擦约 0.2–0.6 |
| 狭窄平台和边缘 | 5% | 只训练稳定运动，不训练导航绕障 |

每类地形独立升降难度：成功率高于 80% 才升，低于 20% 则降。不要用所有地形的平均成功率驱动一个公共 level。

完成条件：新 task 能通过 64 environments、2 iterations 的本机 smoke，观测为 174D、动作为 16D，无 NaN/OOM。

### 4.6 阶段 3：奖励和随机化最小闭环

速度跟踪仍是主奖励。沿用已验证的 S10 量级，先不增加新的 gait 奖励或大额越障 bonus：

| 项目 | 初始值 |
|---|---:|
| `track_lin_vel_xy_exp` | `+5.0` |
| `track_ang_vel_z_exp` | `+2.0` |
| `lin_vel_z_l2` | `-0.5` 至 `-1.0` |
| `ang_vel_xy_l2` | `-0.05` |
| `flat_orientation_l2` | `-1.0` |
| `joint_torques_l2` | `-2.5e-5` |
| `joint_acc_l2` | `-1e-8` |
| `joint_acc_wheel_l2` | `-5e-9` |
| `action_rate_l2` | `-0.01` |
| `action_smooth_l2` | `-0.025` |
| `joint_pos_limits` | `-5.0` |
| `undesired_contacts` | `-1.0` |

规则：

- 不使用较大的 survival reward，防止策略靠等待 timeout 获利；
- 越障成功优先用于 curriculum，不作为主 reward；
- 若必须加成功 bonus，单次总 return 不超过 `+1~2`；
- 新增轮滑移项时计算滚动误差，不直接套用普通足端 `feet_slide`；
- 每次只改一个 reward 或一组同源随机化参数。

随机化按能力形成后逐步加入：摩擦、质量、质心、motor strength、PD gain、轮半径、0–2 帧 action delay、IMU 噪声、高度图 ±2–3 cm 噪声、dropout、时间延迟和外力扰动。

完成条件：每个 reward 的平均贡献都被记录，任何正则项都不能长期压过速度跟踪总奖励。

### 4.7 阶段 4：本机正式训练

先跑容量 smoke：

```powershell
docker compose run --rm rl `
  scripts/reinforcement_learning/rsl_rl/train.py `
  --task=General-Perceptive-Deeprobotics-S10-v0 `
  --headless --num_envs=64 --max_iterations=2 `
  --actor_onnx=pretrained/s10/policy.onnx
```

随后逐级增加 environments。正式训练只从官方 actor 或已通过完整回归的决赛 checkpoint 续训，不从初赛后期退化 checkpoint 续训。

训练纪律：

1. 每 50–100 iterations 保存和评估一次。
2. 按 held-out 成功率选 checkpoint，不按 mean reward 选。
3. 一个 run 只验证一个假设。
4. 成功率连续两个评估周期下降时停止，不用更多 iterations 掩盖目标错误。
5. TensorBoard 和参数文件保留在对应 run 目录。

### 4.8 阶段 5：分层验收

#### Isaac held-out

固定未参与训练的 seeds，分别统计：

- 平地速度跟踪和原地转向；
- 斜坡上/下行；
- 碎石和随机粗糙；
- 湿滑块进入、通过和离开；
- 15/20/25 cm 单台阶；
- 连续上楼和下楼；
- 高度图噪声、缺失和 200 ms 延迟。

每类至少报告成功率、跌倒率、timeout、非轮接触、最大倾角和完成时间。

#### 比赛 MuJoCo

顺序固定为：

1. 平地和转向回归；
2. 普通坡道、碎石和楼梯片段；
3. 初赛已知困难片段；
4. Gate16 专用策略与通用策略 A/B；
5. 连续多路段；
6. 完整路线多 seed。

完成条件：通用策略改善困难地形时，不得破坏正常路段的速度跟踪和稳定性。

### 4.9 阶段 6：导出和部署

候选 checkpoint 通过分层验收后再导出：

```powershell
docker compose run --rm rl `
  python scripts/tools/export_onnx_fast.py `
  --checkpoint_path <checkpoint.pt> `
  --robot s10 `
  --output_path exported/finals/general_perceptive/policy.onnx
```

部署前必须验证：

- ONNX 输入输出名称和 `174 → 16` shape；
- PyTorch/ONNX 输出误差；
- 高度图 stale/invalid 行为；
- `last_action` 在接管、恢复和 policy 切换时的初始化；
- joint owner 仍只有一个实际发布者；
- Gate16 fallback 和官方 actor 可以安全切回。

通过后把候选复制到 `releases/finals/<candidate>/`，并写入 checkpoint、Git commit、接口维度、评估结果和 SHA-256。

### 4.10 阶段 7：真实 LiDAR 高度图

真实地图链路按以下顺序接入：

```text
LiDAR PointCloud2 + IMU/里程计
→ 机器人中心 elevation map
→ elevation / variance / validity / age
→ 裁剪并重采样为 13×9 LLC 高度图
```

先录制传感器数据离线回放，再进行低速实机测试。必须保留可调的外参、地面高度偏置、时间同步、无效值和最大地图年龄；这些硬件标定参数不能写死在网络里。

完成条件：静止平地、斜坡、台阶边缘和空洞的高度值可重复，仿真训练中的噪声和延迟覆盖真实测量范围。

### 4.11 论文复现线执行顺序

#### R-001：现有 direct MLP 行为诊断（已完成，负结果）

复用现有 Isaac evaluator 和 `model_895`，把 15 cm 路缘平台缩短到能够分开观察上台、平台内前进和离台的长度，并保留旧严格 `segment_exit` 判定。至少同时记录：

- `ascent_success`：四轮到达平台顶面且机器人直立；
- `platform_traverse`：在平台上稳定向后沿推进；
- `segment_exit`：沿用四轮越过后沿且直立的旧严格成功；
- 四轮接触序列、16D action、wheel velocity、命令、高度图、姿态和 termination；
- 正确图、平地替换图和错位图的成对反事实结果。

R-001 只允许增加评估和最小测试，不训练、不改 reward/curriculum/PPO、不跑 MuJoCo。负结果关闭被测 checkpoint 的路线，不能用续训代替诊断；它不要求未来 teacher 先变成 `model_895` 才能开始开发。

2026-08-28 的 `s10-paper-r0-v1` 实测短平台高 `0.1500 m`、长 `1.0050 m`。`model_895` 正确图仅 `1/10` 满足持续四轮顶面接触的 ascent，且该次未形成持续恢复；严格后沿 `segment_exit` 为 `5/10`，因此 behavior effect 与完整路段任务均未通过。两个反事实的 ascent 均为 `0/10`，但这不足以弥补正确图 ascent 和恢复失败。平地 body-frame 前向 `velocity_error_rms` 为 `0.2044 m/s`，相对 `model_796` 的 `0.1353 m/s` 增加 `0.0691 m/s`，超过允许的 `0.0200 m/s`；wheel-air ratio `0.4344` 对 `0.5613`、mean absolute leg action `0.5876` 对 `0.6253` 均未触发各自回归门槛。诊断工作已完成，`model_895` 不再续训；下一步建立新的 privileged teacher，而不是修补 R-001 evaluator。

#### R-002A：privileged teacher 合同与 smoke

只建立一条最小、独立的 teacher 训练入口，复用现有 manager-based task、PPO、混合地形、16D action 和三层 `512→256→128` MLP。teacher actor/critic 第一版使用现有无噪声 177D critic observation，再追加 4D 轮接触、4D 轮接触力幅值和 2D 实际静/动摩擦；不加入 terrain ID。当前没有可靠现成接口的逐轮地形法向暂不实现，并在合同中明确为论文适配差异。

奖励第一版沿用已验证的速度跟踪、姿态、力矩、加速度、action rate/smoothness 和 joint limit 项，只启用仓库已有的腿部 absolute joint-power proxy；不实现除以速度的 COT、不加成功 bonus、gait/contact target 或 CPG。R-002A 只运行 DR0、64 environments、2 iterations 的从零 smoke，用于确认 observation/action 维度、privileged 信号、reward 贡献、checkpoint/参数写盘和有限值；不从 `model_796/895` warm-start，也不据此声称 teacher 已学会越障。

#### R-002：privileged MLP teacher 能力训练（未完成）

R-002A 通过后才为能力训练制定 iteration 门槛。teacher 使用 PPO 在混合粗糙地形上跟踪随机 `[vx, vy, wz]`，action 仍是 12 个关节位置加 4 个轮速；课程应筛掉明显过易和不可行地形，使采样集中在当前策略可学习的边界。不要直接复用 Stage 2 的“单帧 deployable MLP + 一次性路缘 bonus”作为论文 teacher。

2026-08-29 的 R-002B 只运行一条 seed 42、DR0、512 environments、100 iterations 的从零 pilot。训练 reward 与 episode length 明显上升，末 10 iterations 的 tracking 均值为 `4.8933`，但七类 terrain mean level 仍全为 0；按短平台优先、flat RMS 次优的规则选出 `model_50` 后，三种子 general 仍为 `0/60`，physical-flat `velocity_error_rms=0.3448 m/s`，正确/平地替换/错位高度图的 `ascent/traverse/segment_exit/recovery` 均为 `0/0/0/0`。因此 R-002B 以 `optimization_failure` 停止，不能进入 300/600 iterations，也不能启动 R-003。

2026-08-30 的 R-002C 将 R-002B 根因细化为 command-excitation/stationary local optimum，并只取消 teacher 的 command curriculum。`vx=0.35 m/s` 时静止策略仍可取得 `3.9135/5` linear tracking reward，R-002B 末 10 轮 linear tracking `3.8418` 与其接近；`model_50` 的 physical-flat mean vx、wheel action、command delta 仅 `0.0056/0.06882/0.01773`，而 `model_796` 为 `0.4059/3.1365/1.3744`。完整命令 run 的 `model_0/25/49` 均无 physical-flat fall/illegal/NaN，按最低 RMS 选择 `model_49`，但它只满足 mean vx 与 RMS 门槛，未满足 command delta 五倍提升、final x 和 wheel action 门槛；seed 10042 general 为 `0/20`、flat/turn `0/4`。因此 `stationary_local_optimum_confirmed/full_command_contract_pass/training_body_pass/process_exit_clean=true`，`command_excitation_pass/flat_capability_pass/r002c_pass=false`，按 `reward_objective_failure` 停止；不得继续训练，下一阶段必须讨论后另行授权。

2026-08-30 的 R-002D 先从 R-002C conditioning JSON 确认 stop/forward/lateral/turn 共同形成约 `[0.255,-0.112,0.251]` 的 fixed-arc motion，再耦合验证论文式线速度 reward 与零均值对称命令。唯一 seed 42、DR0、512 environments、50-iteration 从零 run 完成 `614,400` transitions 并退出码 0，66 个 TensorBoard tags、3298 个标量全部有限。`model_0/25/49` 均无 physical-flat fall/illegal/NaN；按规定排序选出的 `model_49` 具有最大 forward-backward vx gap `0.27306 m/s`，但 command action delta 仅 `0.04867`，forward/backward vx 为 `0.28150/0.00844 m/s`，stop planar speed 为 `0.27751 m/s`，turn-left/right wz 为 `0.30523/0.31296 rad/s`，forward/backward wheel action 为 `0.06017/0.04866`。因此 `fixed_motion_solution_confirmed/paper_reward_contract_pass/symmetric_command_contract_pass/training_body_pass/process_exit_clean=true`，`bidirectional_command_pass/flat_capability_pass/r002d_pass=false`；候选 R-001 physical-flat RMS/位移/wheel action 为 `0.17185/1.770/0.06034`，三种平台输入的 ascent/traverse/exit/recovery 均为 `0/10`。general 因双向 gate 失败而未运行，本轮按 `reward_conditioning_failure` 停在 50 iterations；R-002 未通过前不得启动 R-003。

2026-08-30 的 R-002E 用严格单变量验证 R-002D 是否受从零动作探索尺度限制。resolved 合同确认 R-002D/R-002E raw std 为 `0.2/1.0`，对应 hipx target std `0.025/0.125 rad`、其余腿关节 `0.05/0.25 rad`、轮速 target `1/5 rad/s`；12 个 joint-position 加 4 个 wheel-velocity 的 decoder、joint order、scale 以及腿/轮 `25.76/65.5 rad/s` 限速均未改变。64 environments、2 iterations 的 scratch smoke 退出码 0，64 个 TensorBoard tags、124 个标量全部有限；因唯一正式 run 在本次审计开始时已存在，smoke 实际在正式 run 后补做，未伪称顺序符合。唯一 seed 42、DR0、512 environments、50-iteration 正式 run 完成 `614,400` transitions，66 个 TensorBoard tags 的 3298 个标量全部有限；训练正文和 `model_49.pt` 已完成写盘，但本机 Isaac/Vulkan 关闭阶段返回码 1，未重跑。按规定排序选出 `model_49`：command action delta 从 R-002D 的 `0.04867` 增至 `0.36570`（`7.51×`），forward/backward wheel action从 `0.06017/0.04866` 增至 `0.51020/0.47511`，stop planar speed 从 `0.27751` 降至 `0.04738 m/s`，backward vx 从错误正号变为 `-0.10892 m/s`；但 forward vx `0.14718` 未达 `0.15`、backward 未达 `-0.15`、gap `0.25610` 未达 `0.30`，turn-left/right wz `0.00086/0.00023` 也未形成符号控制。八个 gate 为 `exploration_scale_contract_pass/smoke_train_pass/training_body_pass/exploration_effect_pass=true`，`process_exit_clean/bidirectional_command_pass/flat_capability_pass/r002e_pass=false`。三 checkpoint 的 command delta、轮 action 与双向强度持续改善但最终未过门槛，因此按 `early_learning_progress_only` 停止；general 按前置 gate 跳过。既有执行另有三项范围偏差：正式 run name 少 `p0`、conditioning 使用 `height_mode=all`、R-002E 目录含一次本轮禁止的 R-001 evaluator；本次审计未删除或重跑这些证据，也未尝试其他噪声、reward、wheel scale、flat bootstrap 或延长训练。

2026-08-30 的 R-002F 不改训练代码或超参数，只从 R-002E 正式 run 的 `model_49.pt` 完整 resume 100 iterations。训练前 checkpoint 审计得到 iteration 49、actor/critic 各 `9/8` 个 tensor、optimizer `17` 个非空 state entry、policy std mean `0.925629` 和 SHA-256 `3020f8125403fdd1cbd8dd49e42b578432baf15e1dffab686ce3cdbe552617dc`；RSL-RL 5.0.1 默认同时恢复 actor、critic、optimizer 与 iteration。唯一 run `2026-08-30_07-10-50_finals-r002f-continue100-seed42` 记录连续绝对 steps `49..148`，新增 `1,228,800` transitions，R-002E+F 累计 `1,843,200`；`model_50/75/100/125/148` 全部可重载，66 个 TensorBoard tags、6598 个 scalar 全部有限。训练打印 ETA 0 后写出 `model_148`，Docker 退出码 0；启动和结束后均有已知 Vulkan/GPU foundation 信息，但本轮 `process_exit_clean=true`、`shutdown_only_vulkan_failure=false`，不得将这些信息解释为模型能力结果。

固定 seed 12042、symmetric commands、correct height 的 physical-flat 六命令筛选中，`model_49/75/100/125/148` 的旧 gate 通过项为 `6/8/8/8/8`，双向 linear strength 为 `0.11944/0.24497/0.39912/0.43570/0.41345`，command delta 为 `0.36570/0.55660/0.64282/0.75778/0.89947`。按规定先比较旧 gate 项数、再比较双向 strength，选出 `model_125`。它无 fall/illegal/NaN，stop planar speed `0.02064 m/s`，forward/backward vx `0.43570/-0.79993 m/s`、gap `1.23563`，前后 `|vy|` 与 `|wz|` 均过线；但 turn-left/right wz `-0.00807/-0.00026 rad/s`、lateral-left vy `0.00292 m/s`，因此 `continued_progress/linear=true`，`bidirectional/yaw/lateral/full=false`。General 因旧 bidirectional gate 失败而跳过，`flat_capability/r002f=false`，失败分类为 `linear_converged_yaw_or_lateral_missing`；本轮没有运行 R-001、高度反事实、MuJoCo、R-003、GRU、DAgger、student、HLC、U-009/U-010、完整路线或 release。

2026-08-30 的 R-002G 不训练、不改策略、reward 或配置，只读取 R-002F resolved `env.yaml`、命令实现和 reward 实现，并最小扩展现有 conditioning evaluator 的 signed-action 聚合。真实命令比例为 zero/only-y/only-x/only-yaw/positive-x/normal=`0.1/0/0/0.1/0/0.8`，范围为 `vx/vy/wz=[-1,1]/[-0.4,0.4]/[-1,1]`；normal 连续采样中精确 pure-lateral 的概率为 0，0.2 m/s planar threshold 又同时清零 vx/vy，故 `[0,0.25,0]` 没有专项训练覆盖。pure-yaw 至少有显式 10%，normal 被 threshold 清零还会增加约 `6.283%`，所以不得把 yaw 缺失归因于完全没有 yaw 样本。

当前 weighted tracking reward 的 stationary→ideal gain 为 forward/backward `1.69898`、lateral `0.90002`、`|wz|=0.5` yaw `0.78694`；yaw 命令下 zero-planar reward 最大为 `10`，planar speed `0.05/0.10/0.15/0.20 m/s` 分别损失 `0.04988/0.19801/0.44003/0.76884`，约 `0.20244 m/s` 的伴随平移即可抵消最大 yaw gain。这支持 yaw exploration barrier，但不把数学 margin 写成已证明根因。

seed 12042、symmetric commands、correct height 的三模型 physical-flat 结果中，`model_796` turn-left/right wz=`+0.43499/-0.31707 rad/s` 且无 fall/illegal/NaN，故 `model796_yaw_reference_pass=true`，同一 evaluator、action order、scale 和动力学能实现双向 yaw。`model_125/148` 的 turn-left/right wz 分别为 `-0.00807/-0.00026` 与 `+0.00567/-0.01794`，whole 16D turn-vs-stop L2 为 `0.4995/0.4982` 与 `0.9278/0.6275`。`model_125` 的左右转 wheel-delta cosine 仅 `-0.2760` 且两侧 contrast 没形成参考符号；`model_148` 改善为 `-0.9626`，同方向对 model796 cosine 为 `0.8440/0.7801`，但 wheel-delta L2 只有参考的 `6.34%/8.99%`（后半段 `5.70%/11.12%`），证据不足以支持 stance/contact dynamics 根因。三个模型 lateral vy=`0.00292/0.00627/-0.01436 m/s`，均未达到 `0.05`，因此 coverage gap 确认，但不声称硬件绝对不支持横移。

R-002G gates 为 `command_distribution_audit_pass/reward_margin_audit_pass/signed_action_trace_pass/model796_yaw_reference_pass/lateral_training_coverage_gap_confirmed/teacher_yaw_plateau_confirmed/teacher_action_response_without_yaw_effect_confirmed/yaw_action_pattern_failure_supported/r002g_diagnostic_pass=true`，`yaw_dynamics_or_stance_failure_supported=false`。`model_125→148` 的 wheel signature 明显增长，允许后续讨论续训，但实际 yaw 仍在定义的 plateau 且最新幅度远低于参考；唯一下一步建议仍选 A：另行讨论一个 command-axis coverage / yaw-objective 受控实验。本轮没有运行 `train.py`、resume、warm-start、ONNX 导出、General/R-001/高度反事实/MuJoCo/R-003/GRU/DAgger/student/HLC/U-009/U-010/完整路线/release，也没有连接云、stage 或 commit。

2026-08-30 的 R-002H 只在 `DeeproboticsS10PrivilegedTeacherEnvCfg` 将 `track_ang_vel_z_exp.weight=2.0→5.0`；General-Perceptive 保持 2.0，yaw 函数仍为 `track_ang_vel_z_exp`、std 仍为 `sqrt(0.5)`，R-002F resolved `env.yaml` 与本轮仅这一行不同。实际 reward 函数得到 `wz_cmd=0.5`、静止/理想 yaw 的 weighted reward `3.03265/5.0`、增益 `1.96735`；stop、forward/backward/lateral linear reward、命令比例、`init_noise_std=1.0` 和 `187/187/16` 均未改变。训练从 R-002F `model_148.pt`（iteration 148、policy std mean `0.818743`）完整恢复 actor/critic/optimizer/iteration；唯一 seed 42、DR0、512-env run `2026-08-30_10-53-30_finals-r002h-yaw-weight5-50-seed42` 完成绝对 iterations `148..197`、新增 `614,400` transitions、退出码 0，生成 `model_150/175/197`，66 个 TensorBoard tags 的 3298 个 scalars 全部有限。

固定 seed 12042、symmetric commands、correct height 的 R-002G physical-flat evaluator 中，三个新 checkpoint 全部无 fall/illegal/NaN。按“安全→linear retention→yaw”排序选择唯一保留 linear gate 的 `model_150`：forward/backward vx=`+0.43084/-0.77078 m/s`、stop planar=`0.01310 m/s`，但 turn-left/right wz 只有 `+0.00715/-0.00013 rad/s`，wheel-pattern 幅度仅为 model_148 的 `1.03×/1.40×`，故 `yaw_objective_effect/yaw_bidirectional=false`。训练末 `model_197` 的右转 pattern 达基线 `3.35×`、对 model_796 cosine `0.9198`，实际右转增至 `-0.12849 rad/s`；但左转仍为 `+0.00375 rad/s`、左 pattern 仅 `1.25×`，stop planar 漂移至 `0.14504 m/s`，两种 pure-turn planar 为 `0.14951/0.17668 m/s`，因此右侧增益不能组成双向 yaw，且伴随 linear/stop retention 失败。实验级失败分类为 `linear_regression`，选中候选自身诊断为 `yaw_objective_nonresponsive`。

R-002H gates 为 `reward_objective_contract/resume_contract/training_body/process_exit_clean/linear_retention=true`，`yaw_objective_effect/yaw_bidirectional/r002h=false`。没有新 checkpoint 同时通过 strict yaw 与 linear，因此按前置条件跳过 General。lateral-left vy 在 `model_150/175/197` 为 `+0.00225/+0.01579/-0.00865 m/s`，能力仍未解决且不计入本轮 pass；完整 R-002 继续未完成，不能启动 R-003/student。R-002I 当前不获自动执行许可，只能另行讨论一个单变量合同并等待明确授权；本轮严格停在 50 iterations，未尝试 weight 8/10、dot-product yaw、action shaping、pure lateral、第二 seed 或额外训练。

2026-08-30 的 R-002I 只在 `DeeproboticsS10PrivilegedTeacherEnvCfg` 将 `rel_only_ang_z_envs=0.10→0.30`；R-002H resolved `env.yaml` 与本轮只有这一行不同，General-Perceptive 保持 `0.10`，reward YAML 字节级一致，yaw/linear weight 均为 5.0，stop/pure-yaw/normal=`10%/30%/60%`，pure-lateral/only-x/positive-x 均为 0。seed 42 的 100 万 slot 样本为 `10.0027%/30.0822%/59.9151%`；真实 command generator 的 1,024,000 次输出中 pure-yaw 为 `34.6690%`（含 normal planar threshold 额外生成部分），pure-lateral 为 0，正负数量失衡 `0.153%`、平均绝对幅度差 `0.010%`。运行时 observation/action 仍为 `187/187/16`。

训练从 R-002H `model_150.pt`（iteration 150、actor/critic tensor `9/8`、optimizer state `17`、policy std mean `0.815087`）完整恢复 actor、critic、optimizer、iteration 和 policy std；唯一 run `2026-08-30_12-04-05_finals-r002i-pure-yaw30-50-seed42` 以 seed 42、DR0、512 env、24 steps 完成绝对 iterations `150..199`、新增 `614,400` transitions、退出码 0，生成 `model_150/175/199`。66 个 TensorBoard tags 的 3298 个 scalars 全部有限，训练前后 Docker 均无残留。

固定 seed 12042、symmetric commands、correct height 的六命令 physical-flat 评估中，三个新 checkpoint 均无 fall/illegal/NaN。`model_150/175/199` 的 turn-left/right wz 分别为 `+0.00677/-0.02237`、`+0.00786/-0.01397`、`+0.00765/+0.00125 rad/s`；正确方向最小值最高仅 `0.00786`，远低于 `0.08/0.15` 门槛。新 `model_150` 的左右 pattern cosine=`-0.96794`、对 model_796 cosine=`0.85774/0.79314`，但幅度仅为参考的 `7.27%/8.78%`；它以 strict yaw 硬条件 `3/6`、linear 保留和较早 checkpoint 排名第一，forward/backward vx=`+0.41973/-0.57694 m/s`、stop planar=`0.01817 m/s`。`model_199` stop planar 增至 `0.11699 m/s`，forward 非目标 yaw 相对基线恶化 `0.21488 rad/s`，故 linear retention 失败。

R-002I gates 为 `command_coverage_contract/resume_contract/training_body/process_exit_clean/linear_retention=true`，`yaw_coverage_effect/yaw_bidirectional/r002i/r002=false`，失败分类为 `yaw_coverage_nonresponsive`。没有新 checkpoint 同时通过 strict yaw 与 linear，故跳过 seed 10042 General；失败的新 `model_150` 不替换同名 R-002H 正式基线。pure-lateral 覆盖仍为 0，lateral-left vy 仅 `+0.00646/+0.00721/+0.01288 m/s`，不得启动 R-003/student，也未运行第二 seed、更多 iterations、R-001、MuJoCo、U-009/U-010、完整路线或 release。

2026-08-30 的 R-002J 在配置解析阶段发现实验前提不成立。teacher 的继承链最终经过 `DeeproboticsS10StepEnvCfg`，其中自提交 `e2bc5164` 起已经设置 `heading_command=False`、`rel_heading_envs=0.0`；R-002A 至 R-002I 共 9 份历史 resolved `env.yaml` 全部保持这两个值。R-002I 的 102.4 万次 runtime generator audit 因而采样的是 direct yaw-rate，并非 heading target。当前 teacher 与 R-002I 在命令语义上没有 resolved 差异，General-Perceptive 也保持原来的 `false/0.0`，所以不能把重复写一行 `False` 伪装成单变量训练。

按 R-002J 的 fail-fast 条件，`direct_yaw_rate_contract_pass=false` 后立即停止：未生成两份相同 direct 配置的伪 20 秒 A/B trace，未创建 `finals-r002j-direct-yaw-rate-50-seed42`、未 resume、未产出新 checkpoint、未重跑 physical-flat evaluator，seed 10042 General 也因无新 strict 候选而跳过。已有 R-002I `model_150` 六命令结果只作为历史引用，不改写成 R-002J 新评估；失败分类为 `heading_rate_mismatch_not_root_cause`，`r002j/r002=false`。

论文合同审计确认 LLC 命令是直接 `[vx,vy,yaw-rate]`，范围为 `±2.5/±1.2/±1.5`，表 S2 为 batch `500,000`、entropy `0.001`、4 epochs、20 minibatches 和 10 s episode；当前相应值为 `±1.0/±0.4/±1.0`、batch `512×24=12,288`、entropy `0.003`、5 epochs、4 minibatches 和 20 s。一个论文 batch 相当于 `40.6901` 个本地 iteration；本地 50 iterations 的 `614,400` transitions 只相当于 `1.2288` 个论文 batch 的原始样本量。R-002B/C/D/E/F/H/I 正式训练累计 `5,529,600` transitions（`11.0592` 个论文 batch 原始样本等价），加 R-002A/R-002E smoke 为 `5,535,744`（`11.071488`）；这只是样本计数换算，不能把小 batch 的多次 PPO update 等同于论文训练阶段。下一轮停止 50-iteration 微调链，优先设计 batch、总 transitions、entropy、epochs 和 minibatches 的系统合同；在这些差异排除前不实现镜像约束。

2026-08-30 的 R-002K 仅在 `DeeproboticsS10PrivilegedTeacherPPORunnerCfg` 设置 `num_steps_per_env=1950`、entropy `0.001`、4 epochs、20 minibatches，并仅在 `DeeproboticsS10PrivilegedTeacherEnvCfg` 设置 10 s episode。General-Perceptive 继续为 24 steps、entropy `0.003`、5 epochs、4 minibatches、20 s episode；teacher 的 reward、命令范围、30% pure-yaw、terrain、observation、action、`heading_command=false`、`rel_heading_envs=0`、`187/187/16` 和 `512→256→128` 均保持不变。训练前合同确认 `256×1950=499,200`，相对论文 `500,000` 误差 `0.0016`，可整除为 20 个 `24,960` minibatch，一个 rollout 覆盖每个 env 约 3.9 个 10 s episode。

唯一 scratch run `2026-08-30_15-00-43_finals-r002k-paper-batch-smoke-seed42` 以 seed 42、DR0、256 env、1 iteration 完成 `499,200` transitions 和一次完整 PPO update；4 epochs、20 minibatches/epoch 对应 80 个 optimizer minibatch steps。rollout/update/iteration/进程墙钟分别为 `254.294/2.205/256.50/327.429 s`，整卡峰值显存 `7055/8188 MiB`，余量 `1133 MiB`。`model_0.pt` 可重载且 actor/critic/optimizer state 为 `9/8/17`；resolved `env.yaml`、`agent.yaml`、TensorBoard 均存在，66 个 scalar 与 checkpoint 浮点 tensor 全有限，退出码 0，无 NaN、Inf、OOM、CUDA error 或 device lost。

R-002K gates `paper_ppo_contract_pass/paper_batch_smoke_pass/process_exit_clean/r002k_pass=true`，分类为 `paper_batch_feasible`。这只说明本机能执行论文尺度 PPO，不说明 teacher 能力通过，因此 `r002_pass=false`；未运行六命令 evaluator、General、第二次 smoke、batch 自动降级、R-003/student，也未用 smoke checkpoint 替换任何基线。R-002K 结束时 R-002L 尚未自动获准；随后单独授权的 R-002L 合同选择从该 smoke checkpoint 完整续训，而不是当时设想的 scratch。

2026-08-31 的 R-002L 只将 teacher `save_interval` 从 25 改为 3，并从 R-002K `2026-08-30_15-00-43_finals-r002k-paper-batch-smoke-seed42/model_0.pt` 完整恢复。resolved `env.yaml` 与 R-002K 字节级相同，固定 agent/PPO 字段相同；源 checkpoint 包含 actor/critic/optimizer state `9/8/17`、iteration 0 和 mean policy std `0.99250`。唯一正式 run `2026-08-30_15-33-40_finals-r002l-paper-batch-continue9-seed42` 完成绝对 iterations `0..8`，新增 `9×499,200=4,492,800` transitions，同一 lineage 累计 `4,992,000`；写出 `model_0/3/6/8.pt` 并退出码 0。rollout/update 合计 `2382.400/17.504 s`，训练 iteration/进程墙钟为 `2399.904/2520.952 s`，峰值显存 `7552/8188 MiB`。66 个 TensorBoard tags 的 594 个值和全部 checkpoint actor/critic/optimizer tensor 均有限；当前 rsl_rl logger 没有输出 exact KL scalar，只保留 desired KL 与 adaptive learning rate，结果中明确记录缺口而未伪造 KL。

固定 seed 12042、20 s、paired physical-flat 六命令评估覆盖 R-002K 原始 `model_0` 与四个 R-002L checkpoint。新 checkpoint 的 mean command action delta 单调为 `0.02237/0.03474/0.06599/0.06808`，仍全部低于 `0.10`；强制排序选出新 `model_0` 仅作为本轮分析候选，它的 stop planar speed 为 `0.2019 m/s`，forward/backward vx 为 `-0.16538/-0.15654 m/s`，turn-left/right wz 为 `-0.13837/-0.07494 rad/s`。最终 `model_8` 也只有 stop planar `0.2130 m/s`、forward/backward vx `-0.18799/-0.02272 m/s`、turn-left/right wz `-0.03394/-0.00043 rad/s`。五个 checkpoint 均无 fall/illegal/NaN，但没有新 checkpoint 通过 command conditioning、stop、linear 或 yaw；`early_teacher_capability_pass=false`，故 seed 10042 General 跳过。

R-002L gates 为 `paper_resume_contract_pass/paper_training_body_pass/process_exit_clean=true`，`command_conditioning_pass/stop_pass/linear_bidirectional_pass/yaw_bidirectional_pass/early_teacher_capability_pass/r002l_pass/r002_pass=false`，分类为 `paper_scale_learning_progress_insufficient`。失败 checkpoint 不替换历史正式基线，本轮未自动延长、未验收 lateral/复杂地形、未启动 R-003/student。由于 command delta 趋势持续改善，唯一建议是在下一轮另行授权再增加 10 个论文尺度 batch。

2026-08-31 的 R-002M 不改 reward、command、terrain 或 PPO 配置，从 R-002L `2026-08-30_15-33-40_finals-r002l-paper-batch-continue9-seed42/model_8.pt` 继续。预检发现 rsl_rl 5.0.1 的 `PPO.load()` 会恢复 optimizer param group，却不会把其中 LR 同步回 `PPO.learning_rate`；若不处理，第一次 adaptive 调度将从 resolved 初值 `0.0001` 而非 checkpoint 的 `0.00576650390625` 继续。训练公共 resume 路径因此只在 load 后把 `PPO.learning_rate` 同步为 optimizer LR，并输出恢复证据；resolved `env.yaml` 与 R-002L 字节级相同，除 max iterations、run name 和 resume selector 外的 agent 字段完全相同，所以这不是训练配置修改或 optimizer 回退。

唯一正式 run `2026-08-31_03-09-53_finals-r002m-paper-batch-continue10-seed42` 完成绝对 iterations `8..17`，新增 `10×499,200=4,992,000` transitions，同一 lineage 累计 20 updates/`9,984,000` transitions；写出 `model_9/12/15/17.pt` 并退出码 0。10 次 rollout/update 合计 `2329.683/17.970 s`，训练 iteration/进程墙钟为 `2347.653/2461.443 s`，峰值显存 `6580/8188 MiB`。66 个 TensorBoard tags 的 660 个值和全部新 checkpoint tensor 有限。adaptive LR 的 min/max/final 为 `0.00256289/0.00576650/0.00384434`，未触及实现下界 `1e-5` 或上界 `1e-2`；updates 3–7 间出现连续 `1.5×` 上下反转，但 loss/checkpoint 保持有限。现有 logger 仍无 exact KL，不能由 LR 反推或伪造。

固定 seed 12042、20 s、paired physical-flat 六命令评估重跑 R-002L `model_8` 后得到与历史 artifact 相同 SHA-256，并覆盖四个 R-002M checkpoint；五次评估均无 fall/illegal/NaN。新 checkpoint 的 mean command action delta 为 `0.09333/0.12417/0.11267/0.11645`。`model_15` 首次同时满足 command conditioning（四个非-stop 命令相对 stop delta 至少 `0.10`）和 stop（planar/`|wz|=0.00115/0.00101`），但 forward/backward vx 只有 `+0.02106/-0.19882 m/s`，turn-left/right wz 只有 `+0.00100/-0.00157 rad/s`；最终 `model_17` 为 stop `0.00122/0.00033`、linear `+0.02366/-0.18504`、yaw `+0.02243/-0.00147`，仍未形成双向 linear 或 yaw。

仅在新 checkpoint 中按“安全→stop→physical direction 硬条件数量→linear→yaw→command delta→较早”排序为 `model_12→17→15→9`。候选 `model_12` stop 通过、backward `-0.20823 m/s`，但 command 只有两个非-stop delta 达 `0.10`、forward `+0.01173 m/s`、turn-left/right `-0.05627/-0.00123 rad/s`，因此不替换历史基线。相对 R-002L `model_8`，候选只满足四项 physical direction progress 中的三项；`model_15/17` 四项均改善，所以记录 `any_new_checkpoint_physical_direction_progress_pass=true`，但不把数值改善或 action delta 代替硬能力 gate。

R-002M gates 为 `resume_contract_pass/training_body_pass/process_exit_clean=true`，任一新 checkpoint 的 `command_conditioning/stop=true`，`linear_bidirectional/yaw_bidirectional/early_teacher_capability/r002m/r002=false`，分类为 `paper_scale_command_separation_without_control`。General 因没有单个 checkpoint 同时通过 command、stop、linear、yaw 而跳过。累计 20 batch 后严格停止，不直接追加第三个 10 batch；下一轮只审计 adaptive LR、有效/exact KL、reward contribution 与 rollout command/return 关联，不增加 yaw weight、pure-yaw 比例或镜像损失，也不验收 lateral/复杂地形/感知越障或启动 R-003/student。

2026-08-31 的 R-002N 只在 `--s10_ppo_signal_audit` 下对当前 runner instance 包装 `actor.get_kl_divergence`、`optimizer.step` 和 `alg.update`；包装在 storage 清空前读取 rollout，随后原样委托安装包 rsl_rl 5.0.1 的 `PPO.update`，未复制 loss、梯度、optimizer 或 schedule。CLI 强制 R-002M run 的 `model_17.pt`、Teacher、resume、256 env、seed 42、DR0、单 GPU、headless、1 iteration 和唯一 run name；普通训练不安装包装。源 checkpoint SHA-256 为 `ca1aa3c9a89bc95c679d8edd6bc3265a6cd305949c35957c3dfa7990f3eaead3`，actor/critic/optimizer state 逐 tensor 精确匹配，iteration 17、policy std mean `0.871314` 与 LR `0.0038443359375` 完整恢复；resolved `env.yaml` 与 R-002M SHA-256 同为 `66a519ce1c24dc08547d36b1a65a559fcd4ffbf3875eb3a40b476a74b4263b94`。

唯一诊断 run `2026-08-31_04-44-33_finals-r002n-ppo-signal-audit-seed42` 完成 `499,200` transitions，rollout/update/进程墙钟为 `213.500/2.180/274.1 s`，Docker 退出码 0。4 epochs × 20 minibatches 恰好记录 80 组 exact KL/LR：KL min/median/mean/p90/p95/max=`0/0.013582/0.013318/0.015377/0.015828/0.017484`，低/目标/高带为 `2/78/0`；只有 epoch 0 minibatch 1 的 KL `0.00226379` 令 LR 从 `0.00384434` 增至 `0.00576650`，其余 79 次不变，0 次下降和 0 次方向切换。所有值有限，80 个实际 optimizer LR 与逐 KL 阈值重建全部匹配，所以本次 update 不支持 `adaptive_kl_whipsaw`；R-002M 的逐 update LR 反转不能被外推为每个 update 内都会振荡。

rollout 的 499,200 条 transition 全部分类：stop/forward/backward/lateral-left/lateral-right/yaw-left/yaw-right/mixed=`61,955/499/499/1/0/78,368/79,256/278,622`。排除 stop 后正确物理方向为 `199,552/437,245=45.64%`，正确相对错误方向的 storage reward/return/advantage gap 为 `+0.03485/+0.59899/+0.15419`，四轮 stochastic action 平均绝对幅度为 `0.73884`；reward/advantage 整体方向一致但正确样本仍少于一半，故主分类为 `exploration_signal_aligned_but_weak`，97.5% KL 位于目标带且信号 gap 为正使 `optimizer_signal_healthy_policy_still_early` 成为次分类。pure lateral 只有 1/0 条，forward-only 的 advantage gap 为负，不能把整体关联解释成所有命令轴都健康。observation manager 断言 term 顺序/维度为 `base_lin_vel 0:3`、`base_ang_vel 3:6`、`velocity_commands 9:12`，并按 resolved scale（其中 policy angular velocity 为 `0.25`）还原；单步 observation velocity 与随后 storage reward 有时间偏移，且 timeout reward 含 bootstrap，因此这些是优化信号关联而非严格因果。

`instrumentation_contract_pass/rollout_signal_contract_pass/r002n_diagnostic_pass=true`，但 `r002_pass=false`。生成的 `model_17.pt` 是隔离的可丢弃 checkpoint，未运行六命令 evaluator、General、R-003/student 或任何后续 resume，也不替换候选或基线、不增加官方 20-batch lineage。安装包审计记录 `PPO.self.symmetry` 存在并支持 `use_data_augmentation/use_mirror_loss/data_augmentation_func/mirror_loss_coeff`，本轮没有实现 S10 mapping、没有启用 symmetry。完整 80 项序列、逐命令统计与总结分别位于 `optimization_trace.json`、`command_return_analysis.json`、`r002n_summary.json`。

2026-08-31 的 R-002O 严格从正式 R-002M `2026-08-31_03-09-53_finals-r002m-paper-batch-continue10-seed42/model_17.pt` 恢复；源 SHA-256 为 `ca1aa3c9a89bc95c679d8edd6bc3265a6cd305949c35957c3dfa7990f3eaead3`，iteration 17、actor/critic/optimizer state 为 `9/8/17`，policy std mean `0.871314`、optimizer LR 与 runner 同步 LR 均为 `0.0038443359375`。命令行没有 `--s10_ppo_signal_audit`，没有使用 R-002N checkpoint；resolved `env.yaml` 与 R-002M 字节相同，固定 agent/PPO 字段相同，只改变 resume selector、run name 和 `max_iterations=20`。

唯一正式 run `2026-08-31_05-09-16_finals-r002o-paper-batch-continue20-seed42` 完成绝对 iterations `17..36`，新增 `20×499,200=9,984,000` transitions，同一 lineage 累计 40 updates/`19,968,000` transitions；写出 `model_18/21/24/27/30/33/36.pt`。Docker daemon 事件记录容器 `execDuration=4691`、`exitCode=0` 并随后 destroy；20 次 rollout/update 合计 `4492.497/34.620 s`，66 个 TensorBoard tags 的 1320 个 scalar 和全部新 checkpoint tensor 有限。可恢复的 45 秒整卡采样峰值为 `6600/8188 MiB`；UI 监控后半段样本未保留，因此不把它表述为完整 1 秒遥测。LR min/max/final 为 `0.00256289/0.00576650/0.00256289`，相邻 update 记录 7 次至少 `1.5×` 变化（其中 6 次恰为 `1.5×`、1 次为 `2.25×`）；正式 logger 仍无 exact KL，本轮未重跑 audit。

固定 seed 12042、20 s、paired physical-flat 六命令评估覆盖起点 R-002M `model_17` 和全部七个新 checkpoint，全部无 fall/illegal/NaN。新 checkpoint 的 command delta 为 `0.13047/0.13565/0.16492/0.19293/0.21253/0.23832/0.26056`，全部通过 command 与 stop；但无单一 checkpoint 通过完整 linear 或 yaw。按“安全→stop→command→linear 硬条件数→yaw 硬条件数→双向 linear strength→双向 yaw strength→较早”排序为 `model_36→21→18→33→30→27→24`。选中 `model_36` 的 stop planar/`|wz|` 为 `0.02044/0.00063`，forward/backward/gap 为 `+0.20885/-0.10044/+0.30930 m/s`，turn-left/right/gap 为 `+0.45877/-0.06984/+0.52861 rad/s`；linear/yaw 硬条件为 `3/4`、`2/6`，左右 turn planar 为 `0.28290/0.23780 m/s`，turn-pair cosine `-0.05811`，对 `model_796` cosine 为 `0.58210/0.53310`。

R-002O gates 为 `resume_contract_pass/training_body_pass/process_exit_clean/command_conditioning_pass/stop_pass=true`，`linear_bidirectional_pass/yaw_bidirectional_pass/early_teacher_capability_pass/r002o_pass/r002_pass=false`。没有单一 checkpoint 通过完整 early gate，故 seed 10042 General 跳过；不同 checkpoint 的 forward、backward、left、right 能力没有拼接。分类为 `paper_scale_directional_progress_below_gate`，累计 40 batch 后严格停止，不自动追加训练、不修改 reward/LR、不启用 symmetry/mirror loss/新 curriculum，也不验收 lateral、复杂地形、感知越障或启动 R-003/student。

2026-08-31 的 R-002P 从 R-002O `2026-08-31_05-09-16_finals-r002o-paper-batch-continue20-seed42/model_36.pt` 完整恢复；源 SHA-256 为 `17dfce4862ef18e275b4969ccb9b23e51e74e7865be4407a1b95a6e793105f70`，iteration 36、actor/critic/optimizer state 为 `9/8/17`，policy std mean `0.761144`，optimizer LR 与 runner 同步 LR 均为 `0.002562890625`。resolved `env.yaml` 与 R-002O 字节相同，固定 agent/PPO 字段相同，未启用 audit 或 symmetry，只改变 resume selector、run name 和 `max_iterations=6`。

唯一正式 run `2026-08-31_08-46-50_finals-r002p-late-breakthrough-continue6-seed42` 完成绝对 iterations `36..41`，新增 `6×499,200=2,995,200` transitions，同一 lineage 累计 46 updates/`22,963,200` transitions；写出带 run 标签区分的 `r002p_model36/39/41.pt`，Docker 退出码 0，未自动延长。66 个 TensorBoard tags 的 396 个 scalar 与三个 checkpoint tensor 全部有限；进程墙钟 `1450.8 s`，间歇整卡采样峰值 `6518/8188 MiB`，LR min/max/final=`0.00170859/0.00384434/0.00256289`。

固定 seed 12042、20 s、paired physical-flat 六命令重新评估 `r002o_model36` 与三个新 checkpoint，四次均退出码 0 且无 fall/illegal/NaN。新 `model_36/39/41` 的 forward/backward 为 `+0.06060/-0.10919`、`+0.07950/-0.24001`、`+0.06635/-0.24620 m/s`，turn-left/right 为 `+0.49786/-0.00424`、`+0.00677/-0.00637`、`+0.20745/-0.00595 rad/s`，stop planar 为 `0.02723/0.01504/0.02720 m/s`。所有新 checkpoint 均通过 command conditioning 和 stop；但 forward 全部低于 `+0.15`、right-yaw 全部未到 `-0.10`，因此没有单一 checkpoint 通过 late-breakthrough trend。按“安全→stop→同时保留 forward/left→backward 硬条件→right-yaw 硬条件→双向 linear strength→双向 yaw strength→较早”排序为 `model_39→41→36`；候选 `model_39` 的 trend 差值为 forward `-0.07050`、backward `+0.11001`、left `-0.14323`、right `-0.09363`，正值表示达到门槛。

R-002P gates 为 `resume_contract_pass/training_body_pass/process_exit_clean/command_conditioning_pass/stop_pass=true`，`late_breakthrough_progress_pass/linear_bidirectional_pass/yaw_bidirectional_pass/early_teacher_capability_pass/r002p_pass/r002_pass=false`，分类为 `positive_direction_regression`。General 因没有完整 early capability checkpoint 而跳过；累计 46 batch 后严格停止，不再追加原配置训练，不验收 lateral、复杂地形、感知越障，也不启动 R-003/student。按合同下一轮进入左右镜像 mapping 与原生 symmetry，不在本轮实现或启用。

#### R-003：DAgger GRU student

冻结 teacher 后，用 student rollout、teacher 标注动作的 DAgger 数据训练 GRU。student 只使用实机可得的带噪/偏置 IMU、关节状态、命令和高度图时序；导出接口必须显式包含 hidden state，并验证 episode reset、接管和恢复时的清零行为。

#### R-004：条件触发 HLC

仅当以下条件全部满足时再训练：

1. GRU LLC 已冻结并通过混合地形验收；
2. 真实局部高度图稳定达到至少 10 Hz；
3. 当前确定性局部规划器在未知障碍、动态干扰或死胡同上仍有可复现失败；
4. 已能自动生成带可行图、绕行路线和动态障碍的训练世界。

HLC 只输出受限的 `[vx, vy, wz]`，全局任务调度和安全层仍保持确定性。未满足这些条件时不实现 HLC。

### 2026-09-01 — R-002T 独立 3-paper-batch warm-start 短训练

R-002T 从固定 `model_796.pt` 独立建立 fresh `187/187/16` teacher，未 resume R-002S 或其他 teacher checkpoint。唯一正式 run `2026-08-31_16-39-29_finals-r002t-warmstart-short3-seed42` 完成恰好 `3×256×1950=1,497,600` transitions、4 epochs、20 minibatches；pre/update-1/final 分别由内容标识为 `model_0_actor_warmstart.pt`、`model_0.pt`、`model_2.pt`，SHA-256 为 `3AFE58…FFFF`、`92E685…EA14`、`B4E9CD…F3B4`，全部 checkpoint 与 195 个 TensorBoard scalar finite。rollout/update/learn/process wall 为 `758.004/6.523/802.787/849.704 s`，整卡峰值 `6728/8188 MiB`。训练后 JSON 汇总钩子曾把辅助 TensorBoard tag 的额外 step 混入逐轮集合并触发 `None` 求和；PPO 三轮和最终 checkpoint 已完成，但正式 Docker 命令退出码为 1，因此 `process_exit_clean=false`，未重跑正式训练。

warm-start 合同全部通过：source/reference 哈希匹配，第一层为 `S10TeacherFirstLinear`，共享 `3:177`、后续层、bias 和 policy std 与 source bitwise equal，`0:3`、`177:187` 精确为零，critic fresh、optimizer state entries=0、iteration=0、resume=false、`symmetry_cfg=null`。最终相对 initial 的 base-linear/privileged 第一层更新 L2 为 `0.027308/0.032775`。共享 1500 条真实 Isaac observation 覆盖六命令、5 个 physical-flat 列和 1 个现有 slippery 列；base velocity std=`0.20245`，contact state 有 2 个值，contact force std=`1.41481`，friction 有 normal/slippery 两种 row，全部 finite。initial 的 base/privileged 消融 action difference 精确为 0；final correct-vs-zero/permuted RMS 最大值分别为 `0.001023/0.003035`，contact/force/friction zero RMS 为 `0.001055/0.002489/0.000851`，故两个 causal effect gate 均通过。这只证明 `actor_input_dependence`，不证明滑移、越障或复杂地形能力。

同一 fresh evaluator 进程的 initial/update-1/final physical-flat 六命令评估中，final stop planar/`|wz|=0.18154/0.04899`，forward/backward vx=`+0.70348/-0.41449`，turn-left/right wz=`+0.49599/-0.10332`，全部通过绝对门槛且无 fall/illegal/NaN。final 相对 initial 的 forward/backward/left/right/command-delta retention=`95.46%/121.72%/97.85%/75.80%/99.93%`；但 stop planar 从 `0.11746` 增至 `0.18154 m/s`，增量 `0.06409>0.05`，所以 `paired_retention_pass=false`，存在短期 stop regression。最终 gates 为 `source/warmstart/three_batch/training/checkpoint/weight/observation/base_causal/privileged_causal/absolute_control=true`，`process_exit_clean/paired_retention/r002t/r002=false`；分类按优先级为 `three_batch_training_failure`。未晋升 teacher、未替换 model_796、未运行 General/R-001、未启动 R-003/student，也未追加第 4 个 batch。

### 2026-09-01 — R-002U fresh-process evaluator 可重复性与 stop regression 零训练复核

R-002T 后处理现以 required `Train/mean_reward` 的 steps 为唯一 update 集合，并要求 reward/episode length/loss/LR/std/rollout/update timing 在每个 required step 完整存在；optional tag 可有额外 step 或 `null`。最小回归和不可变 TensorBoard/checkpoint 离线重建均退出 0，reward、loss、LR、std、timing 与三个 checkpoint SHA 全部匹配既有记录；这只令 `postprocess_fix_verified=true`，原正式训练命令 `process_exit_clean=false` 不变。

initial/update-1/final×seeds `42/43/44` 加 update-1/42 重复 A/B 共 10 个 evaluator 均为独立 Docker/Isaac 进程、6 env、20 s、physical-flat、DR0、no-noise、零 base/joint 初态扰动、deterministic mean action、`no_grad`、`max_iterations=0`，全部退出码 0。每个进程只加载一个 checkpoint，三个保护 SHA 前后不变，runtime 第一层均为 `S10TeacherFirstLinear`。同 seed 三 checkpoint 首个 action 前的完整 root/joint、height scan、187D actor observation、binary contact、contact force、friction、current/previous action、episode/reset/termination buffers 的 max delta 均为 0，且 action history 全零。update-1/seed-42 A/B 的 stop planar、stop `|wz|`、forward/backward vx、left/right wz 差均为 0，方向和 safety 完全一致。

三 seed 在固定合同下产生相同矩阵：initial/update-1/final stop planar=`0.12637/0.14281/0.12258 m/s`，final stop `|wz|=0.01878`、forward/backward vx=`+0.73529/-0.21712`、turn-left/right wz=`+0.50293/-0.11332`，无 fall/illegal/NaN，绝对门槛全过。final 相对 initial 的 stop delta 三 seed 均为 `-0.003786 m/s`，均值相同；forward/backward/left/right/command-action-delta retention=`99.64%/62.31%/101.78%/105.90%/100.10%`。因此 `stop_retention_multiseed_pass=true`、`stop_regression_confirmed=false`，分类 `single_trace_stop_regression_not_reproduced`。

同一 update-1 的历史 stop planar 为 R-002S `0.10355`、R-002T `0.17115`，R-002U fresh A/B 均为 `0.14281 m/s`。三者 terrain/runtime class/逐 step 固定 command 相同，但 R-002S/T 没有记录完整 first observation、action history 或初始 contact force；R-002S 在同进程 initial rollout 后才评估 update-1，R-002T 更先执行 250-step observation collection，再按 initial→update-1→final 加载。R-002U 没有先前 rollout且 A/B 精确复现，证据支持历史差异来自 evaluator reset/order/history 条件，而不是同一 checkpoint 策略随机变化；既有两条历史 trace 不能单独用于策略归因。

最终 gates：`checkpoint_integrity/postprocess_fix/single_checkpoint_process/initial_state/fresh_process_repeatability/evaluation_process_exit/multiseed_matrix/final_absolute_control/stop_retention/r002u_diagnostic=true`，`stop_regression_confirmed/r002=false`。final 不晋升 teacher；本轮未训练、未 resume/warm-start、未创建 checkpoint、未运行 General/R-001/student/GRU/DAgger/HLC/MuJoCo/U-009/U-010、未连接云端，证据位于 `artifacts/finals/s10_privileged_teacher/r002u/`。

### 2026-09-01 — R-002V 平台与湿滑 privileged conditioning 零训练能力探针

固定 initial/final SHA-256=`3AFE58…FFFF/B4E9CD…F3B4`、seed 12042、DR0/no-noise、20 s、`vx=0.35`，平台以 40/60 env 覆盖 4/6 conditions，湿滑以 20/60 env 覆盖 2/6 conditions；每 condition 10 个配对 spawn offset。四份 accepted evidence 分别来自独立 Docker/Isaac 进程，每进程只加载一个 checkpoint，恢复 `S10TeacherFirstLinear`，actor/action=`187/16`、optimizer state/iteration 前后均为 `0`、PPO transitions 0、退出码 0。R-001/R-002S/T/U 与两个 checkpoint 共 49 个保护文件、`39,623,332` bytes 的 aggregate SHA-256 前后同为 `b54f1d6a…d3c5`。实现期间另有一次 wheel-joint 正则错误在首个 actor step 前退出 1；两份后续发现 batch-shape/paired-baseline 分析错误的湿滑 JSON 已移至 `logs/r002v_preflight/`，均不参与最终 gates，未训练或改写 checkpoint。

平台 initial/final correct-height 的 ascent/traverse/strict segment exit/recovery/gait evidence 全部为 `0/10`；final 相对 initial 的 mean base progress 仅 `+0.009475 m`，mean slowest-wheel progress `+0.015928 m`。final flat-height、misaligned-height、privileged-zero、base-lin-zero 的 mean progress 分别为 `2.11096/2.28444/2.07491/2.28221 m`，correct 为 `2.26229 m`，没有 ablation 能替代严格成功。final flat velocity RMS 与 mean leg action 保持门槛内且无 fall/illegal/NaN，但 wheel-air ratio 从 `0.56130` 增到 `0.58583`，增量 `0.02453>0.02`。因此 height/privileged/base-lin action-effect gates 为 true，`paper_segment_behavior_pass=false`。

湿滑 initial 对 friction `(1.0,1.0)` replacement 的 shared-observation deterministic action RMS 精确为 `0`；final 的 friction/privileged/contact-state/contact-force effect 分别为 `0.0003528/0.0024280/0.0006982/0.0021518`，确认新增输入会改变 actor。final slippery/correct 与 friction-replaced 的 success=`8/10` 对 `6/10`、fall=`0` 对 `1`、mean final displacement=`4.16375` 对 `3.63680 m`，但 body-frame vx error RMS 只从 `0.363902` 降到 `0.361564`，改善 `0.64%<10%`；故不能把较高 success 拼成完整收益通过，`slippery_conditioning_useful_pass=false`。

最终 `checkpoint_integrity/fresh_process/platform_contract/slippery_contract/r002v_probe_complete=true`，`paper_segment_behavior/slippery_conditioning_useful/r002=false`，分类为 `actor_dependence_without_task_benefit`，没有 `privileged_conditioning_harmful` 标记。R-002 仍未完成，final 不晋升、不运行 General、不启动 R-003/student，也不自动追加训练；是否建立 `S10TeacherFirstLinear` resume 合同并做 bounded 10-batch continuation 必须下一轮另行授权。

## 5. 当前执行清单

- [x] 启动本机 Docker GPU 环境并完成最小 smoke。
- [ ] 完成 57D/174D/16D 跨运行时 trace 对齐。
- [x] 注册 `General-Perceptive-Deeprobotics-S10-v0`。
- [x] 混合地形和分类型 curriculum 通过最小测试。
- [x] 本机容量测试并选择 environments 数量。
- [x] 完成第一轮通用 LLC 训练和 held-out 矩阵。
- [x] 完成自制平地/15 cm 路缘的 command-height 条件化探针。
- [x] 统一条件化探针与 held-out 的 15 cm 路缘、初始状态和成功判定。
- [x] 执行 Stage 2 的 100-iteration 门槛并按失败条件停止，未继续 200/400。
- [x] 完成正确图、平地替换图和错位图的严格因果验收；发现连续进展差异，但成功率门槛未通过。
- [x] R-001 无训练诊断已完成并以能力失败关闭；未继续训练或自动修复。
- [x] R-002A：注册 privileged teacher，完成合同检查和本机 `64 env × 2 iterations` 从零 smoke。
- [x] R-002B：完成 evaluator 动态 height slice、唯一 `512 env × 100 iterations` pilot 和三 checkpoint/三种子验收，并按 `optimization_failure` 停止。
- [x] R-002C：完成唯一 `512 env × 50 iterations` full-command 单变量实验和三 checkpoint 验收，并按 `reward_objective_failure` 停止。
- [x] R-002D：完成论文式线速度 reward、对称命令合同、唯一 `512 env × 50 iterations` run 和三 checkpoint 双向验收，并按 `reward_conditioning_failure` 停止。
- [x] R-002E：完成 `init_noise_std 0.2→1.0` 的严格单变量合同、64-env smoke、唯一 `512 env × 50 iterations` 从零 run 和同口径验收；`exploration_effect_pass=true`，但正式进程关闭码、双向 gate 和总 gate 未通过，按 `early_learning_progress_only` 停止。
- [x] R-002F：从 R-002E `model_49` 完整 resume 恰好 100 iterations；线性双向合同通过，yaw/lateral/full 与 General 前置 gate 未通过，按 `linear_converged_yaw_or_lateral_missing` 停止。
- [x] R-002G：完成命令分布、reward margin 与三模型 signed-action 无训练诊断；支持 lateral coverage gap 和 yaw action-pattern failure，不支持 evaluator/decoder 或已充分 wheel signature 下的 stance/dynamics 根因。
- [x] R-002H：完成 yaw reward weight `2→5` 的单变量 full-resume 50-iteration 因果实验；右转单侧增强但左转未响应且后期 stop 回归，按 `linear_regression` 停止。
- [x] R-002I：完成显式 pure-yaw coverage `10%→30%` 的单变量 full-resume 50-iteration 实验；linear 可保留但实际 yaw 未响应，按 `yaw_coverage_nonresponsive` 停止。
- [x] R-002J：历史 resolved 配置证明 R-002A 至 I 已是 direct yaw-rate；所需 heading→rate A/B 不存在，按 fail-fast 在训练前停止并分类为 `heading_rate_mismatch_not_root_cause`。
- [x] R-002K：唯一 `256×1950` scratch smoke 完成 `499,200` transitions 和一次 4×20 PPO update，峰值显存 7055 MiB、退出码 0；仅证明 paper-scale batch 本机可执行，`r002_pass=false`。
- [x] R-002L：从 R-002K `model_0` 完整续训恰好 9 个 paper-scale updates，同一 lineage 累计 `4,992,000` transitions；训练和退出通过，但 early capability 未通过，按 `paper_scale_learning_progress_insufficient` 停止且未自动延长。
- [x] R-002M：从 R-002L 最新 `model_8` 完整续训恰好 10 个 paper-scale updates，同一 lineage 累计 20 updates/`9,984,000` transitions；command/stop 已在 `model_15` 同时形成，但 linear/yaw/early 未通过，按 `paper_scale_command_separation_without_control` 严格停止且不再建议直接追加第三个 10 batch。
- [x] R-002N：从 R-002M `model_17` 完整 resume 唯一可丢弃 batch，记录并重建 80 组 exact KL/LR，完成 499,200 transition command-return/advantage 审计；不计 lineage、不评估或晋升 checkpoint，`r002n_diagnostic_pass=true`、`r002=false`。
- [x] R-002O：从正式 R-002M `model_17` 完整续训恰好 20 个 paper-scale updates，同一 lineage 累计 40 updates/`19,968,000` transitions；新 checkpoint 均安全并通过 command/stop，但同一 checkpoint 的双向 linear/yaw/early 未通过，按 `paper_scale_directional_progress_below_gate` 严格停止。
- [x] R-002P：从 R-002O `model_36` 完整续训恰好 6 个 paper-scale updates，同一 lineage 累计 46 updates/`22,963,200` transitions；未出现同 checkpoint late breakthrough，按 `positive_direction_regression` 严格停止且 General 跳过。
- [x] R-002Q：完成张量镜像与原生 symmetry API 审计；确认严格动力学不对称来自官方资产，未启用 symmetry 或修改 URDF/USD。
- [x] R-002R：完成 model_796 `174D→187D` actor-only 无损 warm-start，保留 `S10TeacherFirstLinear`、fresh critic 与 scratch optimizer。
- [x] R-002S：fresh-process 基线、唯一 499,200-transition PPO update、新列梯度、checkpoint/TensorBoard、同进程 pre/post 六命令 retention 全通过；分类 `warmstart_one_batch_healthy`，未自动追加。
- [x] R-002T：从 model_796 独立完成恰好 3 个 paper-scale updates；新增输入权重和共享真实 observation 因果消融通过，final 绝对六命令控制通过，但正式进程退出与 stop retention 未通过，分类 `three_batch_training_failure`，未重跑或追加。
- [x] R-002U：10 个独立 fresh-process 单 checkpoint evaluator 全退出 0；完整初态与 update-1/42 A/B 可重复性通过，final 三 seed stop delta 均为 `-0.003786 m/s`，分类 `single_trace_stop_regression_not_reproduced`，零训练且不晋升。
- [x] R-002V：平台/湿滑两套零训练 fresh-process 矩阵可信完成；新增输入 action effect 存在，但两类任务收益 gate 均失败，分类 `actor_dependence_without_task_benefit`。
- [x] R-002W：原地恢复 `S10TeacherFirstLinear` 后从 R-002T final 完整 resume，唯一正式 run 新增 7 个 paper batches、累计 10/`4,992,000` transitions；3 个新 checkpoint 全过 flat，固定排序选中 `model_6.pt`，但完整平台/湿滑 task-benefit 均失败，低探索 lineage 冻结。
- [x] R-002X：仅保留 teacher 配置初始 std=1.0 的独立三 batch 单变量完成；合同、训练、退出与唯一候选 flat gate 通过，但 progress 与平台/湿滑 task-benefit 均失败，停止且不建议追加到 10 batches。
- [x] R-002AD：deterministic-mean 零更新診斷的唯一 20-env/1-step smoke 在首個 `alg.act/env.step` 前因 std runtime API 合同錯誤退出 1；未執行正式 rollout，分類 `deterministic_execution_contract_failure`，未取得 std schedule 實驗資格。
- [x] R-002AD retry-1：後續獲明確授權保留原證據後重跑；smoke 在 stochastic `alg.act` 後、mean/`env.step` 前因 TensorDict actor-input 合同錯誤退出 1，正式 rollout 仍未執行。
- [x] R-002AD retry-2：再次獲明確授權後，20×1 smoke 與唯一 256×1950 deterministic-mean 零更新 rollout 全部 runtime 合同通過；terrain type proportion 差 `0.013604>0.01` 令 matched-distribution gate 失敗，分類 `command_terrain_distribution_mismatch`，不得作探索噪聲因果分類。
- [x] R-002AE：既有 stochastic/deterministic rollout 的 terrain-type 標準化 delta=`-0.005269`；240 個 joint 候選 strata 中 115 個 common，stochastic mass coverage=`0.940640`，joint delta=`-0.014234`。deterministic feasible type/curb type 均為 0，分類 `deterministic_mean_multi_axis_failure`；sampled noise 非共同根因，不取得 std schedule 實驗資格。
- [x] R-002AF：command-normalized xy reward 合同與 20×1 smoke 通過；唯一 `256×1950` batch 完成 1 次 PPO update並產生可載入 finite checkpoint，但後處理錯誤令正式進程退出 1。flat matrix 無 fall/illegal/NaN，stop planar 增量 `+0.058562 m/s`，六個 xy command 平均 relative-error RMS 只改善 `2.513%`，左右 lateral 方向皆錯且 `|vy|<0.05`。分類 `relative_reward_training_failure`，不追加 batch。
- [ ] R-002：R-002T/U/V/W/X 均不构成 teacher 完成；lateral、复杂地形、R-001 同类切换和分类型 held-out 仍未验收，R-003 不得启动。
- [ ] teacher 通过后，再用 DAgger 训练 GRU student。
- [ ] 完成比赛 MuJoCo 分段、多 seed 验收。
- [x] 导出首个决赛 ONNX 候选。
- [ ] U-009 通过后再启动 U-010 部署 release。
- [ ] 接入并标定真实 LiDAR 高度图。
- [ ] GRU LLC 和真实高度图稳定、赛场导航需求明确后，再决定是否训练 HLC。

### 2026-09-01 — R-002W 完整 resume 到累计 10 个 warm-start batches

- 零 update preflight 对固定 R-002T `model_2.pt`（SHA-256 `b4e9cd…f3b4`）恢复 actor/critic/optimizer/iteration=2/std/LR，第一层 runtime class 为 `S10TeacherFirstLinear`；4096 条固定 187D observation 的 CPU/CUDA deterministic action RMS、max diff 与 std max diff 均为 0，无 PPO transition 或新 checkpoint。
- 唯一正式 run `2026-09-01_04-41-41_finals-r002w-warmstart-continue-to10-seed42` 退出 0，新增 7 updates/`3,494,400` transitions，lineage 累计 10/`4,992,000`；rollout/update/total=`1569.232/13.529/1677.166 s`，峰值/总显存=`6653/8188 MiB`。新 checkpoint 为 `model_3/6/8.pt`，均 finite 且 optimizer state entries=17。
- source 与 3 个新 checkpoint 的六命令 flat gate 全过。平台 correct-height probe 三者 ascent/strict-exit/recovery 均为 0；slippery useful gate 均未过。固定排序以 success 差选择 `model_6.pt`（SHA-256 `36f487…c4fd`）为唯一候选。
- `model_6` 完整平台矩阵的 correct ascent/traverse/strict-exit/recovery/gait 均为 `0/10`，flat wheel-air regression 未过；完整湿滑矩阵 correct/replaced success=`8/10` 对 `7/10`，但 vx RMS=`0.349859/0.343044`，未达到至少 10% 改善。`task_benefit/r002w/r002=false`，分类 `ten_batch_actor_dependence_without_task_benefit`；不晋升 teacher，不追加第 11 个 batch。

### 2026-09-01 — R-002X 高探索独立三 batch 单变量

- `warmstart_s10_teacher_actor(copy_policy_std=False)` 只保留 teacher 配置的 log-std=0/std=1.0；默认仍复制 model_796 std。preflight 中 high/low actor 仅 `distribution.log_std_param` 不同，其余 tensor bitwise equal；CPU/CUDA 各 4096×187D deterministic mean RMS/max 均为 0，sample residual RMS=`0.998431/0.206591`、比例 `4.8329×`，fresh critic、empty optimizer、iteration 0 且无 env.step/PPO/checkpoint。
- 唯一正式 run `2026-09-01_09-31-46_finals-r002x-warmstart-std1-short3-seed42` 完成 `3×256×1950=1,497,600` transitions，Docker `die` event exit code 0；rollout/update/total=`699.664/6.473/775.468 s`，峰值/总显存=`6983/8188 MiB`。`model_0/1/2.pt` 分别对应 update 1/2/3，全部 finite、optimizer state entries=17。
- 9 个 fresh-process checkpoint probes 全部退出 0。update 1/3 只因 backward retention 低于 70% 被 flat gate 排除；update 2 全部 flat absolute/safety/retention gate 通过，按预先字典序成为唯一候选，SHA-256=`084da889…c5a5f`。
- 候选平台 correct 的 ascent/traverse/strict-exit/recovery/gait 均为 `0/10`，base/slowest-wheel progress=`2.25549/2.32418 m`，相对 R-002V final 为 `-0.00679/-0.04616 m`；flat regression 全过。湿滑 correct/replaced success=`4/10` 对 `2/10`、fall=`0/0`，但 success advantage 只有 `2/10`，vx RMS=`0.374161/0.375525`，改善仅 `0.36%`，未达 10%。
- gates 为 `contract/training-body/process-exit/candidate-flat=true`，`exploration-progress/paper-segment/slippery-useful/task-benefit/r002x/r002=false`；唯一分类 `high_exploration_without_task_benefit`。本轮不追加 batch、不运行 General/R-003/MuJoCo/release；下一步只建议另行授权 terrain/reward learning-signal audit，不建议授权该高探索 lineage 累积到 10 batches。

### 2026-09-01 — R-002Y terrain/reward learning-signal audit 合同失败并严格停止

- 固定 R-002X `model_1.pt` SHA-256=`084da889…c5a5f`，`S10TeacherFirstLinear`、actor、critic、optimizer、iteration=1、adaptive LR=`0.0003375`、policy std 与 17 个 optimizer Parameter ownership 全部精确恢复，`resume_contract_pass=true`。
- 唯一正式命令创建 `2026-09-01_10-50-39_finals-r002y-terrain-reward-signal-audit-seed42`，但 instrumentation 在第一个 audited actor call 读取当前 Isaac Lab 不存在的 `RayCasterData.ray_starts_w`，于首个 `env.step`、storage transition、reward、PPO update 和 checkpoint 写入前退出 1；transitions=`0/499,200`。
- 按“一次正式 diagnostic run”约束不重跑。除 resume 外全部 audit-completion gate 为 false，`process_exit_clean/r002y_diagnostic/r002=false`，唯一主分类 `terrain_reward_audit_contract_failure`；terrain/command/curb/curriculum/slippery 表均明确为 `null`/不可用，没有补零或推断。
- instrumentation 已改为直接使用已对齐 187D observation 的 `60:177` 高度扫描，不再依赖不存在的 runtime 字段；纯函数与既有 resume/runtime 回归共 12 项通过，但本轮不以修复后的静态测试替代正式 rollout。没有生成、评估、晋升或 resume 任何 diagnostic checkpoint，也未修改 reward、terrain、curriculum、command、PPO 或策略能力。

### 2026-09-01 — R-002Z recorder runtime smoke 通過，正式 audit 未獲准

- 在不改 reward、terrain、command、curriculum、PPO、policy 或 evaluator threshold 的前提下，現有 R-002Y recorder 以 `audit_id/output_dir/run_name/summary` 最小參數化供 R-002Z 共用；R-002Y 既有十份 JSON、run directory、分類與結論未改寫。
- 唯一 Phase-A run `2026-09-01_11-15-38_finals-r002z-recorder-runtime-smoke-seed42` 以固定 R-002X `model_1.pt` 完整恢復 `S10TeacherFirstLinear`、actor/critic/optimizer/iteration/std/LR 與 17 個 optimizer Parameter ownership，執行恰好 `1×20=20` 個 transition，Docker 退出碼 0。真實路徑依序經過 `runner.alg.act → recorder pre → env.step → reward_manager.compute → recorder post/finish`；所有必要 row 為 `1×20`，reward accounting、terrain geometry、finite 與 action shape 均通過，`pending=false`。
- ObservationManager runtime 證明 actor observation 為 187D、active term `height_scan`、slice `[60,177)`、117D、reshape `13×9`，corruption/noise 關閉；recorder 使用 actor observation 的相對高度、未修改 observation、未讀 `ray_starts_w`，forward height delta finite。這個 smoke 沒有 PPO storage insertion、return/advantage、optimizer step、checkpoint 或 TensorBoard scalar。
- `recorder_runtime_smoke_pass=true`，但 Phase-B 明定還要驗證 `runtime_smoke.json` 的 SHA-256 未改；專案指令同時禁止重新計算 SHA-256，因此沒有以 bytes/mtime 冒充該 gate，正式 run 數為 0。主分類記為 `terrain_reward_audit_contract_failure`，`r002z_diagnostic/r002=false`；沒有 terrain/curb/reward/curriculum/slippery 科學結論，也沒有啟動能力訓練。

### 2026-09-01 — R-002Z Phase B 後續獲明確授權並完成唯一正式 audit

- 使用者後續明確指示忽略先前 SHA 阻塞並直接執行 Phase B；唯一正式 run `2026-09-01_11-55-45_finals-r002z-terrain-reward-signal-audit-seed42` 完成 `1950×256=499,200` transitions、1 次 PPO update，Docker exit code 0，沒有重跑。外層 exit finalizer 只用實際退出碼補齊 `process_exit_clean`、checkpoint 診斷標記和 history-after manifest，沒有改寫 rollout 數據。
- 所有固定診斷 gate 均為 true，包含 runtime smoke、resume、rollout、storage alignment、reward accounting、terrain geometry、height observation、四類 audit complete 與 clean exit；`r002z_diagnostic_pass=true`，固定 `r002_pass=false`。正式 checkpoint 標記為 `diagnostic_only=true/evaluatable=false/promotable=false/resume_allowed=false/source_audit_id=r002z`，未評估、未晉升、未 resume。
- runtime terrain exposure 與配置一致：single-curb=`14.84375%`、slippery=`10.15625%`；curb 188 episodes 中 toward/reachable/preview/edge/lift/ascent/traverse/strict-exit=`75/44/29/30/20/0/0/1`，四個 coverage gate 全過。forward-progress 相對 stall 的 raw reward/return/advantage gap=`+0.03539/+0.49166/+0.69125`，但 lift 相對 no-lift 為 `-0.01025/-0.05575/-0.09512`，所以唯一主分類為 `curb_reward_advantage_misaligned`。
- curriculum 的 curb official-success/strict-traverse confusion=`0/4/1/145`（success+strict/success-no-strict/failure+strict/failure-no-strict），`curb_curriculum_semantics_pass=false`；但它在固定分類順序中晚於 lift reward/advantage misalignment。slippery 有 `50,700` transitions，matched nonzero-command 每側 `24,709`，摩擦 observation 100% 正確，低誤差組的 reward/return/advantage gap=`+0.03559/+0.20689/+0.31133`，slippery alignment=true。
- reward-manager raw 與 weighted term sum 最大誤差 `1.812e-6`，timeout-bootstrap storage reconstruction 最大誤差 `3.994e-8`，993 個 timeout 正確分帳。80 組 PPO KL/LR 全 finite 且重建一致，KL median/max=`0.012858/0.016237`，LR 只由 `0.0003375` 升一次至 `0.00050625`。本輪嚴格停止，沒有修改訓練配置或啟動能力訓練；唯一下一個單變量只討論一個 task-reward variable。
### 2026-09-01 — R-002AA curb-conditioned axle-clearance-progress reward

- 本輪是 S10/比賽 adaptation 實驗，不是論文原始 LLC reward 的精確復現。唯一新增 task term 為 `5 * I[curb type 14:17, cmd_vx>0.10, front axle x in 0.65:1.50 m, front axle above rear, actual_vx>0] * clip((front_z-rear_z)/0.08,0,1) * clip(actual_vx/max(cmd_vx,0.10),0,1)`；RewardManager `dt=0.02` 後上限 `+0.1/step`。普通 Teacher 配置保持 term=`None`，未啟用 `eligible_step_success_bonus`。
- Phase A 通過：11 項純 tensor contract、相關 14 tests、固定 model_1 完整 resume 的唯一 20-env/1-step smoke 全過；reward accounting max error=`2.97e-8`，storage/optimizer/actor/critic 不變，無 PPO rollout/update/checkpoint/TensorBoard，Docker exit 0。
- 唯一正式 run `2026-09-01_12-28-07_finals-r002aa-curb-clearance-reward5-onebatch-seed42` 完成 `256×1950=499,200` transitions、1 PPO update/80 optimizer steps，Docker exit 0、wall=`319.281 s`、iteration time=`229.96 s`，GPU RTX 4060 Laptop 8188 MiB。candidate SHA-256=`7589315e…b63f6`，不是 diagnostic-only。
- rollout exposure/funnel 與 R-002Z 對齊：curb exposure=`14.84375%`，188 episodes，toward/reachable/preview/edge/lift=`75/44/29/30/20`，lift/no-lift transitions=`654/6678`。lift-minus-no-lift 的 original/new/final raw/return/advantage gap=`-0.010249/+0.012465/+0.002216/+0.081470/+0.110940`；non-curb 與 stationary/backward contribution 精確為 0，selectivity 與 signal flip gate 均通過。
- Fresh-process deterministic DR0/no-noise evaluator 顯示 candidate flat absolute gates 與相對 model_2 retention 通過，但 turn-right `|wz|=0.148794` 低於 model_1 70% retention 門檻 `0.158278`，故 `candidate_flat_control_pass=false`。平台 correct ascent=`0/10`、slowest-wheel progress=`2.327164 m`，相對 model_1/model_2 為 `-0.017594/-0.018878 m`，early 與 strict paper segment gate 均失敗；slippery retention 通過。
- 依固定優先序唯一分類為 `curb_reward_flat_regression`；`r002aa_pass=false`、`r002_pass=false`。candidate 棄用，不替換 model_796 或任何歷史基線，不追加 batch、不改 weight、不改 curriculum、不進 General。

### 2026-09-01 — R-002AB 論文式 MC terrain filtering 零更新診斷

- 唯一 runtime source 為 R-002W `model_6.pt`，SHA-256=`36f48760…c4fd`；完整恢復 `S10TeacherFirstLinear`、actor/critic/optimizer、iteration=6、LR=`0.00011390625` 與 checkpoint policy std mean/min/max=`0.206861/0.199410/0.213513`。它只作 diagnostic source，不晉升、不替換 model_796，也不改寫 R-002W/R-002AA/R-002Z 結論。
- Phase A 只讀 R-002Z `rollout_events.npz`，以 post-step body-frame xy velocity 重算得到 eligible=`267906`、overall=`0.067583406120`；七類 flat/random/ramps/stairs/curbs/slippery/narrow=`0.070139009056/0.072490706320/0.051986900126/0.052994624423/0.075155250282/0.082102753423/0.076458752515`，forward-only curb（`vx>0.10, |vy|<0.10`）=`0.101631609986`，全部在 `1e-8` 內通過。
- 唯一正式本機 Docker run `2026-09-01_13-57-45_finals-r002ab-paper-mc-zero-update-seed42` 完成 `1950×256=499,200` stochastic transitions，Docker `die` exit code 0。PPO update/optimizer step/checkpoint write/TensorBoard training scalar 均為 0，storage step 保持 0，actor/critic/optimizer/source hash 均不變；DR0、observation corruption/noise 關閉。
- `t_l/t_h=0.20/0.80`，provenance 固定為 `existing_s10_curriculum_adaptation_not_paper_value`，未按結果搜索。完整 20×10=200 parameter cells 中，20 個 level-0 cells 樣本充足且全為 `hard`，其餘 180 cells 為 `insufficient`；feasible/easy 均為 0。三個 curb level-0 score=`0.125119/0.096042/0.064897`，亦全為 hard，因此 `mc_band_nonempty_pass=false`、`curb_mc_band_pass=false`。
- curb funnel toward/reachable/preview/edge/lift/ascent/traverse/strict-exit=`52/36/31/35/12/0/0/2`，固定 coverage gate 通過。current curriculum 對照共 571 個 completed moving episodes、distance>4m success=67；curb 為 87/10，strict traverse=2，confusion=`2/8/0/77`（distance success+strict/success-no-strict/failure+strict/failure-no-strict）。
- gates：`source_integrity/paper_mc_formula/offline_replay/source_resume_exact/zero_update/rollout/process_exit/storage_alignment/parameter_matrix_complete/sample_adequacy/curb_coverage/current_curriculum_gap_complete/r002ab_diagnostic=true`；`mc_band_nonempty/curb_mc_band/mc_training_ready/r002=false`。唯一主分類 `mc_band_empty`；診斷可信完成但不具備下一輪一個 MC curriculum batch 的討論資格，本輪未修改或啟用 curriculum、reward、PPO 或任何能力訓練。

### 2026-09-01 — R-002AC 既有 rollout command-axis／速度／episode-age 離線歸因

- 唯一輸入為 R-002AB `runtime_rollout.npz`；分析前後 size=`175,156,427` bytes、mtime UTC=`2026-09-01T14:01:29.827093Z`、SHA-256=`f99ed073…0db7` 完全一致。未複製或重建 NPZ，也未讀 R-002AA candidate、checkpoint 或其他 evaluator 結果。
- 直接復用 R-002AB `_mc_arrays/_wilson/terrain_category_ids`。eligible=`277,108`、success=`22,739`、overall MC=`0.082058258874`；全部 18 個固定 count/score anchors 在 `1e-8` 內通過，command/speed/episode-age 互斥 partition count 分別完整回合 eligible，全部衍生值 finite。
- command-axis：near-longitudinal `31,693/0.142271`，lateral-dominant `23,317/0.015139`，mixed `222,098/0.080491`；forward-clean `15,504/0.200980`，backward-clean `10,747/0.102261`，longitudinal-dominant `175,073/0.112713`，lateral-rich `146,973/0.048240`。near 對 lateral-dominant 的 y_ok 為 `0.566024/0.066561`，支持 lateral bottleneck；near 與 backward 低於固定 longitudinal gate，也支持 longitudinal bottleneck。
- speed MC 依序為 `[0.10,0.25)=0.032027`、`[0.25,0.50)=0.054442`、`[0.50,0.75)=0.086100`、`[0.75,+inf)=0.118461`，最高減最低=`0.086434`，支持低速相對誤差 bottleneck。episode `[0,25)=0.031157`，排除前 25 steps 後為 `0.084864`，只改善 `0.002805<0.05`，不支持 burn-in artifact。
- level-0 20 types 的 all-eligible partition 均樣本充分；near-longitudinal 只有 types `7/8/10/12/16` 達 2,000 樣本。curb types `14/15/16` 的 near 分別為 `1,002/0.115768`、`1,503/0.065868`、`2,497/0.096916`，只有 type 16 樣本充分但不在 feasible band；curb aggregate near=`5,002/0.091363`，不得代替三個 parameter cell。
- gates 除 `burnin_artifact_supported/curb_longitudinal_mc_ready/single_training_variable_ready_pass/r002_pass=false` 外，完整性與三個 command bottleneck gates 均為 true。因 lateral、longitudinal、low-speed 同時成立，唯一分類為 `multi_axis_velocity_tracking_failure`；R-002AB `mc_band_empty` 不變，沒有資格選擇單一訓練變量。本輪只產生五份 JSON、單一離線腳本與 partition completeness 測試，未啟動 Docker/Isaac、policy/checkpoint、訓練或後續階段。

### 2026-09-01 — R-002AD deterministic-mean smoke 合同失敗並停止

- 固定 R-002W `model_6.pt` 與 R-002AB `runtime_rollout.npz` 的 SHA-256 分別精確為 `36f48760…c4fd`、`f99ed073…0db7`；R-002AC 固定 anchors 全在 `1e-8` 內通過。唯一 smoke process 建立 20-env DR0/no-noise runtime，完整 resume 與 `S10TeacherFirstLinear` 已通過。
- smoke 在 `_state()` 讀取不存在的 `MLPModel.std` 時退出 1；當前 RSL-RL std state 實際位於 `actor.distribution.log_std_param`。失敗點早於首個 `runner.alg.act(obs)` 與 `env.step()`，所以 completed steps/transitions=`0/0`，executed-action、source-state 前後與 process-clean 合同未完成。
- 依「smoke 失敗禁止正式 rollout」合同，沒有重跑 smoke，也沒有執行 256×1950 rollout；因此沒有 `deterministic_rollout.npz`、分布匹配、deterministic MC、terrain/curb 對照或探索噪聲因果分類。唯一主分類為 `deterministic_execution_contract_failure`，readiness/diagnostic gates 均為 false，`r002=false`。
- deterministic fixed-command gate 與 full-distribution deterministic MC 不同：前者只檢查少量固定命令下的 policy mean，後者要求 stochastic `alg.act` RNG/value 路徑仍運行，以 mean 驅動完整隨機 command/terrain 閉環並重算 matched distribution。後者即使成功也不是 exact paired trajectory，因 deterministic physics 會改變 termination/reset 時刻。
- 本輪無法判定 sampled noise 是否是 lateral、longitudinal、low-speed 的共同根因，也未取得單一 std schedule 實驗資格。未執行 PPO update/training、std/reward/command/terrain/curriculum 修改、checkpoint create/promote、General/R-001/R-003、MuJoCo、release、雲端、stage 或 commit。

### 2026-09-02 — R-002AD retry-1 再次停在 runtime intervention 合同

- 使用者明確授權保留原 `r002ad/` failure artifacts，另以 `r002ad_retry1/` 與新 run name 重跑一次 smoke；這項授權只解除原「不得第二次 smoke」邊界，不放寬 training、雲端、子代理或正式 rollout 前置 gate。
- retry-1 已修正 std 位置為 `actor.distribution.log_std_param`，source/baseline SHA-256、固定 anchors、完整 resume 與 `S10TeacherFirstLinear` 再次通過。第一個 stochastic `runner.alg.act(obs)` 已成功，sample/value/RNG 路徑因此被消耗。
- 隨後直接執行 `actor.mlp(obs)` 時，`obs` 是包含 policy/critic groups 的 `TensorDict`，而 MLP 需要 187D policy tensor，於 mean action 完成前觸發 `TypeError`。正確同 observation 來源是 `runner.alg.transition.observations["policy"]`；`env.step()` 未被呼叫，completed physics transitions 仍為 0，process exit=1。
- retry-1 smoke 失敗後未再重跑，也未啟動 256×1950 正式 rollout。唯一主分類仍為 `deterministic_execution_contract_failure`；deterministic/distribution/terrain/curb MC unavailable，sampled noise 共同根因與 mean-policy multi-axis 能力均不可分類，std schedule 資格仍為 false。
- 靜態實作與 executed-action 測試已改用 transition policy observation，`py_compile` 與 3 tests 通過；這些不替代失敗的 Isaac runtime smoke。沒有 PPO update/training、checkpoint、配置修改、stage 或 commit。

### 2026-09-02 — R-002AD retry-2 runtime 成功但 matched distribution 失敗

- 使用者再次明確授權後，以新 `r002ad_retry2/` 與新 run names 保留前兩次 failure evidence。唯一 20-env/1-step smoke 退出 0：`S10TeacherFirstLinear` 與 source resume 精確，executed/mean max diff=`0`、sampled/mean max diff=`0.632239`；observation、actor/critic/optimizer、iteration、LR、log-std/std、storage step、source hash 均不變，無 checkpoint/TensorBoard。
- smoke 通過後，唯一正式 run `2026-09-01_16-13-56_finals-r002ad-retry2-deterministic-mean-zero-update-seed42` 完成 `1950×256=499,200` transitions 並退出 0。每步仍執行 stochastic `alg.act`，但 physics 只接收 deterministic mean；formal executed/mean max diff=`0`、sampled/mean max diff=`1.180940`。PPO update/optimizer step/storage insertion/checkpoint write/TensorBoard scalar 均為 0，actor/critic/optimizer/iteration/LR/std/source 均不變。
- 本 A/B 是 matched-distribution 設計，不是 exact paired trajectory；deterministic physics 改變 termination/reset 時刻。command partition max diff=`0.009676≤0.02`、speed-bin max diff=`0.017907≤0.02`，20 個 level-0 terrain types 兩側均至少 2,000 eligible transitions；但 terrain type proportion max diff=`0.013604>0.01`（type 8），故 `command_terrain_distribution_match_pass=false`。
- raw MC 僅作未通過分布合同的描述：overall stochastic/deterministic=`0.082058/0.075175`（delta `-0.006883`）；near-longitudinal=`0.142271/0.149448`、backward-clean=`0.102261/0.147109`、lateral-dominant=`0.015139/0.021759`、low-speed=`0.032027/0.039007`。固定 deterministic-effect gate=false；四項 deterministic raw score 均低於 0.20，使 raw `mean_policy_multi_axis_failure_supported=true`，但分布 gate 失敗後不得把它升格為因果分類。
- 20 個 deterministic level-0 cells score 皆低於 0.20，curb 14/15/16=`0.061503/0.071171/0.060253`，aggregate=`0.063678`；`deterministic_mc_band_nonempty/deterministic_curb_band=false`。唯一主分類按優先序為 `command_terrain_distribution_mismatch`；`r002ad_diagnostic/single_training_variable_ready/r002=false`，未取得 std schedule 實驗資格，也未執行任何訓練或後續階段。

### 2026-09-02 — R-002AF command-normalized xy reward 單 batch

- reward 合同與唯一 20-env/1-step smoke 全通過：`||command_xy||<0.10` 保留 `2exp(-||velocity_xy||²/0.5)`，其餘使用 normalized relative error 與 clipped projection；resolved xy weight=`5`，yaw 與其他配置不變，reward finite，零 PPO update/checkpoint write。
- 唯一正式 run `2026-09-02_03-06-16_finals-r002af-relative-xy-reward-onebatch-seed42` 從 R-002W `model_6.pt` 完整 resume，完成 `499,200` transitions、1 update/80 optimizer steps；rollout/update=`224.683/2.485 s`，mean reward/episode length=`81.303/488.180`，checkpoint 可載入且 finite。新增 completion check 錯把 RSL resume 後仍為 6 的 iteration 編號要求成 7，故程序在已完成訓練後退出 1；未重跑。
- source/candidate 各用一個 fresh process 完成 deterministic-mean physical-flat 9×3×20 s matrix，兩進程均退出 0且無 fall/illegal/NaN。candidate stop planar 比 source 增加 `0.058562 m/s`；forward/backward/left-yaw/right-yaw retention=`0.985/1.217/0.995/1.015`，flat retention仍失敗。
- 六個 xy command 的平均 relative-error RMS=`1.282590→1.250358`，只改善 `2.513%`；candidate lateral-left/right vy=`-0.002361/+0.015947 m/s`，方向皆錯且幅度未達 `0.05 m/s`。固定優先序先命中 `relative_reward_training_failure`；`r002af_pass=false`、`r002_pass=false`，不追加 batch 或 terrain curriculum。
