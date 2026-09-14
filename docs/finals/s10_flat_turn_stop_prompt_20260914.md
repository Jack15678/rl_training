# 新对话执行：S10 对角转向与主动停车续训

在 `D:/Desktop/Code/rl_training` 处理这轮平地训练。先读AGENTS.md、`docs/finals/s10_flat_turn_stop_20260914.md`及Native1000结果报告。本轮代码已由安排对话准备；按交接检查结果决定是否需要补充零PPO验证，不把准备检查算作训练。

## 已授权范围

- 当前服务器 `paratera-rl-new`，4096环境，唯一续训链，**追加1000次**后评估并交付，累计从1000到2000；原5000累计上限不表示本阶段自动跑满。
- 从以下指定checkpoint完整恢复actor、critic、探索分布和optimizer；不重置为model0或std1，不加载任何R2/R3研究模型。仿真状态和奖励阶段缓冲新建。
- 不用子代理；新增A/B测试前先询问用户有没有必要，不擅自分支训练。不连接实机，不修改官方部署文件，不停止其他任务。

本地源checkpoint：
`artifacts/s10_flat_m20_native_20260914/run_20260914_1935/logs/rsl_rl/s10_flat_m20_native_20260914/2026-09-14_03-39-08_native1000/model_999.pt`

服务器旧实验中相同文件：
`/data/rl_training/experiments/s10_flat_m20_native_20260914_1935/logs/rsl_rl/s10_flat_m20_native_20260914/2026-09-14_03-39-08_native1000/model_999.pt`

## 开训前：同步与零PPO检查

以本地当前工作区（含未提交文件）建立服务器独立正式目录；不要直接在服务器主目录或旧实验目录开训。完整传入source/scripts、包元数据、compose、S10资产、本轮文档和AGENTS.md，补齐模型子模块导入依赖，复用已有缓存和镜像。代码目录从干净目录建立，不向旧代码树叠加覆盖。核对相对路径集合及文件内容，包含官方模型和本轮源checkpoint；保存清单，处理缺失、不同和多余代码。确认容器实际挂载、工作目录及Python加载路径来自本轮正式目录。冻结后不要在运行中同步源码。

复用镜像 `rl-training:isaaclab-2.3.2`；准备目录为 `/data/rl_training/experiments/s10_flat_turn_stop_20260914_check`，仅供检查证据与缓存复用，不充当与本地自动同步的正式目录。检查本地 `artifacts/s10_flat_turn_stop_20260914/preparation/`。若实际训练相关源码、资产或镜像有变化，先查明并做必要检查；文档变化不需要重复GPU步骤。

最小检查入口（把指定源checkpoint放到本轮 `inputs/model_999.pt`）：

```text
scripts/reinforcement_learning/rsl_rl/test_s10_flat_turn_stop.py --isaac --headless --num_envs 32 --steps 1100 --checkpoint inputs/model_999.pt --output runs/turn_stop_check.json
```

必须确认新奖励管理器实际加载、gait_level仍0但对角奖励可生效、接口57/60/16、动作顺序正确、完整checkpoint恢复证据通过。零指令且实际速度非零时机身/轮速惩罚必须已生效，旧三项腿姿态惩罚必须退出。奖励合成序列检查要通过，不能用当前未学会抬腿的策略奖励为0来判定新项失效，也不能把合成测试通过当作已学会步态。

2.5ms执行器稳定性沿用已有证据并核对本轮PD/限扭/资产是否相同；若实际接入出现类似旧5ms的轮速/力矩高频振荡，停止查明，不能仅以“无NaN”放行。仅做必要检查，不重跑历史多轮诊断或另开训练smoke。

## 冻结配方与训练

新任务 `Flat-TurnStop-57D-Deeprobotics-S10-v0`。按设计文档启用实际离地＋对角支撑＋真实交换并结合yaw跟踪的独立奖励；零指令用三轴门控，主动制动/保持、实际轮速、轻量最坏关节超差。连续位移惩罚从停车请求开始，不要求已经停住。不得改成惩罚轮速目标、锁轮或强制关节站回默认角度。

保持M20噪声/随机化、航向、命令分布、跟踪尺度/权重和adaptive PPO；S10用2.5ms×8、0–2子步延迟。全局gait_level不设1，不重新启用旧转向滑动/air-time/对称项，不新增参考、BC、保留损失或第三轮KL停止规则。明确记录这次属于S10适配配方，不再称完整原生M20。

明确区分训练命令范围与验收档位：训练前后速度 `vx∈[-2,2] m/s`、侧移 `vy∈[-1,1] m/s`、偏航速度范围 `wz∈[-2,2] rad/s`，本轮继续保留这些范围。原严格矩阵的前后核心档位最高±1m/s，另有+2m/s前进回归；不能据此写成训练最高只有1m/s。单列+2m/s的目标速度、实际速度及停车表现，不把指令达到2m/s等同于实际已经跟随到2m/s。

在本轮容器 `/workspace/rl_training` 中运行：

```text
scripts/reinforcement_learning/rsl_rl/train.py --headless --task Flat-TurnStop-57D-Deeprobotics-S10-v0 --num_envs 4096 --seed 42 --resume --checkpoint /workspace/rl_training/inputs/model_999.pt --max_iterations 1000 --run_name native1000_turn_stop_add1000
```

使用已有cached_assets资源路径；只允许额外关闭天空HDR/命令调试箭头等显示项，不借此关闭训练随机化。PowerShell向SSH传脚本时清除CR。

开训前检查落盘的配置与恢复记录：next_iteration=1000，actor/critic/std/optimizer与源文件逐张量一致，实际LR从optimizer恢复。算法模板的初始std1/lr1e-3不等于本次恢复值。每100新增更新保存；`ppo_telemetry.jsonl`的stage_updates和checkpoint_index区分新增/累计次数，最终新增1000、累计2000。非有限数值或运行错误要保留现场并报告，不静默调配方后继续算同次实验。

## 阶段验收与交付

1. 对指定Native1000起点及累计2000候选，在新任务相同2.5ms名义条件各做一次原30×10严格矩阵，使用play.py的 `--s10_flat_eval --flat_acceptance`。前后、侧移、转向分别报告目标/实际三轴速度、RMSE和跨轴误差；不能复用旧5ms官方0分作为正常基线。
2. 同时读取`.behavior.npz`，独立报告每方向的双轮真实离地、对角支撑和交换次数，排除同侧抬腿、只抬一轮、全腾空、一直悬同一组，以及抬腿却不转向。按明确的物理门槛统计，不只报告训练reward。运动跟踪本身必须通过，步态次数不能替代速度要求。
3. 停车保留原2秒制动后5秒锚点保持判据；额外报告每个轮子的实际速度P95（初步门槛0.25rad/s）、实际/目标轮速、腿最大超差。非零目标本身不算失败。复用 `s10_flat_m20_round3_long_eval.py`，但传本轮新任务名和checkpoint，评估连续30秒保持及六方向再启动；不载入第三轮奖励/训练协议。必要的原生扰动停车样本单列，不能把名义通过写成已抗外扰。
4. 检查学习曲线、分组实际奖励、KL/LR/std，以及turn_stop_sums中的停车残速/实际轮速、累计位移和真实对角交换。奖励门控使用物理死区，旧command_groups使用精确零分类，报告时区分两种计数。不得仅按总奖励或“看起来不抖”判断成功。
5. 交付全部100次保存点、配置/恢复/版本证据、原始评估、少量固定原速视频，覆盖双向转向、前后回归、侧移、刹停/保持/再启动。研究ONNX用真实观测验证，与行为资格分开。更新development_progress.md、development_experience.md和本轮结果，报告新增/累计PPO及资源；退出本任务容器。完成新增1000后先交付，不自动追加。
