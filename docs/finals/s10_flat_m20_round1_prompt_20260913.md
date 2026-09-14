# S10 平地 M20 基准：首轮训练交接 prompt

直接执行 S10 平地基础步态第一轮训练。已授权在云服务器 `paratera-rl-new` 使用 **4096 个并行环境 × 800 次 PPO 更新**，单组 seed42。项目本机目录 `D:/Desktop/Code/rl_training`，服务器项目 `/data/rl_training`。不使用子代理。

## 目标与已有改动

目标是前进、后退、左右侧移、左右转向都能跟随指令，零指令不漂移，并能完成运动到停止及指令切换。基准采用 M20 奖励/PPO 配方与 S10 模型适配，不使用实录参考动作、软参考奖励、行为保持或模仿损失。

先读 `AGENTS.md`、`docs/finals/training_plan_flat.md` 顶部最新约定、`docs/finals/development_progress.md`。已有新任务 **`Flat-M20-57D-Deeprobotics-S10-v0`**，环境和 PPO 配置位于：

`source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_s10/flat_m20_env_cfg.py`

它直接继承 M20，不经过高台阶／楼梯／General 配置。已有 `play.py` 严格平地评估入口支持该任务。旧任务与研究结果用于对照，不覆盖。

## 本轮冻结配置

- 从官方 `pretrained/s10/policy.onnx` 的 **model0 Actor** 重新开始；Critic、optimizer、探索分布和 iteration 新建。禁止用 E500、停车候选或旧模型作为本轮起点。
- 正式规模 4096，800 次 PPO；24 步/更新，共 78,643,200 个环境转移。小规模接入测试不替代正式规模，不擅自改成 128/256。若实际资源不足，先记录显存/报错等原因，不无声缩减。
- M20 PPO：初始 std=1.0，初始 lr=1e-3，adaptive，desired_KL=.01；5 epochs、4 minibatches；gamma=.99、lambda=.95、clip=.2、entropy=.003；MLP 512/256/128、ELU。不要把初始 lr 写成整个训练恒定的 lr。
- S10：57D Actor、60D Critic、16D action；原关节顺序、腿/轮动作缩放、模型、PD 和限扭。物理步长 .0025 s，decimation=8，策略 50 Hz。
- 使用 M20 指数跟踪奖励（XY +5、yaw +3），保留转向离地 +50、转向支撑状态 +2、接触占空比对称 +15、转向滑动 -2，以及其原正则权重。不叠加旧 E/F Huber、额外机身零速和轮速代价。保留 S10 已验证的纯转向静止误判修复及纯侧移/转向髋 X 门控。
- 本轮适配明确为：物理平面；不使用高度图 Actor，Critic 也移除高度图，但保留供姿态奖励使用的机身下方扫描；地形/速度/奖励课程关闭，奖励 gait_level 系数显式为1。
- 名义物理、名义初态，关闭质量/摩擦/惯性/质心/增益随机化、推扰、观测噪声和执行器延迟；PPO 动作探索保持开启。保留机身接触/坏姿态终止。不要把本轮写成带完整随机化的原版 M20 复现。
- 命令每10秒重采样，episode20秒；vx ±2 m/s、vy ±1 m/s、yaw ±2 rad/s。保留 M20 特殊采样比例：零指令20%、纯侧移2%、纯前后2%、纯转向20%，其余为普通采样；yaw直接采角速度，不使用heading目标。实际命令分布需记录，不能把配置概率写成实测占比。

## 执行顺序

1. 核对当前服务器连接、GPU占用、磁盘与已安装镜像。使用 SSH 密钥别名，复用 Isaac Lab2.3.2 / RSL-RL5.0.1 镜像和既有资源缓存，不使用旧服务器或密码文件，不停止其他任务。将本机本轮代码同步到独立实验工作目录，保留共享目录未提交修改和其他实验。
2. 当前本机没有 Isaac Lab；准备任务已通过 Python 编译及严格停车验收 CPU 检查。准备时服务器 SSH 超时，**新配置的 Isaac 运行检查尚未完成**；本机旧热启动全套测试也在导入 `onnx.reference` 时发生Windows access violation，没有进入测试。先在现有 Isaac 镜像运行 `scripts/reinforcement_learning/rsl_rl/test_s10_flat_m20_cfg.py` 和已有 `test_onnx_actor_warmstart.py`；前者解析真实配置并检查奖励继承、门控和观测顺序，不创建物理训练环境、不执行 PPO。发现接口问题可最小修复，记录差异。
3. 再检查4096环境能创建/步进、实际观测57/60维及动作16维，确认模型0热启动前后确定性动作一致、optimizer新建、iteration0、std1.0。接入检查可只做无PPO的短rollout；不要另开一个额外PPO训练组。首次4096运行记录显存、吞吐和预计训练耗时。
4. 在新任务的同一物理与严格评估设置下评估官方model0，作为本轮基线。正式训练仅运行一条800更新的PPO链，默认实验名 `s10_flat_m20_20260913`，使用独立run名和输出目录。
5. 使用标准训练入口连续完成同一条800更新的learn循环，不设置 `--iteration_chunk` 或暂停标记。配置每100保存；训练进程结束后，再顺序评估约200/400/600更新处的已保存checkpoint和末模型，避免为了评估长期保留4096训练环境。按checkpoint元数据及日志报告实际完成次数，例如索引200通常对应已完成201次；800次末模型通常是索引799，以实际日志为准，不为了凑整观察点增加更新或重开训练。
6. 本轮要完成800次，不因早期尚未通过验收、某次分数低于model0或探索中的跌倒就套用旧轮次早停规则。出现非有限值、运行错误或确定的配置异常时保存日志/checkpoint并处理；不要在运行中换奖励、探索初值或训练规模。用户叫停时停止。本轮不追加其他训练组或800次以外的PPO更新，不套用已关闭实验的旧账本/截止时间；记录实际墙钟和资源用量。

正式训练入口（在已同步的服务器实验工作区、现有 Isaac Python 下运行；按实际挂载路径使用既有资源缓存）：

```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --headless --device cuda:0 \
  --task Flat-M20-57D-Deeprobotics-S10-v0 \
  --num_envs 4096 --max_iterations 800 --seed 42 \
  --actor_onnx pretrained/s10/policy.onnx \
  --run_name model0_m20_round1
```

首次启动不加 `--resume`、`--flat_ablation`、`--flat_reference_root` 或 `--retention_dataset`。若故障恢复，只恢复本轮已确认的checkpoint与训练状态，并按已完成数量扣除，不能重新跑满额外800次。

## 评估与交付

复用 `play.py --headless --task Flat-M20-57D-Deeprobotics-S10-v0 --s10_flat_eval <输出JSON> --flat_acceptance --flat_repeats 10 --seed 12345`；官方模型用 `--actor_onnx pretrained/s10/policy.onnx`，候选用 `--checkpoint <明确PT路径>`。固定30场景×10回合的评估规模与4096训练规模分开记录。评估不合格会返回非零退出码，读取完整JSON区分性能不合格与进程故障，不因此取消正式训练。录像另按既有渲染入口执行。

- 核心16类分别报告：前后±.25/±.5/±1、侧移±.25/±.5、转向±.25/±.5/±1；另有静止、+2前进、组合和切换。
- 各轴跟踪RMSE≤max(.05,目标幅值20%)，纯轴的非目标轴同样必须通过；每核心场景至少9/10。
- 零指令后2秒制动，再连续5秒保持：平移/偏航速度P95各≤.02，固定窗口起点最大位移≤3cm、偏航变化≤3°；每核心/静止停车场景10/10。不能通过逐步重置锚点、覆盖动作或直接清零物理速度通过。
- 同时报告跌倒/非轮碰撞、制动时间和距离、实际vx/vy/wz、非目标轴漂移；+2前进单列。保存基线与候选相同方向的原速录像，至少涵盖前后、左右侧移、左右转向、停车，不剪去失败段。
- 除总reward外保存各reward贡献、实际命令分布、episode长度/终止原因、学习率、动作std、KL、critic指标和吞吐；按运行中已有日志与最小必要统计实现，不另建训练框架。
- 从已评估候选中冻结一版后，用 `--flat_perturbed --seed 23456` 对它和官方做成对初态复核。比较不同模型时实际初态必须一致；确认root/q确实变化，不能仅凭换seed声称泛化通过。
- 交付checkpoint、实际env/agent/train_cfg、逐方向结果、曲线、失败录像、训练统计和总结。导出研究ONNX并用真实观测检验动作一致性。未达标可交付研究候选，官方 `pretrained/s10/policy.onnx` 保留；不能只因ONNX导出成功就晋升。
- 更新 `development_progress.md` 和 `development_experience.md`，新建本轮结果报告；旧实验结果和预算原样保留。结束后核对本轮容器退出。最终用“直行/侧移/转向/停车”说明收益和问题，避免只报模型代号。
