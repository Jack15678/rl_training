# S10 实录上楼软参考首轮结果（2026-09-10）

**首轮已结束，已实际接入数据、完成云端验证、训练、固定入口／留出／切入评估、原速录像和候选 ONNX 导出。尚未达到稳定完成全部梯段与基础步态切入的目标。**

最佳策略在 flight2 和独立留出场景均为 29/32 完整通过；flight3 为 4/32，实际基础步态切入为 10/32。不能以冷启动的 29/32 代替运动中切入成绩，也不能把机身到顶当成后轮支撑成功。

累计 **760 次 PPO 更新（750 正式＋10 smoke）**，GPU 容器墙时 **5955.677656 s（99.26129 分钟）**，均低于 1000 次／7200 s 上限。34 条标记容器记录中，1 条未实际启动，本轮没有仍在运行的容器。数据验证、启动失败、smoke、训练、全部评估和录像的容器时间均计入；CPU 实现／文件传输时间不计为 GPU 容器时间。完整明细为 [gpu_accounting.json](../../artifacts/s10_stairs_round1_20260910/gpu_accounting.json)。

## 运行位置与可复现材料

服务器独立根目录：`/data/rl_training/experiments/s10_stairs_ref_20260910`。

- `source/`：实际使用的工作区源码、官方 actor、三包参考及必要资产；只通过 `ssh paratera-rl-new` 访问。
- `runs/`：每阶段 `*_launch.json`、`*_code.tar.gz`、日志、配置、checkpoint、原始物理 rollout 和预算账本。未覆盖其他任务。
- 最佳 checkpoint：`runs/train_flight3/full_750/model_499.pt`。
- 最佳训练配置：`runs/train_flight3/full_750/env.yaml`、`agent.yaml`、`command.json`、`manifest.json`；构造类与默认值同时保存在阶段源码快照中。后段保存配置时给 runner 传深拷贝，避免其 pop 配置字段。
- 本机 [完整证据目录](../../artifacts/s10_stairs_round1_20260910)、[最佳 checkpoint](../../artifacts/s10_stairs_round1_20260910/checkpoints/best_full750_model_499.pt)、[统计 JSON](../../artifacts/s10_stairs_round1_20260910/metrics.json)、[逐场景 CSV](../../artifacts/s10_stairs_round1_20260910/comparison.csv)。`server_evidence/` 保存服务器配置、日志、rollout 和逐阶段源码压缩包。

复用已有 `rl-training:isaaclab-2.3.2`，未重新构建镜像；实际镜像 ID 为 `sha256:ced1adf5d96c0472dde5b5743a2b4367133d739b124e07726d4c02457a499cd4`。环境为 RTX 4090 24GB、Ubuntu 22.04.5、Docker 29.1.3、Isaac Lab 2.3.2、rsl-rl 5.0.1。GPU／磁盘／Docker／进程已先检查；与另一授权任务共用 GPU 时，仅在至少 8 GiB 显存空闲时启动本轮阶段，没有停止其他任务。

源码基线 Git HEAD 为 `422eafe8064951ebf617dbf02de1903a37ae2958`，但运行的是保存的工作区快照，不能只靠该 HEAD 复现。原仓库已有未提交修改未覆盖，未提交 NPZ、视频或 USD；原始数据保持不变。

## 实现文件

1. [s10_stairs_reference.py](../../scripts/reinforcement_learning/rsl_rl/s10_stairs_reference.py)：数据读取、名称映射、源时间插值、连续有效区间取样、尺度化评分与支撑判据。
2. [s10_stairs_reference_env.py](../../scripts/reinforcement_learning/rsl_rl/s10_stairs_reference_env.py)：复用现有 57D 上楼配置、S10 执行器与物理资产，添加匹配楼梯、入口 reset、软参考及完整完成条件。
3. [s10_stairs_reference_train.py](../../scripts/reinforcement_learning/rsl_rl/s10_stairs_reference_train.py)：复用 PPO 与 ONNX actor 热启动，执行训练、固定入口／基础步态切入评估及录像。
4. [test_s10_stairs_reference.py](../../scripts/reinforcement_learning/rsl_rl/test_s10_stairs_reference.py)：最小 CPU 检查、SDK 映射与 URDF 边界核对。
5. [run_s10_stairs_stage.py](../../scripts/tools/run_s10_stairs_stage.py)：按 Docker 实际开始／结束时间累计 7200 s，并按已完成 PPO 日志累计 1000 次上限，包含 smoke 和被弃用的续训。

未使用 `--retention_dataset` 装载状态参考，未加入行为克隆、自动步态切换系统、下楼、平台行驶／转向／停车任务，也未连接实体机器人。

## 数据、边界与地形核对

已读取用户指定指南、批次 `REPORT.md`／`phase_ledger.csv`，以及三包 NPZ、`fitted_flights.json`、`terrain_boxes.json`、`summary.json`。[来源清单](../../artifacts/s10_stairs_round1_20260910/source_manifest.json)含原路径、导出器与 SDK 文件位置。

| 包 | 用途与实际参考源时间 | 候选级数／高度／踏面 | 边界结果 |
|---|---|---|---|
| `145331_flight2` | 首条训练；39.5–55 s | 7／0.160159 m／0.571892 m | 55 s 后轮后缘越过末级约 0.286／0.334 m，轮底高度误差约 −10／−4 mm；不需添加平台任务 |
| `145331_flight3` | 同录制第二训练参考；入口补至 67.25 s，末端仍为 86.5 s | 14／0.155475 m／0.571408 m | 86.5 s 后轮仍差 0.249／0.232 m，前轮比拟合顶面低约 7.7／7.9 cm；到 90 s 缺口仍在，不能靠增加平台停留补成成功标签 |
| `154654_up` | 独立留出；11.5–34 s，始终未训练 | 11／0.159712 m／0.564230 m | 候选区间存在多个有效性断点；只在有效区间评分，不能拼成连续完整示教 |

flight2 与 flight3 属于同一个录制分组，场景迁移成绩不称为独立泛化。下楼包与第一梯段额外接触修正格式未进入本轮。

每包使用自身的条带盒楼梯生成静态碰撞三角网格。根位置与盒体同用 `p'=(p-origin)R`、同一地面 Z 平移；参考姿态同样去掉拟合 yaw。没有导入动画 articulation，没有套用旧 25／30／40 cm 踏面。拟合仍是候选：flight2 中位误差 3.32 cm、P90 15.43 cm；没有把仿真可运行等同于现场几何已确认。

flight3 原 68 s 时前轮已抬起，不适合硬套名义站姿。入口补至接触前的 67.25 s 后，名义四轮轮底离地约 1.08 mm，两前轮距首级立面约 14.13／6.81 cm，保留 ±4 cm 的小位置扰动。末端几何偏差完整保留，训练使用软状态引导，真实成功始终由仿真轮子和支撑判断。

NPZ 没有关节名字段，已明确绑定导出器／SDK 每腿 `hipx,hipy,knee,wheel` 顺序，再映射为 12 腿＋4 轮的 policy order。`raw*JOINT_DIR+POS_OFFSET` 与已保存角度最大误差为 0，未重复 SDK 转换；12 个腿关节均在 URDF 硬限位内。32 个实际仿真入口的轮心与 URDF 正运动学最大差 `3.16e-6 m`。[数据审计](../../artifacts/s10_stairs_round1_20260910/data_audit.json)、[实机型资产／物理入口核对](../../artifacts/s10_stairs_round1_20260910/urdf_physics_entry_check.json)。

源时间以 float64 保留，不假定从零起算。插值不跨无效行或超过 50 ms 的时间断点；采样只选连续有效区间。关节／轮速／XY 线性插值，四元数按最短符号归一化插值。首轮始终使用原时序，没有相位搜索或跳过困难阶段；训练后策略明显快于参考，不能称为精确轨迹复现。

## 接口、奖励、初始化与完成条件

Actor 为官方顺序的 **57D**：角速度×0.25、重力、3D 命令、16D 相对关节位置（四轮位置通道为零）、16D 关节速度×0.05、16D raw 上一动作。实际命令均为 `(0.35,0,0)`。没有高度图、点云、参考相位、未来参考或仿真接触进入 actor。Critic 为 79D，允许参考与仿真信息。

动作保持 **16D**：12 个腿关节位置偏移（hipx×0.125，hipy／knee×0.25）与 4 个轮速×5。学生输出直接驱动物理；没有把实际关节角、轮子累计转角或不可靠接触标签作为官方 action／上一动作／BC 标签。评估中逐项检查下一帧上一动作与实际发出 raw action 相同，并核对执行器实际位置／轮速目标。

误差先按腿 0.45 rad、姿态 0.35 rad、轮速 8 rad/s、XY 0.8 m 归一化，再乘质量权重。主要质量加权系数为腿 2、姿态 0.5、轮速 0.05、XY 0.125；绝对 Z 关闭。移除继承的平姿态、名义腿姿态、对称性与正常滚动冲突奖励。全轮后缘实际越过末级后关闭攀爬参考／前进奖励，仅引导后轮与三轮支撑，完成门槛不放宽。

物理为 2.5 ms、decimation 8、50 Hz 控制，腿 80/2 PD、50 Nm；轮 0/0.6 PD、14 Nm。开启自碰撞，terrain 静／动摩擦配置 0.8，执行器延迟为零，没有扩大地形或物理随机化。

正式训练只从物理合理的楼梯前入口 reset：机身高 0.426 m，名义关节支撑姿态，x/y ±4/3 cm，yaw ±0.04 rad、roll/pitch ±0.02 rad、速度 ±0.04 m/s；轮速与速度扰动一致，episode-entry 上一动作清零，控制目标与缓存同时初始化。没有中间楼梯硬 reset。

首次正式启动单独从 `pretrained/s10/policy.onnx` 热启动 actor，critic、optimizer、std=0.2、iteration 0 全新。实际 ONNX 首帧与热启动网络最大误差约 `5.07e-7`，逐参数误差为 0，初始 optimizer state 为空。之后仅续本次 run 的明确 checkpoint；没有使用历史模型或平地 checkpoint。

**完成要求**：所有轮后缘越过实际末级曲边并留 2 cm，均在楼梯横向范围内；两后轮都有 >5 N 竖直支撑力并在顶面高度容差 5.5 cm 内，至少三轮承重；重力 z<−0.94，|vz|<0.2 m/s，|vy|<0.25 m/s，倾转角速度<1 rad/s，全部持续 0.3 s。机身越线、参考结束均不算成功。此处是可交接支撑判据，尚未验证到顶后的基础步态实际接管。

## 固定入口与独立留出结果

每组 32 个固定入口。flight2 上限 25 s，flight3 30 s，留出 35 s；无中间 reset。指标截至完成、摔倒或时限，成功后继续平台运行不计入上楼指标。

| 场景／模型 | 完整通过 | 摔倒 | 曾后轮卡阶 | 平均滑移 RMS m/s | 饱和帧 % | 成功时间均值 s |
|---|---:|---:|---:|---:|---:|---:|
| flight2 官方 | 0/32 | 0 | 32 | 0.5033 | 0.657 | — |
| flight2 最佳 | 29/32 | 3 | 0 | 0.5160 | 6.585 | 6.434 |
| flight3 官方 | 0/32 | 0 | 24 | 0.4639 | 0.590 | — |
| flight3 最佳 | 4/32 | 28 | 0 | 0.5740 | 10.525 | 10.665 |
| 独立留出 官方 | 0/32 | 0 | 32 | 0.5308 | 0.764 | — |
| 独立留出 最佳 | 29/32 | 3 | 0 | 0.5276 | 10.361 | 9.328 |
| flight2 基础步态切入 | 10/32 | 22 | 0 | 0.5300 | 6.918 | 6.350 |

最佳 flight2 成功用时 6.00–6.74 s，留出 8.74–9.60 s，flight3 10.52–10.76 s。flight2 名义入口 case 0 仍失败，失败 case 为 0、1、6；不能称为所有正常入口均可靠。

“曾后轮卡阶”为前后轮高度差>8 cm、机身 x>0.4 m 且两秒净进展<6 cm，可能与后续摔倒重叠，不能将各列相加。官方早期卡阶统计曾漏掉周期摆动，已按原始 rollout 重算并保留 `baseline/evaluation_v2.json`。

滑移按真实有支撑力的轮底近似接触点 `v+ω×[0,0,−0.081]` 的水平速度估算，棱边接触是近似。饱和帧是任一关节达到模型限扭 98% 的 **50 Hz 控制帧**比例，不是物理子步峰值；最佳版主要为轮驱饱和。原始日志还保留非轮接触、冲击、峰值力矩与接触力。

### 短片段跟踪单列

前 4 s 尺度化评分（0–1），与完整通过分开报告：

| 场景／模型 | 腿 | 姿态 | 轮速 | XY |
|---|---:|---:|---:|---:|
| flight2 官方 | 0.4784 | 0.8130 | 0.4926 | 0.9567 |
| flight2 最佳 | 0.4880 | 0.7508 | 0.1031 | 0.4095 |
| flight3 官方 | 0.3071 | 0.7026 | 0.3671 | 0.5898 |
| flight3 最佳 | 0.4117 | 0.7270 | 0.0946 | 0.7104 |
| 独立留出 官方 | 0.3467 | 0.6746 | 0.3605 | 0.6489 |
| 独立留出 最佳 | 0.3948 | 0.6354 | 0.0995 | 0.7415 |

100 次 flight2 短段训练后，第 4 秒双后轮越过第一级由官方 0/32 提升到 11/32，200 次为 21/32；这些均未当成完整梯段通过。最佳策略的轮速／XY 精确跟踪较弱，完整成功提高并不代表逐帧参考误差全面降低。

## 实际训练顺序与回退

| 实际正式累计更新 | 来源／时限 | 本次更新 | 续接与保存 | 固定 flight2 / flight3 完整通过 |
|---:|---|---:|---|---|
| 100 | flight2 / 4 s | 100 | 官方 fresh → `train_flight2/model_99.pt` | 0/32 / — |
| 200 | flight2 / 8 s | 100 | model99 → `extend8_200/model_199.pt` | 0/32 / — |
| 300 | flight2 / 12 s | 100 | model199 → `extend12_300/model_299.pt` | 6/32 / 0/32 |
| 400 | flight2 / 18 s | 100 | model299 → `full_400/model_399.pt`，退化拒绝 | 0/32 / — |
| 500 | flight2 / 18 s | 100 | 回到本次 model299 → `boundary_500/model_399.pt`，拒绝 | 0/32 / — |
| 550 | flight2 / 18 s | 50 | boundary399 → `support_550/model_449.pt`，拒绝 | 0/32 / — |
| 650 | flight3 / 4 s | 100 | 回到本次 model299 → `train_flight3/short_650/model_399.pt` | 10/32 / 1/32 |
| 750 | flight3 / 22 s | 100 | short399 → `train_flight3/full_750/model_499.pt`，最佳 | 29/32 / 4/32 |

另有独立的 64 环境×10 次 smoke，未从其 checkpoint 开始正式训练。正式前两段 512 环境，之后 1024；PPO 每次收集 24 控制步。checkpoint 索引 499 不是本轮总消耗 500：回退的更新仍计入 750 正式／760 总预算。

400 次开始出现退化后先检查原始物理轨迹。500 次版本虽 32/32 将所有轮带过末级，却没有一个完成持续支撑，全部最终掉出有限出口边界。单环境诊断中双后轮承重只有末级后帧的 12.2%，最长合格支撑 0.14 s。没有将这些情况计作通过。

相应修正为：全轮越缘后停发攀爬／前冲参考奖励；收尾更明确奖励两后轮及三轮承重；密集收尾奖励最高每秒 2，完整成功一次由 10 增到 100。100 超过 18 s／进展权重 1.5 的过程奖励上界 69.75。仅改奖励的短对照没有改善，后续加入第二参考并训练其完整阶段后才得到当前最佳；不能把全部收益单独归因于某一个改动。

末段实际执行命令（其完整 Docker 参数与源码另存 `flight3full750_launch.json`／`flight3full750_code.tar.gz`）：

```bash
python3 /data/rl_training/experiments/s10_stairs_ref_20260910/stage.py \
  --root /data/rl_training/experiments/s10_stairs_ref_20260910 \
  --name flight3full750 --limit 700 --wait_seconds 600 -- \
  scripts/reinforcement_learning/rsl_rl/s10_stairs_reference_train.py --headless \
  --mode train --reference references/145331_flight3 --reference_start 67.25 \
  --output runs/train_flight3/full_750 --num_envs 1024 --iterations 100 \
  --duration 22 --save_every 100 --max_train_seconds 600 \
  --checkpoint runs/train_flight3/short_650/model_399.pt --progress_weight 1.5
```

第一段为同一预算执行器的 `short100`：`--mode train --reference references/145331_flight2 --output runs/train_flight2 --num_envs 512 --iterations 100 --duration 4 --save_every 100 --max_train_seconds 500`，没有 checkpoint 参数，默认官方 ONNX actor-only fresh 初始化。所有阶段精确参数均保存在各自 `command.json` 与 `*_launch.json`。

## 基础步态切入与停止原因

额外评估先让官方基础步态实际运行 1 s，再切入最佳上楼 actor；保留真实 root/q/dq、上一动作、控制目标与缓存，只重启评分时间。实测切入 vx 为 0.315–0.329 m/s，楼梯局部 x 为 −0.0974 至 −0.0289 m。其 **10/32** 通过说明冷启动成绩不能代替真实切入验收。本轮训练尚未覆盖这组实际运动入口分布。

曾尝试恢复这些仿真实际入口以补训：首帧 57D 观测完全一致，但 1 s 记录动作续接最大机身／轮心漂移约 2.9／7.3 cm，未通过本次各 1 cm 的检查门槛，因而没有启动追加 PPO。原始关节差含轮子累计角的等价差，不据此判断 SDK 方向错误。失败状态库没有进入训练，活动代码已撤回该未验收接口；[尝试代码与说明](../../artifacts/s10_stairs_round1_20260910/entry_restore_attempt/README.md)和逐次服务器快照保留。

停止原因是完成本轮 750 次正式课程后冻结模型，并拒绝未通过续接检查的入口补训；余下只执行交付验收。**不是耗尽预算，也不是已经达到所有上楼要求。** 没有自动扩大预算或留下继续训练的后台任务。

还需解决：基础步态切入分布、14 级场景末级双后轮连续承重、较高轮驱饱和，以及 flight3 末端拟合／时间对齐的不确定性。尚未扩大地形、物理随机化或实施真实机器人部署。

## 录像与导出验收

- [最佳 flight2 原速完整通过](../../artifacts/s10_stairs_round1_20260910/videos/best_flight2_complete_realtime.mp4)：同一 32 环境批次 case 2，从楼梯前地面开始，6.66 s 满足后轮越缘与持续支撑。其余实例仅隐藏显示，物理仍完整运行。
- [同一最佳模型的 flight3 代表性失败](../../artifacts/s10_stairs_round1_20260910/videos/best_flight3_failure_realtime.mp4)：case 0，未完成后轮支撑即驶出有限出口并摔落。
- [早期收尾失败诊断](../../artifacts/s10_stairs_round1_20260910/videos/boundary_support_failure.mp4)。

50 Hz 物理控制、每两步录一帧，25 fps、1 倍速。最佳模型的两条交付剪辑仅去掉最前 0.04 s 渲染黑帧，并在完成或摔倒后短暂收尾，没有中间剪切或变速；原始 MP4、逐帧状态／动作、[剪辑时间范围](../../artifacts/s10_stairs_round1_20260910/videos/video_manifest.json)均保留。入口、中段、末级与失败画面已实际查看。

[候选 ONNX](../../artifacts/s10_stairs_round1_20260910/checkpoints/s10_upstairs_round1_candidate.onnx)为 `[1,57]→[1,16]`。复用仓库导出器的 MLP 重建与 S10 元数据，ONNX checker 通过；使用录像中的 256 条实际观测验证，ONNX 与 checkpoint 最大输出差 **2.62e-6**，与记录的 GPU 动作最大差 **5.72e-6**。[验证 JSON](../../artifacts/s10_stairs_round1_20260910/checkpoints/onnx_verification.json)、[导出检查脚本](../../artifacts/s10_stairs_round1_20260910/export_candidate.py)。官方模型未覆盖。

入口恢复首次遇到容器生成目录的写权限，随后校验失败又暴露关闭仿真可能遮住异常日志的问题；失败与超时均计入预算。当前脚本会在关闭仿真前打印异常，并要求完成标记及产物，不能只信镜像返回的 exit 0。
