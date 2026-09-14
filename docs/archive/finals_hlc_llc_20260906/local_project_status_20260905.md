# 本地 S10 强化学习项目现状审计

审计日期：2026-09-05。面向无法访问本地文件的外部 RL/机器人顾问。

本报告基于实际读取的工作区代码、保存配置、JSON/日志、ONNX 图元数据和 TensorBoard 标量；没有训练、rollout、模型推理或实机操作，没有反序列化 PT/pickle。ONNX 仅解析 protobuf 图且不加载外部数据；YAML 以不构造 Python 对象的 BaseLoader 解析。未观看视频/截图，不对其画面作描述。除本报告外不修改项目。

**来源标签**：【代码确认】表示静态执行路径及配置；【产物确认】表示实际读取的配置/日志/评测/模型元数据，不等于本次复现；【用户自述】仅表示本次用户提供的背景；【推断】明确列出依据；【未知】表示材料不足。已有项目说明中的效果陈述若未找到原始评测，单独注明“文档记载”，不当作独立能力验收。

**路径约定**（下文代码引用的前缀可以机械展开）：

- `<PROJECT_ROOT>`：本次 rl_training 工作区；没有前缀的路径均相对该根目录。
- `C/`：`source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_s10/`。
- `M/`：`source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/`。
- `T/`：`scripts/reinforcement_learning/rsl_rl/`。
- `G/`：`logs/rsl_rl/deeprobotics_s10_general_perceptive/`；`P/`：`logs/rsl_rl/deeprobotics_s10_privileged_teacher/`。
- `E/`：`artifacts/finals/s10_general_perceptive/`；`ET/`：`artifacts/finals/s10_privileged_teacher/`。
- `<DEPLOY_ROOT>`：相邻的 `../goai26-s10-racing/` 项目。读取依据是本仓库 `artifacts/finals/interface_trace/mujoco_runner_logs/sim.log:2` 明确引用该本地比赛模型。
- `SDK/`：`<DEPLOY_ROOT>/upstream/goai_embodied_future_material/src/S10_sdk_deploy/`。本报告不输出个人绝对路径。

## 0. 一页现状摘要

**主线须分“用户当前方向”和“最后实际训练”。**

- 【用户自述】当前希望分别训练 specialist，再由上层切换，目标为 20 cm 楼梯、40 cm 高台、平地、鹅卵石路及鹅卵石斜坡。
- 【产物确认】最后可明确对应的正式训练产物仍是 **R-002AF privileged Teacher**：`P/2026-09-02_03-06-16_finals-r002af-relative-xy-reward-onebatch-seed42/model_6.pt`。任务为 `General-Privileged-Teacher-Deeprobotics-S10-v0`，入口 `T/train.py --s10_r002af train`，从 R-002W 的另一份 `model_6.pt` 续训一次 PPO update。不能只凭同名 model_6 判断模型相同。
- 【推断】最近已执行的研发工作仍集中在 Teacher 诊断；转向五类 specialist 是用户现在的方向，尚未形成五条都有配置、run 和验收的训练线。依据：上述 run、`ET/r002af/`，以及 `docs/finals/development_progress.md:71–80,592–597`。旧文档仍写“比赛 model_796 + Gate16 fallback / 研究单一 LLC”，与本次新方向有时间差。
- 【产物确认】可回归的通用基线是 `G/2026-08-26_13-27-20_finals-stage1-longer-seed42/model_796.pt`，导出 `exported/finals/s10_general_perceptive/stage1_seed42_model796.onnx`，输入 174D、输出 16D。Isaac 三个评测 seed 共 60 场：平地/转向 12/12、坡道 8/9、湿滑 6/6，楼梯 1/9、路缘 0/9；**不是全地形可用策略**。比赛 MuJoCo：平地 2/2，WP7 0/2，WP18 0/3。证据见第 3 节。
- 【产物确认】楼梯 specialist `pretrained/s10/s10_stairs_stable_up_57d_model499.onnx` 为 57D blind MLP。比赛 MuJoCo U009 独立 WP18 扰动测试 3/3；另一套带导航/router 的归档 WP17→19 测试却因对齐/无进展而 abort。**楼梯通过与整个接管系统通过不是同一结论。**
- 【产物确认】Teacher 能训练、能对 privileged 输入产生动作响应，但没有通过完整能力验收。R-002W 所选 model_6 的短平台正确高度图 ascent/traverse/exit/recovery 全为 0/10；R-002AF 的左右横移速度方向都错，停步漂移由 0.097552 增至 0.156114 m/s。
- 【代码确认】当前相邻部署 runner 有人工在线切换代码；**174D 通用 + 57D 楼梯不能直接作为主/副模型共同加载**，因为输入宽度必须相同；切换时还会清零上一动作。自动 router 有历史执行产物及本仓库 YAML，但在当前已定位部署源码中未找到对应实现。D 路线应记“部分实现、有历史测试，未闭合当前组合”。
- 【未知】没有本次可确认的实机能力证据；没有 S10 Student 训练记录，也未找到 S10 GRU/DAgger 实现。20 cm 的含义、40 cm 最终验收边界、鹅卵石几何/可动性仍待冻结。当前启动进程及实时加载模型未查询，不能声称现在正在训练或控制机器人。

**最明确的阻塞点**：【产物确认】Teacher 在同一 checkpoint 的多轴速度控制及复杂地形能力未闭合；【代码确认】当前部署模型组合存在宽度合同障碍；【产物确认】部分历史评测 summary 与逐场景 JSON 不一致，需先确定顾问应采用的评测版本。此处不提出新的训练方案。

## 1. 项目地图与本地改动

### 1.1 工作区与版本

【产物确认】Git 分支 `codex/s10-stairs-57d`；HEAD `422eafe8064951ebf617dbf02de1903a37ae2958`；dirty。审计开始时 tracked diff 为 21 个文件、约 +3732/-721 行，另有多份 untracked S10 配置/诊断脚本/决赛文档。子模块 `deep_robotics_model` 有未跟踪内容。五份旧 docs 路径显示删除，同时归档目录存在；这不是“文档完全丢失”。

```text
<PROJECT_ROOT>/
├── AGENTS.md
├── Dockerfile / compose.yaml / VERSION
├── source/rl_training/rl_training/
│   ├── assets/deeprobotics.py
│   ├── assets/data/S10/{urdf,usd,meshes}/
│   └── tasks/manager_based/locomotion/velocity/
│       ├── velocity_env_cfg.py
│       ├── mdp/{observations,commands,rewards,curriculums,events}.py
│       └── config/wheeled/deeprobotics_s10/
├── scripts/reinforcement_learning/rsl_rl/
│   ├── train.py / play.py / cli_args.py
│   ├── onnx_actor_warmstart.py / s10_teacher_warmstart.py
│   └── s10_r002*.py / s10_paper_r0.py
├── scripts/tools/{export_onnx_fast.py,s10_wp*_router_*.yaml,verify_s10_runner_trace.py}
├── pretrained/s10/                       # 官方 57D、stable499 57D
├── logs/rsl_rl/                          # 决赛 PT、env/agent YAML、events、git diff
├── artifacts/finals/                     # 通用、Teacher、接口 trace
├── exported/finals/s10_general_perceptive/ # 3 份 ONNX
├── releases/finals/                      # 未找到 release 文件
├── archive/preliminary_20260820/          # 初赛评测、模型、媒体、临时材料
└── docs/{finals,archive/preliminary_20260820}/
<DEPLOY_ROOT>/
├── artifacts/finals/u009/                # MuJoCo 分段 JSON + 日志
├── artifacts/manual_policy*.log          # 人工切换日志
└── upstream/.../src/S10_sdk_deploy/       # SDK/runner/机器人 MJCF
```

【代码确认】项目声明为 DeepRoboticsLab 的 Isaac Lab 扩展，`VERSION:1`、`source/rl_training/config/extension.toml:1–22` 版本 1.0.0。依赖为 Isaac Lab/Assets/Tasks/RL；当前 S10 是 manager-based PPO，不走本仓库 AMP 环境/算法。

| 组件 | 可确认版本与证据 | 限制 |
|---|---|---|
| Isaac Lab | 【代码确认】Docker 基础镜像 `nvcr.io/nvidia/isaac-lab:2.3.2`，compose 镜像标签同为 2.3.2 | 镜像声明，非本次运行环境清单 |
| RSL-RL | 【代码确认】`Dockerfile:8–14` 固定安装 `rsl-rl-lib==5.0.1`；入口从外部 `rsl_rl.runners` 导入 | 不把仓库里的 AMP fork 当成当前 PPO 核心 |
| Isaac Sim | 【推断】项目经验、资产转换注释及 run 资源路径指向 5.1 | 未启动容器核实当前安装版本 |
| PyTorch | 【产物确认】官方/stable499 ONNX producer=2.7.0；model796 ONNX producer=2.5.1 | 是导出工具元数据，不能据此判定训练时 torch |
| MuJoCo/ONNX Runtime | 【代码确认】Python `mujoco` 与 C++ ONNX Runtime API 已接入 | 当前加载库版本未确认 |
| 硬件 | 【推断】决赛开发记录记 RTX 4060 Laptop 8 GB，本机 512-env smoke；初赛文档记 4090/4096 env | 历史记录，非本次硬件检测 |

### 1.2 主要改动及真实调用链

【产物确认】相对**当前 HEAD**可定位的改动包括：`T/train.py` 的 DR/Stage2/Teacher warm-start/resume/有界诊断分支，`T/play.py` 的矩阵与因果评测；`C/general_env_cfg.py`、`C/collision_reflex_env_cfg.py` 当前为 untracked；`C/__init__.py` 新增注册内容；共享 MDP 的命令、课程、观测、奖励、事件修改；`C/stairs_env_cfg.py` 的直行/走廊细化。与 A/B/C/D 分别关联楼梯、通用感知、Teacher、router 配置。没有完整且已核对的原始上游基线，**不把所有 S10 文件称为“本地新增”**；S10 step/资产等不少内容已在 HEAD 内。

【代码确认】执行链：

`Docker ENTRYPOINT isaaclab.sh -p → T/train.py → AppLauncher + rl_training.tasks 导入 → gym.register → Hydra task/env/agent → cli_args.update_rsl_rl_cfg → __post_init__ 继承 → 显式 DR/Stage2/R002 覆盖 → gym.make(ManagerBasedRLEnv) → RslRlVecEnvWrapper → convert_rsl_rl_cfg_dict → OnPolicyRunner → load/warm-start → dump_yaml → learn/有界实验 helper`。

证据：`C/__init__.py:6–112`；`T/train.py:753–780,783–867,900–1043,1192–1225`；`T/cli_args.py:106–180`。S10 环境继承从 M20 rough → S10 Step → Stairs → Stable → General57D → GeneralPerceptive → PrivilegedTeacher；必须按最终覆盖判断，不能从 M20 默认直接推断 S10。

## 2. 四条路线的进度矩阵

| 路线 | 注册任务/配置/入口 | Actor / Critic | 实际阶段、来源及使用状态 |
|---|---|---|---|
| A 无外感知楼梯 | `Stairs-57D-...`、`Stairs-Stable-57D-...`、Down/Down-Stable/Straight-Stable；`C/stairs_env_cfg.py`；`T/train.py` | 【代码确认】Actor 57D → 512/256/128 →16；Critic 本体+真值线速度+高度图，静态合计177D→同隐藏层→1；MLP/ELU | 【产物确认】57D stable499 ONNX及比赛评测存在；旧 model1800 规则矩阵33/33。stable499 的原始 PT/run YAML未在本次范围找到，500 updates、从1800 actor初始化属文档记载。仍作为 fallback 被决赛文档保留 |
| B 直接高度图通用 | `General-Perceptive-Deeprobotics-S10-v0`；`C/general_env_cfg.py:525–562`；`T/train.py`；Stage2由旗标覆盖 | 【代码确认/产物确认】Actor174D→512/256/128→16；Critic177D→512/256/128→1；没有 GRU/历史编码器 | 【产物确认】seed42多个真实训练段，正式基线796、越障强化895；有Isaac及796的MuJoCo评测。最初官方57D actor扩维热启动，后续完整PPO续训；895未晋升 |
| C Teacher→Student | `General-Privileged-Teacher-Deeprobotics-S10-v0`；`C/general_env_cfg.py:566–657`；`T/train.py`及R002分支 | 【代码确认/产物确认】Teacher actor/critic187D，3层MLP；warm-start支线首层为 `S10TeacherFirstLinear`；Student计划为GRU | Teacher已训练/已评测/能力未通过；R002AF为最新明确正式训练。scratch与796 actor warm-start是不同lineage。S10 Student网络、DAgger实现及训练产物均未找到，不能标“代码已有” |
| D 通用+专用+切换 | 本仓库 `scripts/tools/s10_wp*_router_*.yaml`；相邻 `SDK/run_policy/s10_policy_runner.hpp`；历史router测试 | 【代码确认】多份ONNX session、16D action；当前要求相同观测宽度 | 人工在线切换已编码且有日志；历史自动router发生过align/climb/recover/abort；当前自动router源码/部署版本未定位。174D796和57D499当前runner不兼容，五目标自动切换/可靠回退未验收 |

所有 `...` 任务名后缀均为 `Deeprobotics-S10-v0`，完整注册在 `C/__init__.py:16–112`；并非另外发明的任务。

| 路线 | 用户报告 | 独立本地支持与限制 |
|---|---|---|
| A | 规则楼梯较好、比赛一段通过；泛化/横纠偏有限 | 【产物确认】1800规则33/33；499在U009 WP18为3/3；带router另一初始路段失败。文档的499规则132/132未找到对应原始矩阵，不能直接升级为本次独立确认 |
| B | 普通地形尚可；加强越障损伤平地和转向 | 【产物确认】三seed逐场景证实平地/转向12/12→6/12；湿滑6/6→2/6。旧summary写0/6，见冲突表。强化后路缘仍0/9 |
| C | Teacher不能同一ckpt兼顾多轴/地形；Student未训练 | 【产物确认】W平台0/10；AF横移错误、停步退化；与用户判断一致。部分warm-start Teacher已保留前后/转向，不能笼统说“Teacher什么也没学会” |
| D | 当前效果最确定，但切换/回退/初态待验 | 【产物确认】已有多个独立技能与部分切换日志；无法据此称完整router成功。历史router的失败与单技能WP18成功可以同时成立 |

## 3. 实验与 checkpoint 对照表

以下为定位标识，不以修改时间认定训练时间。G/P run ID 的日期由 run 配置、events wall_time或实验记录支撑；目录时间常为UTC，不能直接当北京时间。TensorBoard事件例如AF为2026-09-02 03:06–03:10 UTC，即北京时间11:06–11:10。

| 标识 | run / checkpoint / 初始化 | 预算、配置与评测 |
|---|---|---|
| 官方 | `pretrained/s10/policy.onnx`；57D | 【产物确认】图结构/接口存在，未找到生成run；是热启动参考，不是本地训练产物 |
| A1800 | `archive/preliminary_20260820/exported/s10_stairs_57d_model1800.onnx`及 `archive/preliminary_20260820/artifacts/s10_stairs_model1800_matrix_v4.json` | 【产物确认】33个height×depth cells全success；height0.08–0.18、depth0.25/0.30/0.40、vx0.35、dt0.02。原训练run未在此恢复；文档写官方actor初始化、训练至2916，选1800交付 |
| A499 | `pretrained/s10/s10_stairs_stable_up_57d_model499.onnx`，归档也有导出 | 【产物确认】ONNX57→16；MuJoCo U009 WP18 seeds42/43/44=3/3。`docs/archive/preliminary_20260820/s10_stairs_57d_training.md:118,198–206`记从1800 actor热启动500更新、末轮96.1%，原始run配置缺失。不能拿当前Stable默认值补成其resolved YAML |
| G起点 | `G/2026-08-26_11-42-36_finals-stage0-seed42/model_99.pt` | 【产物确认】起始目录含 `model_0_actor_warmstart.pt`、`actor_warmstart.json`；Stage0 seed42。接着 `11-50-54_finals-stage0-accel-tune-seed42/model_198.pt` |
| G397 | `G/2026-08-26_12-06-06_finals-stage1-seed42/model_397.pt` | 【产物确认】Stage1；导出 `stage1_seed42_model397.onnx`；早期MuJoCo general_flat为0/2、general_wp07为0/2、general_wp18为0/3 |
| **G796** | `G/2026-08-26_13-27-20_finals-stage1-longer-seed42/model_796.pt`；resume G397 | 【产物确认】512×24×400=4,915,200本段transitions，events step397..796共400个update记录；DR1；`params/env.yaml,agent.yaml`和`git/rl_training.diff`齐；E/isaac_model796_seed10042/10043/10044.json |
| **G895** | `G/2026-08-27_12-33-17_finals-stage2-100-v2-seed42/model_895.pt`；resume G796 | 【产物确认】512×24×100=1,228,800；DR0 clean height、25s episode、25% replay/45%curb/30%upstairs；E/stage2_100_model895_*；paper_r0_*。同目录800只作回退探针 |
| 无效Stage2 | `G/2026-08-27_12-27-03_finals-stage2-100-seed42/` | 【产物确认】summary将其因异步课程小样本问题排除；不能与v2混合。只看到model800，不因后来目录名相近认定续接 |
| Teacher scratch | R002A smoke→B/C/D/E；E49→F125/148→H150→I；另K→L→M→O→P | 【产物确认】多份独立run/checkpoint/诊断。B50 general0/60；F125前后vx=+0.43570/-0.79993但yaw/lateral门槛未过；详细结果是各自gate，不可拼接成一个全能checkpoint |
| Teacher paper-scale | `P/2026-08-31_05-09-16_finals-r002o-paper-batch-continue20-seed42/model_36.pt`；M17续训 | 【产物确认】O累计40×499200=19,968,000 lineage transitions；P再6批后方向回归，未晋升。R002N隔离诊断model17不能冒充M的model17 |
| Teacher warm-start | `P/2026-08-31_14-09-57_finals-r002r-model796-actor-warmstart-seed42/model_0_actor_warmstart.pt` | 【产物确认】只复制G796 actor及分布；critic/optimizer fresh、iter0，0次PPO。R002R等价检查通过；不是完整resume |
| Teacher T/U | `P/2026-08-31_16-39-29_finals-r002t-warmstart-short3-seed42/model_2.pt` | 【产物确认】独立从G796 actor warm-start训练3个499200 batch。T单trace stop regression被U多seed fresh-process复核否定；应采用U“不复现”，不能继续宣传T的stop退化已证实 |
| **Teacher W** | `P/2026-09-01_04-41-41_finals-r002w-warmstart-continue-to10-seed42/model_6.pt`；resume T2 | 【产物确认】本段7批、lineage共10批；保存3/6/8，按平台/湿滑预定排序选6（非最后8）。`ET/r002w/resume_contract.json,checkpoint_screening.json,candidate_platform.json,candidate_slippery.json` |
| **最新AF** | `P/2026-09-02_03-06-16_finals-r002af-relative-xy-reward-onebatch-seed42/model_6.pt`；resume W6 | 【产物确认】256×1950=499200，一update/80 optimizer steps；改变xy reward，actor update L2=0.229585。训练体完成，进程exit1；`ET/r002af/training_metrics.json,command_matrix.json,r002af_summary.json`。未晋升 |

### 3.1 基线与失败对照：逐场景 JSON 优先，保留冲突

【产物确认】审计直接汇总 E 下三个 seed 的 `profiles[].success`：

| 类别 | G796逐场景重算 | G895逐场景重算 | G895旧summary |
|---|---:|---:|---:|
| 平地/转向（flat_mild_slopes四列） | 12/12 | 6/12 | 6/12 |
| random_rough | 6/12 | 9/12 | 9/12 |
| continuous_ramps | 8/9 | 9/9 | 9/9 |
| continuous_stairs | 1/9 | **6/9** | **5/9** |
| single_curbs | 0/9 | 0/9 | 0/9 |
| slippery_patches | 6/6 | **2/6** | **0/6** |
| narrow_platform_edges | 0/3 | 0/3 | 0/3 |
| 总体 | 33/60；11/10/12 | **32/60；10/11/11** | **31/60；10/10/11** |

旧summary内部分类合计又为29，和其总体31不同。`E/stage2_100_model895_summary.json` 与现存 `E/stage2_100_model895_general_seed*.json` **不自洽**；不能解释成已知覆盖、重跑或统计修正，因为没有完整版本链说明。逐场景文件也不嵌checkpoint哈希，model895对应依赖文件名和汇总引用，弱于自带provenance的R002评测。以上不影响“平地/转向明显退化、路缘未通过”的共同结论，但影响准确成功率。

【产物确认】独立R001短平台诊断将G796与G895绑定到具体checkpoint路径及元数据。15cm、约1m长平台、10个接近偏移、20s、vx0.35；G895正确图 ascent=1/10、traverse=1/10、strict segment_exit=5/10、recovery=0/10，`behavior_effect_pass=false, segment_task_pass=false`。**exit不是稳定上台/恢复**。证据 `E/paper_r0_summary.json` 的 `per_model_conditions,segment_task_result,behavior_effect_gates`。

### 3.2 MuJoCo 对照及历史 router 失败

【产物确认】`<DEPLOY_ROOT>/artifacts/finals/u009/`：

| 产物 | 模型/场景 | 结果 |
|---|---|---|
| `model796_flat/general796_flat_summary.json` | 导出G796，WP2→3，vx0.35，seeds42/43 | 2/2；扰动分别yaw-3°/forward+0.05m/μ0.6与lateral-0.08m/μ0.8 |
| `model796_wp07/general796_wp07_summary.json` | G796，WP7段 | 0/2 |
| `model796_wp18/general796_wp18_summary.json` | G796，WP18段 | 0/3 |
| `wp18_ab/stairs_stable_wp18_summary.json` | stable499，WP18段，seeds42/43/44 | 3/3；按waypoint判成功，非实机、非完整路线 |

【产物确认】本仓库归档 `archive/preliminary_20260820/artifacts/s10_competition_wp_videos_20260820/raw/m499_direct_open/wp18_19/17_19_m499-direct-open_seed42.json`：`reached=false,arrived=false,valid=true`，89.2s，最大倾角23°，两次stall，`router abort: 3 attempts exhausted`。有 navigate→align→recover→align→climb_ready→climb→recover→abort 的真实记录；12s对齐超时、10s爬行无进展、最多3次重试。它与U009直接WP18测试初态/上层/版本不同，不能互相覆盖。文档中的10.4s、11.3s单次登顶是另两套描述，未作为本报告统一成功时间。

### 3.3 续训、最佳选择与版本追溯

- 【代码确认】`T/train.py:941–951` 调用 `runner.load` 并同步optimizer LR；warm-start位于952–999，明确fresh critic/optimizer。RSL-RL内部load实现不在本仓库；W的 `resume_contract.json` **产物**确认optimizer17项、iteration/std/LR及参数一致，不能把“完整PPO状态”扩大成恢复仿真状态、课程级别、RNG或所有历史缓存。
- 【产物确认】W resume起点实际std均值 **0.206885**，不是agent.yaml写的 `init_noise_std=1.0`；AF训练标量std **0.206900**。初始化配置不决定resume后的噪声。G796实际末轮LR=3.375e-5，AF=1.1390625e-4，也不是固定使用YAML的1e-4。
- 【产物确认】G796/G895/AF保存git diff，HEAD相同但工作树dirty；snapshot包含tracked diff，**不包含未跟踪 general_env_cfg.py 等文件的完整内容**。run YAML可追参数，无法单独完全恢复函数实现。当前AF helper完成检查与文档所述历史失败检查也已不同；当前代码不是旧产物生成代码的保证。
- 【代码确认】没有统一“best”自动成功指标；runner按save_interval保存。W筛选按预先固定顺序：strict行为→exit/ascent/recovery→湿滑条件化→vx RMS→最慢轮进展。G796作为基线是文档结合多项回归选定；不能宣称它是所有平地策略全局最优。
- 【产物确认】主要训练seed是42；三个**评测**seed不是三次独立训练。规则矩阵每cell一次也不是每种场景大量重复试验。

### 3.4 有限的训练标量证据

【产物确认】直接读取上述4个run的TensorBoard Event `simple_value`（只读二进制字段解析，未依赖或安装TensorBoard）。数值为logger所存含权重指标，不由不同reward总值推能力：

| run | 标量记录 | 末值/趋势 |
|---|---|---|
| G796 | 400 updates，397..796 | xy tracking4.41217、yaw1.68202；腿/轮acc贡献-0.24724/-0.18894；mean_episode_length1000；总terrain mean_level0.10449 |
| G895 | 100 updates，796..895 | xy3.65143、yaw1.36757；mean reward84.7672（G796为67.2601，但不可横比）；terrain mean_level0.001953 |
| W | 7 updates，2..8 | xy6.11245→6.78741、yaw3.55038→4.05048；terrain mean_level0.04775→0.08508；平台能力仍未通过 |
| AF | 1 update，step6 | reward81.30304、episode_length488.18；rollout224.683s、update2.485s；训练产物记录进程wall276.508s、exit1 |

初始resume第一轮episode统计会较小，不作为能力突增的证据。低mean_level说明这些run的训练暴露集中在低等级；不能用配置最大难度证明学到最高障碍。

## 4. S10 机器人、动作接口与仿真设置

### 4.1 资产和结构

【代码确认】有效资产是 `source/rl_training/rl_training/assets/data/S10/usd/S10.usd`，由 `DEEPROBOTICS_S10_PRECONVERTED_CFG` 加载，非运行中重新URDF转换。`assets/deeprobotics.py:126–203` 的URDF源配置保留、merge_fixed_joints=true、关节drive gain=0，训练用外部DelayedPDActuator。USD及configuration子层存在，但本次未解析二进制USD物理场景；以下精确尺寸是**URDF值**，配合R002R资产审计确认来源，不冒充本次USD运行测量。

【代码确认】URDF有12个revolute腿关节+4个continuous轮关节；相对policy顺序：

```text
fl_hipx_joint, fl_hipy_joint, fl_knee_joint,
fr_hipx_joint, fr_hipy_joint, fr_knee_joint,
hl_hipx_joint, hl_hipy_joint, hl_knee_joint,
hr_hipx_joint, hr_hipy_joint, hr_knee_joint,
fl_wheel_joint, fr_wheel_joint, hl_wheel_joint, hr_wheel_joint
```

| 参数 | 核实值及来源 |
|---|---|
| 轮碰撞半径/宽 | 0.081m /0.037m；URDF四个wheel collision cylinder，行266/496/726/956附近；不是可视mesh测量 |
| 主要连杆偏移 | 两段腿z偏移各-0.18m；hipx根点x=±0.2277、y=±0.0574m；hipy侧向±0.0779m |
| 总质量 | 对URDF所有inertial mass静态求和18.987425kg；base8.023087kg，每轮0.587952kg；不含现实载荷增减 |
| 默认姿态 | policy顺序 `[0,-.3,.6, 0,-.3,.6, 0,.3,-.6, 0,.3,-.6, 0,0,0,0]` rad，初始base z=.5m，默认关节速度0 |
| 关节轴 | hipx=(-1,0,0)，hipy/knee/wheel=(0,-1,0)，四轮相同；runner未额外反转左右轮符号 |
| 硬位置限位 | hipx±0.6109、hipy±2.5307、knee±2.7227rad，轮continuous无位置限位；soft factor=.9 |
| 力矩/速度 | 腿50Nm、25.76rad/s；轮14Nm、65.5rad/s。velocity_limit与velocity_limit_sim不是同字段，后者run YAML为null，不能声称两种运行时具有同样硬速度限幅 |

【代码确认/产物确认】已确认的内生非对称：base COM y=+0.057317m，左后轮joint origin y=+0.054891m、右后=-0.045891m，差9mm。URDF `S10.urdf:8–22,731–744`及 `ET/r002r/asset_provenance.json`。R002R记录与官方SDK源一致，R002Q严格镜像transition未通过；**不能认定这些就是误残留M20参数，也不能凭非对称断言它导致横移失败**。

### 4.2 动作与控制

【代码确认/产物确认】16D action先12腿后4轮，腿位置目标 `q_default + scale*a`：hipx=.125，其余腿=.25；轮速度目标=5a rad/s、offset0。腿Kp80/Kd2，轮Kp0/Kd.6。robot/SDK顺序每条腿插入wheel，映射：

`robot = policy[[0,1,2,12,3,4,5,13,6,7,8,14,9,10,11,15]]`。

证据：M20 `rough_env_cfg.py:115–121` 经S10继承；具体G796/AF run `actions,scene.robot.actuators`；`SDK/run_policy/s10_policy_runner.hpp:71–90,222–231,289–303,389–428`。

- 【产物确认】RL wrapper配置 `clip_actions=100`，action term另有 `clip={".*":[-100,100]}`。不是tanh[-1,1]输出。两层裁剪的确切前后关系需要对应版本Isaac wrapper/action类源码；不要把缩放后的clip也当作raw clip。
- 【代码确认】MuJoCo runner直接使用ONNX输出，保存raw last_action并缩放；该函数无同样的显式raw100/action-term裁剪。极端动作时一致性尚未证实。
- 【产物确认】Isaac dt=.005s，decimation4，policy50Hz；height_scanner周期.02，contact sensor周期.005、history3且track_air_time=true。PhysX articulation solver position4/velocity1，自碰撞关闭，gravity(0,0,-9.81)。
- 【产物确认】DR1 actuator delay整数0–1，DR0为0；当前DR2配置0–2。文档称“control frames”，但这里调用的是外部DelayedPDActuator，未读取其版本源码，**delay采样步对应物理步还是控制步未独立确认**，不能直接写20/40ms已测得。
- 【代码确认】没有发现有效action低通滤波；`action_smooth_l2` 是reward，不是执行滤波。没有command slew训练层；部署高速度分支另有ramp逻辑，不能等同DR。
- 【代码确认/产物确认】地面material μstatic=μdynamic=1、restitution=1、combine=multiply；但General/Teacher reset `M/events.py:20–56` 将机器人所有shape restitution写0，static=max(sample_static,sample_dynamic)。不能只抄地面restitution=1称机器人接触完全弹性。

## 5. Actor/Critic 观测与网络

以下以G796保存配置和AF保存配置为主，引用 `params/env.yaml:observations`，并对照 `M/observations.py:33–82`、`C/step_env_cfg.py:63–106`。slice是0起始、左闭右开。

| 项 | 维度 | B actor slice | Teacher actor/critic slice | 单位/坐标及来源 | scale/clip；B actor噪声 | 部署可得性 |
|---|---:|---|---|---|---|---|
| base_lin_vel | 3 | 不用 | 0:3 | m/s，body，仿真root_lin_vel_b | ×1，±100；Teacher无噪声 | 真值不可直接实机获得；B/A critic使用 |
| base_ang_vel | 3 | 0:3 | 3:6 | rad/s，body，IMU/仿真 | ×.25、clip±100；加性uniform±.2 | IMU可得，需标定 |
| projected_gravity | 3 | 3:6 | 6:9 | 无量纲，world重力方向转body | ×1、clip±100；uniform±.05 | 姿态估计可得 |
| velocity_commands | 3 | 6:9 | 9:12 | body vx,vy(m/s),wz(rad/s) | ×1、clip±100；无噪声 | 上层命令 |
| joint_pos | 16 | 9:25 | 12:28 | rad，policy顺序，q-q_default；函数先将4个轮角清零 | 不缩放、clip±100；B随后uniform±.01 | 编码器；轮角不应积累进入网络 |
| joint_vel | 16 | 25:41 | 28:44 | rad/s，policy顺序，相对default速度0 | ×.05、clip±100；uniform±1.5 | 编码器估计 |
| actions | 16 | 41:57 | 44:60 | ActionManager last_action | ×1、clip±100；无噪声 | 可维护；不是PD扭矩 |
| height_scan | 117 | 57:174 | 60:177 | m，z_hit_world-z_base_world | clip[-1,1]；G796 uniform±.02 | MuJoCo射线可得；真实感知合同未完成 |
| wheel_contact_state | 4 | 不用 | 177:181 | fl/fr/hl/hr；current_contact_time>0 | 无额外scale/clip；Teacher无噪声 | 当前是真值，不能默认实机可得 |
| wheel_contact_force | 4 | 不用 | 181:185 | 每轮world净接触力范数N，非xyz三维力 | ×.01、无clip；Teacher无噪声 | 需传感/估计，当前真值 |
| material_friction | 2 | 不用 | 185:187 | reset写入static/dynamic，环境级 | 无scale/clip；Teacher无噪声 | 当前特权量，非感知估计 |

【代码确认/产物确认】A actor=B前57D；A/B critic=真值线速度3+B全部174D，共177D，干净观测；Teacher=177+4+4+2=187D，actor与critic都启用特权量，`enable_corruption=false`。全部term history_length=0、group history_length=null，没有堆叠历史、独立历史编码器或GRU。B policy enable_corruption=true；因此轮角函数虽然清零，随后观测噪声仍可在B的4个轮角槽引入±.01，部署runner则严格零；不要把“函数清零”和“最终有噪张量严格零”混为一谈。

【代码确认】网络转换器 `T/cli_args.py:106–180` 将YAML旧式ActorCritic转换成RSL v5的两个MLPModel，actor带GaussianDistribution/log std、critic输出价值。A/B导出图实际为Gemm/ELU×3+Gemm，57/174→512→256→128→16，没有height CNN。Teacher当前同隐藏层，critic输出1；接触/摩擦是concat输入，没有独立地形latent编码器。

【代码确认/产物确认】warm-start Teacher有重要额外约束：`T/s10_teacher_warmstart.py:75–99` 的 `S10TeacherFirstLinear` 对输入按 `3:177、0:3、177:187` 分块运算，继承174D基线并增加13个特权列；W的resume_contract验证其运行时类及参数归属。它仍是线性层，不是GRU。续训需要 `--s10_teacher_first_linear_resume`，普通相同shape权重加载不自动保证相同浮点运算路径。

【产物确认】G796/AF `empirical_normalization=false`，转换后actor/critic obs normalization关闭；ONNX无normalizer节点。没有需要重置的循环隐状态；当前网络不保存归一化统计。raw action历史仍须episode/reset与切换一致。

**上一动作边界**：【代码确认】训练配置调用外部 `isaaclab.envs.mdp.observations:last_action`；共享reward读ActionManager action/prev_action；部署 `SDK/.../s10_policy_runner.hpp:414–415` 存raw actor输出。正常范围的3帧trace支持一致，但训练wrapper有裁剪而部署无同样裁剪，**对越界raw输出不能声明完全同义**。延迟后的实际执行目标/torque也不是last_action。

**高度图**：【代码确认】sensor相对base x=.3m、向下射线、跟随yaw，grid size1.8×1.2m、resolution.15、ordering=yx；结合117D run/模型与接口约定，13×9，base覆盖x=-.6..1.2、y=-.6...6，x为外层、y为内层，index=x_index×9+y_index。高度不是距传感器20m的range，而是地面world z减base world z。局部函数无invalid/dropout填补；clip不能修复NaN。测试脚本人为零填每4个点或200ms延迟属于evaluation干预，不是训练已覆盖真实LiDAR缺测。

【未知】真实LiDAR外参、缺图、时间戳、遮挡、age/invalid统一规则没有闭合；相邻当前runner订阅117个float，只检长度，未检finite/age，初始化为0。0高度值在这里意味着“与base等高”，不等于平地。证据 `SDK/run_policy/s10_policy_runner.hpp:154–169,409–412`。其当前仿真脚本未找到高度图publisher实现，而历史sim.log记过13×9感知；再次说明运行时历史版本不能由当前代码替代。

## 6. 五个目标任务、命令与地形课程

### 6.1 五个目标是否实际落地

| 用户目标 | 已有实现/训练/评测 | 尚未落实 |
|---|---|---|
| 20cm楼梯 | 【代码确认】独立Stairs系列存在，参数化每个踢面.08–.18m；General上下楼.08–.15m；【产物确认】旧规则矩阵最高.18m、WP18 specialist成功 | 【未知】20cm是每级/总高/标称障碍？没有确认20cm独立任务或20cm合格checkpoint |
| 40cm高台 | 【代码确认】Step-Perceptive .15–.40m与Step-Eval固定.40任务；4m宽box、11档；【产物确认】本机Step有2-iteration smoke，归档有旧台阶实验记录 | 【未知】未找到可信40cm成功评测；用户最终目标是登台稳定还是越过？当前Step谓词更接近四轮轮心进入并高于台面，但没有接触/驻留要求 |
| 平地 | 【代码确认】General57D/SpeedTurn57D及Perceptive混合任务；Teacher flat probe | 【产物确认】G796 Isaac平地/转向12/12、MuJoCo2/2；尚不能证明全速段/横移/接管初态全覆盖 |
| 鹅卵石路 | 【代码确认】random_rough静态heightfield近似；collision ablation还有离散障碍配置 | 【未知】没有以真实鹅卵石规格命名并验收的独立specialist；固定铺装还是动态石块无法确认 |
| 鹅卵石斜坡 | 【代码确认】粗糙地形和坡道分别有配置 | 【未知】未找到当前S10有效任务把真实鹅卵石几何与坡面叠加并训练/验收；不能由两类各自通过推出组合通过 |

### 6.2 参数实际如何生成

【代码确认】A `C/stairs_env_cfg.py:19–79` 调用Isaac `pyramid_stairs_terrain(difficulty,cfg)`，只改spawn origin；_stairs按级数和踏深计算platform_width：`18-2-2*step_width*(step_count-1)-1e-4`。地形18×18m、11行×12列、级数6/10/14/18、踏深.25/.30/.40、踢面.08–.18、border1、holes=false。台面宽不是独立固定2m，随组合变化。这里“净宽.490–.735m”只属于Straight-Stable**逻辑走廊**惩罚/终止，不能称已经生成这么窄的真实楼梯碰撞几何。

上楼origin=(.5,size_y/2,0)，世界+x。下楼由台阶高度与计算级数设置顶部origin=(size_x/2+.3,size_y/2,(num_steps+1)*height)，向+x下另一侧。传入函数与参数已核实；外部Isaac生成器内部精确顶面box计数未在本次读取范围获得，不把注释“exactly step_count”当作本次mesh测量。

【代码确认】Step `C/step_env_cfg.py:24–48` 将difficulty量化成 `min(int(d*11),10)/10`，调用box_terrain、spawn=(1,4,0)；box_height_range=.15–.40、platform_width4、double_box=false、8×8m。典型前沿相对spawn x=1、后沿x=5；R001另将旅行方向台面缩短到1m，横向6m，15cm固定高度。R001产物包含实际导入mesh raycast边界，不等于40cm高台。几何为垂直box，未配置圆角/斜前沿。

【代码确认/产物确认】B基线与当前Teacher七类课程使用 `C/general_env_cfg.py:72–87,188–248`，8×8m tile，10行20列，border20m，horizontal_scale.1、vertical_scale.005、slope_threshold.75：

| 类型 | 列数/占比 | 真正参数或函数用途 |
|---|---|---|
| flat_mild_slopes | 4/20% | HfPyramidSloped，slope_range=(0,tan12°)，platform2m |
| random_rough | 4/20% | HfRandomUniform，noise_range=(-.04,.04)m、noise_step.01、border.25；wrapper把端点乘difficulty，即最高8cm峰峰值，不是8cm高石块 |
| continuous_ramps | 3/15% | slope_range=(tan8°,tan20°)，数值是rise/run约.14054–.36397，不是直接传角度；不是rough叠加坡 |
| continuous_stairs | 3/15% | 上楼2列/10%，下楼1列/5%；踢面.08–.15、踏深.30、台面2、border.5 |
| single_curbs | 3/15% | box height .08–.20，4m台面，量化difficulty；不存在石子刚体 |
| slippery_patches | 2/10% | flat mesh；按整个env机器人材质改摩擦，不是沿路空间碎片patch |
| narrow_platform_edges | 1/5% | MeshGap gap宽.05–.20、platform2；名字不能解释成任意窄楼梯 |

外部heightfield生成器的采样插值/mesh三角化源码未本次打开；可确认调用类及本地difficulty缩放，不能伪称测得石块尺寸/间距。General57D旧任务有small_obstacles：12个静态heightfield障碍、宽.2–.9m、高.02–.08m、platform2m；它既不是当前G796七类地图，也不是动态鹅卵石。

【产物确认】G895 Stage2覆盖为replay五种各5%（flat/rough/ramp/slippery/gap）、curb45%(.08–.15)、upstairs30%(.08–.15)；配置函数 `C/general_env_cfg.py:400–445`；障碍列命令vx .25–.45且vy=wz=0，episode25s，初态x[-.15,.30]、y/yaw/速度0。已包含接近路面和障碍，但成功后立即timeout式终止，缺少独立通过后稳定驻留阶段。

### 6.3 命令、随机化和课程

【代码确认/产物确认】G796最终保存range vx[-.5,1.5]、vy[-.4,.4]m/s、wz[-1,1]rad/s，10s重采样；stop10%、pure yaw10%、其余80%混合，pure lateral=0。command curriculum运行时先将xy范围乘.3，再按tracking达到最大贡献80%扩展±.1，直至原range。**保存范围是最终配置，不证明整个run从第一步覆盖全range**。课程恢复后range/地形状态是否完整恢复，不能由PPO resume保证。

Teacher W/AF：vx[-1,1]、vy[-.4,.4]、wz[-1,1]，stop10%、pure yaw30%、normal60%、pure lateral0，关闭command curriculum；heading_command=false、rel_heading_envs=0，直接wz，不是heading target。`M/commands.py:118–218` 先把普通样本xy范数≤.2置零，再按special slot覆盖；所以低速普通xy采样会消失，显式special可绕过。这里有具体覆盖缺口，不能把yaw失败归因于完全没采过yaw。

A普通上楼vx.25–.45、vy/wz0，Stable vx.15–.40、vy±.12/wz±.25；Straight80% pure forward，其余原范围。A初始y±.10m、yaw±3°，速度0；Straight y±.03。B/W/AF reset x/y±.25m、yaw±π，vx/vy±.1、vz±.05、三轴角速度±.1，roll/pitch固定0；关节只恢复默认，无额外随机初始腿姿态。**没有找到用另一策略rollout末态初始化specialist的采样链**。

【代码确认/产物确认】DR1（G796）：普通static .7–1.2、dynamic .5–1.1；湿滑static .3–.7、dynamic .2–.6；质量×.95–1.05、COM±.01m、PD×.95–1.05、height±.02；push/external/inertia/base追加质量关闭。DR0（W/AF、G895）：普通1/1、湿滑.5/.4；mass/COM/PD扰动关闭、delay0、高度无噪；Teacher所有观测corruption关闭。DR2当前代码有height±.03、delay0–2、push xy±.2，但不能当成上述产物的训练条件。

【代码确认】General课程 `M/curriculums.py:58–125`：本次reset批中，episode>0且xy命令范数≥.1才eligible；根位置距origin的平面范数>tile宽/2=4m视为success。按各类本次eligible成功率>80%升、<20%降，最高级保持；没有要求同向越障或接触/恢复，也不必是上台。此函数**仍是小reset批即时统计**；Stage2专用函数另有跨episode累计门槛，不能把Stage2修复说成General/Teacher课程也已修复。低level与该行为的因果关系尚未验证。

A楼梯课程按四轮x过top并upright，Stable另加速度约束；成功升一级、失败降一级；difficulty主要改踢面高。各类坡度/box高度由外部生成器按difficulty使用，random_rough在本地显式缩放；由地形名不能推出石块可移动或粗糙斜坡。

## 7. 奖励、终止与 PPO/其他训练设置

### 7.1 全部启用奖励权重

【产物确认】下表从G796、G895和AF各自保存的 `params/env.yaml:rewards` 提取；“—”是未启用，不是缺省补值。W与AF只在xy函数不同，其他这份表的权重相同。

| reward | G796 | G895 | AF Teacher |
|---|---:|---:|---:|
| lin_vel_z_l2 | -.5 | -.5 | -.5 |
| ang_vel_xy_l2 | -.05 | -.05 | -.05 |
| flat_orientation_l2 | -1 | -1 | -1 |
| joint_torques_l2（腿） | -2.5e-5 | -2.5e-5 | -2.5e-5 |
| joint_acc_l2（腿） | -1e-9 | -1e-9 | -1e-9 |
| joint_acc_wheel_l2 | -5e-10 | -5e-10 | -5e-10 |
| joint_pos_limits（腿） | -5 | -5 | -5 |
| hipx_joint_pos_penalty | -3 | -3 | -3 |
| hipy_joint_pos_penalty | -.3 | -.3 | -.3 |
| knee_joint_pos_penalty | -.15 | -.15 | -.15 |
| joint_mirror | -.03 | -.03 | — |
| joint_power（腿） | — | — | -2e-5 |
| action_rate_l2 | -.01 | -.01 | -.01 |
| action_smooth_l2 | -.025 | -.025 | -.025 |
| undesired_contacts | -1 | -1 | -1 |
| contact_forces | -.0003 | -.0003 | -.0003 |
| track_lin_vel_xy_exp（名字不代表函数不变） | +5 | +5 | +5 |
| track_ang_vel_z_exp | +2 | +2 | +5 |
| stand_still | -1 | -1 | -1 |
| bad_orientation_penalty | -1000 | -1000 | -1000 |
| stage2_obstacle_success | — | +100 | — |

【代码确认】A当前普通楼梯：xy+3、yaw+.5、progress+2、stall-1、success+250、姿态-1、vz-.5；Stable将progress→+.5、vz→-2、wxy→-.1、action_rate→-.03、smooth→-.05、contact_forces→-.0003。Straight再加overflow-10、is_terminated-250。其余共享regularizer见继承链；**这组是当前默认，A499缺run YAML，不能宣称逐项就是当年配置**。Step当前eligible success+250；A将其None并用stairs success替代。Teacher删除stairs/step/gait/air-time/joint_mirror相关项；R002AA curb clearance reward只有专用旗标启用，AF中未启用。

### 7.2 关键公式和有效语义

【代码确认】`M/rewards.py`：

- `track_lin_vel_xy_exp:65–78`：exp(-||vxy-cxy||²/.5)，G796/G895权重5；yaw `309–319`：exp(-(wz-cwz)²/.5)，分别权重2/5。
- Teacher普通/W `81–98`：||cxy||<.05时2exp(-||vxy||²/.5)；否则exp(-||vxy-cxy||²/.5)+cxy·vxy。最后乘5，单项可超过5。
- AF `101–119`：||cxy||<.10仍用零命令项；否则exp(-2||vxy-cxy||²/||cxy||²)+clip(cxy·vxy/||cxy||²,-1,1)。不是单纯改权重，也不是新的任务推进奖励。
- `stairs_forward_progress:144–149` 奖励world vx截[-1,1]；`stairs_stall:152–163`：位于start_x=.25到top_x区间且world vx<.08惩罚。普通stairs未覆盖stall默认top_x=1.8，Stable才改8；因此不能把普通版stall描述为整段楼梯全程。
- `lin_vel_z_l2:1250–1256`是body vz²，`ang_vel_xy_l2:1259–1265`是body wx²+wy²，`flat_orientation_l2:1281–1290`是projected gravity的xy平方和；当前G/W/AF没有独立base-height目标奖励。
- `joint_pos_penalty:377–399`是关节偏差L2范数，非平方；低命令且低速度乘5。hipy/knee版本 `402–459` 在pure turn/side命令关掉，基下方9点地面均值相对origin高>.06m时乘.1；这不是对每条腿单独抬腿检测。
- `joint_torques_l2:252–256`是腿实际torque平方和；`joint_power:349–358`是Σ|qdot×tau|，只腿，不是包含四轮的整机COT；`joint_acc`腿轮分别有项。
- `action_rate_l2:259–262`是a_t-a_(t-1)平方和；`action_smooth_l2:264–278`为二阶差分a_t+a_(t-2)-2a_(t-1)，通过逐元素前两动作非零mask去掉不完整历史；这是近似history判据，不等于动作滤波。
- `undesired_contacts:1268–1278`统计contact history中非wheel body力>1N个数；`contact_forces:300–306`惩罚每轮history最大力超过100N的正超量之和。
- `bad_orientation_penalty:1591–1601`：gravity_z>0或任一|gravity_xy|>.7时1。乘-1000和dt后不是“每次跌倒罚1000”。
- 部分regularizer乘共享gait_level系数；S10 Step在初始化将terrain_mean设3并关闭gait curriculum以使继承正则有效（`C/step_env_cfg.py:57–58,157`）。总reward项按RewardManager乘control dt=.02；+250成功事件对应+5，+100对应+2。没有找到本地统一只保留正reward的额外总裁剪逻辑。

**滑移的事实**：【代码确认】`feet_slide:925–955` 用被选择wheel body的线速度减root线速度，再旋到body，取xy范数，乘接触门；不是接地点速度，也没用轮半径×轮角速度消除纯滚动。yaw版本加命令gate。但G796/G895/W/AF保存配置没有启用feet_slide或feet_slide_ang_z_cmd；Step在 `C/step_env_cfg.py:139–146` 把后者置0并禁用。**不能用这段未启用实现解释当前策略已发生的失败。**

### 7.3 成功与终止不是同一指标

【代码确认】Step success `M/curriculums.py:128–150`：四轮中心相对origin x>1、z>按level计算台高，并gravity_z<-.5。没有触地点/接触力/驻留/台面后沿上界检查；虽注释“on top”，严格说是进入高度区几何谓词。固定40cm evaluator `T/play.py:319–356` 明确fixed_step_height=.40，≥90%门槛，但未找到本次可确认的40cm通过结果。

Stairs `M/curriculums.py:217–246`：四轮x>top_x，upright；**不检查z或轮接触**。Stable额外|body vy|<.12、|body vz|<.20、||body wxy||<.70；没有持续驻留。Stage2以curb后沿x5、楼梯x3调用同谓词。

G796/W/AF训练终止：time_out（20/10s）、terrain_out_of_bounds（buffer.25，timeout类）、base_link非法接触>1N、bad_orientation_2（gravity_z>0或任一|gravity_xy|>.7）。不存在General独立登台成功终止。评测的非法接触与“任意非轮接触比率”也不同。

General held-out `T/play.py:832–1041`：每列单episode、固定level；前两列vx.3/.6，后两列原地wz±.5，其余vx.35。非转向按四轮x过阈值+upright；转向需撑到timeout、无fall/illegal且混合(vx,vy,wz)误差RMS<.35。该RMS混合m/s和rad/s，不能称纯线速度误差；success=true和timeout=true可同时出现。脚本exit0表示矩阵完整/有限值，不表示成功率通过。

R001另定义ascent保持.2s、traverse .25m、recovery保持.3s且速度误差限制，并要求≥8/10；旧宽平台的出口谓词不能替代此行为验收。MuJoCo U009采用waypoint成功，不能跨表直接计算统一成功率。

### 7.4 PPO设置

【产物确认】均PPO、MLP隐藏512/256/128、ELU、clip=.2、gamma=.99、lambda=.95、value_coef1、clipped_value=true、max_grad_norm1、desired_KL=.01、adaptive LR；normalization关闭、symmetry/rnd未启用。

| 参数 | G796 / G895 resolved | W / AF resolved |
|---|---|---|
| env并行 | 512 /512 | 256 /256 |
| rollout每env | 24 /24 | 1950 /1950 |
| 一update transition | 12288 | 499200 |
| epochs / minibatches | 5 /4 | 4 /20 |
| minibatch transitions（整除计算） | 3072 | 24960 |
| 每update optimizer steps | 20 | 80 |
| entropy coefficient | .003 | .001 |
| YAML learning_rate | 1e-4 | 1e-4；resume实际LR见3.3 |
| budget本段 | 400 /100 updates | 7 /1 updates |
| save_interval | 100 | 3 /1 |
| init_std字段 | .2 | 1.0；不代表resume后的实际std |
| normalize_advantage_per_mini_batch | false | false |

总训练量必须按每段新update相加，不按模型编号加一盲算；本地RSL resume迭代命名会重叠。AF exit1是训练后处理失败记录，当前helper代码已变化，不能靠当前“检查通过”推翻历史进程失败。

## 8. Teacher / Student / DAgger 的真实完成度

| 环节 | 审计判定与证据 |
|---|---|
| Teacher入口/环境/PPO/保存 | 【代码确认/产物确认】完整；C注册、train调用链、多个resolved YAML/PT/events/评测JSON |
| Teacher特权输入 | 【代码确认】actor与critic都用真实body线速度、4轮接触状态/净力幅值、2维摩擦、无噪height；没有terrain ID、逐轮terrain normal |
| Teacher质量 | 【产物确认】训练可优化不等于合格；W短平台0/10，AF横移错误。R002R功能等价、R002U控制复核等pass是局部门槛 |
| Student网络/历史窗口/GRU | 【未知】在当前source/scripts、任务注册、S10配置中未找到专门实现；文档R003只描述将来冻结Teacher后训练GRU |
| DAgger student rollout | 【未知】未找到S10学生执行、teacher逐步标注、采集策略混合的调用链 |
| 数据聚合/数据集/监督损失 | 【未知】未找到S10 DAgger聚合buffer、GRU监督优化器或对应数据产物；不能把PPO rollout buffer称DAgger数据集 |
| 蒸馏入口 | 【代码确认】train里出现通用Distillation字符串及resume分支，但无S10注册/可执行蒸馏合同；不能据此认定已实现 |
| 学生训练/导出/评测 | 【未知】已检索范围无Student run、checkpoint、训练日志或hidden-state ONNX；【用户自述】未开始训练，与本地记录相符 |
| HLC | 【推断】仍条件触发计划；文档R004要求GRU LLC通过、真实高度图稳定后再考虑 |

证据：`docs/finals/development_progress.md:410–423,496–503`；`C/__init__.py`；`T/train.py:870–948`；本次对source/scripts的GRU/DAgger/student/distill搜索仅发现状态说明、通用占位及无关motion数据代码。该结论不扩张为“用户其他磁盘上也不存在Student”。

## 9. MuJoCo 验证、部署与策略切换

### 9.1 训练到推理的对应

【代码确认】`SDK/state_machine/quadruped_wheel/rl_control_state.hpp:128–151` 默认从SDK policy/policy.onnx加载，可用模型路径参数选择主/楼梯/下楼/speedturn；本次没有读取进程环境变量，所以**当前正在加载的模型未知**。具体U009产物则记录了G796导出的真实文件路径。

【代码确认】SDK runner验证一个输入/一个输出，仅接受57或174输入、16输出，不接受187D Teacher及GRU hidden-state接口；`s10_policy_runner.hpp:114–130`。导出脚本存在但Teacher合格导出未证实。A/B ONNX图元数据已安全读取：官方opset18，stable499/G796 opset11；不能将导出成功当推理成功。

【产物确认】`artifacts/finals/interface_trace/mujoco_runner.jsonl`有3帧sensor/assembled observation/raw action/decoded command；`docs/finals/s10_interface_contract.md:73–77`记录历史核验observation与decoder最大误差0、ONNX raw误差1.07e-6。本次读取trace结构和runner，但未重跑ONNX数值检查；这是历史局部数值证据，既非全时段动力学对齐，也非实机证明。

【代码确认】相邻当前MuJoCo：`SDK/interface/robot/simulation/mujoco_simulation_ros2.py:30–42,107,351–362`，physics dt=.001s，PD力矩=Kp(qtarget-q)+Kd(vtarget-v)+tau_ff，MJCF电机腿ctrlrange±50、轮±14。训练physics dt=.005，两者policy名义50Hz，仿真积分与接触求解器不同；没有同初态四工况Isaac/MuJoCo响应成对证据。轮axis与policy顺序静态一致，不等于全部动力学一致。

【代码确认】比赛 `SDK/S10_description/s10_mjcf/mjcf/S10_track.xml` include S10.xml/scene.xml/track_overlay.xml；scene从STL mesh加载，轴scale=(.00075,.00075,.0005)。训练为参数化heightfield/box/stairs。未重建这些比赛STL的几何测量，不能拿WP编号反推本次20/40cm规格。来源相同机器人URDF也不能证明比赛terrain与训练terrain相同。

### 9.2 切换系统：历史与当前拆开

| 要素 | 证据与结论 |
|---|---|
| 在线切换存在吗 | 【代码确认】每个getRobotAction先UpdatePolicySelection；键盘TogglePolicy通过共享进程slot切换；【产物确认】`<DEPLOY_ROOT>/artifacts/manual_policy_stable499.log`含多次Active model stairs/default；所以不能写“只有离线选checkpoint” |
| 高层输入 | 【代码确认】当前已找到的是人工键盘/slot；本仓库router YAML按预设waypoint segment，不是已训练感知地形分类器/HLC |
| 模型兼容 | 【代码确认】runner:244–285要求secondary/down/speedturn输入维度==primary；174D796+57D499直接共同加载会抛widths differ |
| 进入/退出/滞回 | 【代码确认】当前人工selection仅按slot，没有地形滞回、最短驻留或进入状态检查；历史router产物有align/climb_ready/exit/recover，但当前源码未定位 |
| 对齐配置 | 【代码确认】`scripts/tools/s10_wp28_router_aligned_open.yaml`写ready_dwell0、lateral .20m、heading3.5°、entry yaw .50、align yaw .50、timeout40s；这些只是候选参数，不等于执行生效 |
| 历史恢复与abort | 【产物确认】归档WP17→19 JSON证实align超时/retry/no-progress/最终safe_hold发生；这是回退动作链被触发的证据，**不是恢复成功** |
| 动作连续性 | 【代码确认】`SDK/.../s10_policy_runner.hpp:138–151` 切换时last/current/tmp action全部置0；未见blending。与本仓库interface_contract第19行“切换保留共享raw action”冲突 |
| 历史/GRU状态 | 当前MLP无GRU状态；没有历史堆叠。last_action清零已明确；Student未来接管隐状态协议尚未实现 |
| 接管分布训练 | 【未知】没有specialist从general轨迹接管状态采样/训练证据；现有reset来自人为范围 |
| 已测试范围 | 人工default↔stairs有日志；预加载stairs-down有日志，不能当下楼在线切换成功。自动router历史有失败记录；当前五目标自动切换连续成功矩阵缺失 |

【推断】路线D最准确的等级是：**已有技能模型、人工runtime selection、历史自动router运行证据和候选参数；当前完整自动切换组合及失败恢复成功尚未证实**。尤其不能把旧“官方57D+楼梯57D”的切换记录套到“感知174D+楼梯57D”。

## 10. 已证实问题、风险与待确认事项

仅列影响顾问判断的9项；不以通用RL经验充数。

### A. 已证实的问题

1. **部分评测汇总不自洽。** 【产物确认】G895原始profiles重算32/60、楼梯6/9、湿滑2/6，而summary31/60、5/9、0/6且分类合计29。影响精确退化幅度与checkpoint排序。最小材料：该评测执行命令、生成时checkpoint/evaluator版本及未覆盖原始输出，确定哪版为canonical。
2. **当前runner不能直接承载174D+57D组合，且切换记忆合同冲突。** 【代码确认】runner244–285宽度相等检查；138–151清零动作，反于interface_contract:19。影响D是否已交付。最小验证材料：实际使用runner源码/构建版本，以及同一次通用→楼梯→通用trace（双方输入、动作、slot/phase）。
3. **当前Teacher缺横移，平台目标未过。** 【产物确认】AF lateral-left vy=-.002361、right=+.015947m/s，符号均错；W短平台四项0/10。影响蒸馏资格及“单策略全地形”判断。最小材料：被用户选中的具体新候选及同口径九命令/平台评测；没有新候选则无需假设已有改进。
4. **G895保留普通能力失败、历史router有实际abort。** 【产物确认】平地/转向12/12→6/12；归档router89.2s后耗尽重试。影响“越障增强无副作用”“楼梯成功即可完整路线成功”判断。最小材料：相同初态、同runner/模型组合的连续切换评测，而非另一个单技能视频。

### B. 值得验证的风险

5. **训练课程成功与障碍验收不等义，且General仍按小reset批升降。** 【代码确认】M/curriculums.py:79–95仅用径向位移>4m；TB多数mean_level远小于1。【推断】训练可能主要停留低难度，难以由高tracking reward推最高地形能力；尚未证明课程是根因。最小材料：每类episode数、level驻留、障碍实际接触/通过漏斗。
6. **跨运行时尚有延迟/极值动作/高度图失效语义空缺。** 【代码确认】Isaac/ MuJoCo physics .005/.001；runner无height age/finite检查、初值0；wrapper/action裁剪与runner不同。【未知】DelayedPD的delay时间单位未读到外部实现。影响sim-to-sim及部署鲁棒性。最小材料：对应Isaac版本实现片段、同初态响应trace、实际感知消息合同。

### C. 关键未知

7. **目标几何及成功定义未冻结。** 【未知】20cm是每级还是整体、40cm上台还是越过、鹅卵石是否动态及坡度/负载未由本地材料确定。当前Step几何谓词不能替用户作答。最小材料：目标尺寸图/规则文字、成功保持时间、方向/宽度/失败标准。
8. **旧产物的完整生成环境缺失。** 【产物确认】A499原始run/PT/YAML未找到；G/Teacher git snapshot遗漏untracked关键源文件，部分部署源码与历史日志不同。影响复现、恢复训练、归因。最小材料：选定checkpoint的resolved配置、启动命令、源码快照/构建版本；无需提供秘密或整个系统目录。
9. **实机与真实外感知验收未知。** 【未知】没有可确认的实机episode、传感器时序/外参、真实摩擦估计或安全接管trace。影响“可部署”而非仅“可导出”的判断。最小材料：机器人实际控制接口版本、少量带命令/状态/时间戳的实机记录及现场安全约束。

### 外部顾问最需要用户补充的事项

以下问题不能由已读取材料直接回答：

1. 五项目标的最终规则：20cm具体含义、40cm登台/越过及稳定驻留、石子固定/可动、石块尺寸/间距/坡度范围、是否要求下楼/倒退及真实负载。
2. 本次转向specialist后，正式冻结的**模型全路径和组合**是哪一组：174D796、旧57D General/官方、stable499还是另有候选？历史研究文档是否仅作归档？
3. 目前实际运行的自动router在哪里、对应哪一份源码/构建？能否提供一次完整通用→楼梯→通用及失败回退的记录？已有人工切换事实无需再询问。
4. 是否能补A499原始训练run和G895评测版本链，用于解释132/132文档记载和summary/profiles矛盾？
5. 是否已有本报告范围之外的实机/真实高度图资料或Student代码？若有，只需提供对应目录与产物，而非把计划当已完成。

## 附录：最小可定位材料

### A. 决定性代码索引

| 定位 | 作用 |
|---|---|
| `AGENTS.md:1–15` | 本机优先、未经同意不使用子代理；本次只新报告边界优先于追加开发经验的常规规则 |
| `C/__init__.py:6–112` | S10 Step/Stairs/General/Teacher任务注册 |
| `C/step_env_cfg.py:24–48,55–106,134–172` | 单平台、S10资产、height、命令与终止覆盖 |
| `C/stairs_env_cfg.py:19–79,83–207` | 上下楼生成、blind actor、Stable/Straight差异 |
| `C/general_env_cfg.py:188–248,318–445,468–657` | 混合地形、DR、Stage2、Teacher观测与奖励 |
| `C/agents/rsl_rl_ppo_cfg.py:9–100` | 当前PPO默认；不能代替旧run配置 |
| `source/rl_training/rl_training/assets/deeprobotics.py:126–203` | URDF/预转换USD、PD、默认姿态 |
| `M/observations.py:33–82` | 轮角处理、高度符号、轮接触/摩擦 |
| `M/commands.py:118–218` | 实际命令采样/阈值/special覆盖 |
| `M/curriculums.py:58–150,217–335,355–440` | 各课程与success判据 |
| `M/rewards.py:65–163,252–319,377–459,925–980` | 核心奖励公式、滑移具体语义 |
| `T/train.py:783–1043,1192–1225` | 配置覆盖、wrapper、runner、加载保存与执行 |
| `T/cli_args.py:106–180` | RSL-RL旧policy字段转actor/critic MLP |
| `T/s10_teacher_warmstart.py:75–99` | 特殊首层计算/恢复 |
| `T/play.py:319–356,832–1041,1416–1797` | 40cm、General held-out、R001评测 |
| `SDK/run_policy/s10_policy_runner.hpp:114–169,244–285,389–428` | 部署输入合同、切换、height订阅、action decoder |

### B. 外部顾问阅读顺序

1. `G/2026-08-26_13-27-20_finals-stage1-longer-seed42/params/{env,agent}.yaml`及`model_796.pt`：普通地形基线。
2. `E/isaac_model796_seed10042.json`、10043/10044同名文件：现存逐场景成功矩阵。
3. `G/2026-08-27_12-33-17_finals-stage2-100-v2-seed42/params/{env,agent}.yaml`、`E/stage2_100_model895_general_seed*.json`和`stage2_100_model895_summary.json`：退化及统计冲突。
4. `E/paper_r0_summary.json`：严格短平台行为判据、checkpoint元数据及负结果。
5. `ET/r002w/{resume_contract,checkpoint_screening,candidate_platform,candidate_slippery}.json`：可追踪Teacher候选及未通过的任务收益。
6. `ET/r002af/{training_metrics,command_matrix,r002af_summary}.json`及AF run两份YAML：最新训练及多轴失败。
7. `pretrained/s10/s10_stairs_stable_up_57d_model499.onnx`、`<DEPLOY_ROOT>/artifacts/finals/u009/wp18_ab/stairs_stable_wp18_summary.json`：楼梯模型与真实MuJoCo分段证据。
8. `archive/preliminary_20260820/artifacts/s10_competition_wp_videos_20260820/raw/m499_direct_open/wp18_19/17_19_m499-direct-open_seed42.json`：已有自动router失败链。
9. `SDK/run_policy/s10_policy_runner.hpp`与`<DEPLOY_ROOT>/artifacts/manual_policy_stable499.log`：当前人工runtime切换及其限制。

### C. 三段最小决定性实现摘录

【代码确认】高度确实是相对base高度（`M/observations.py:53`）：

```python
return sensor.data.ray_hits_w[..., 2] - asset.data.root_pos_w[:, 2].unsqueeze(1)
```

【代码确认】General课程的success不是障碍通过（`M/curriculums.py:80–83`）：

```python
distance = torch.linalg.vector_norm(
    asset.data.root_pos_w[ids, :2] - env.scene.env_origins[ids, :2], dim=1
)
success = eligible & (distance > terrain.cfg.terrain_generator.size[0] / 2)
```

【代码确认】当前部署切换会清零动作记忆（`SDK/run_policy/s10_policy_runner.hpp:144–148`）：

```cpp
if (selected == active_policy_) return;
active_policy_ = selected;
last_action_eigen.setZero(action_dim);
current_action_eigen.setZero(action_dim);
tmp_action_eigen.setZero(action_dim);
```

本报告中的“未找到”均限定于本工作区及其明确引用的本地部署材料。没有因不可访问或缺失而连接服务器、读取凭据或用通用经验补造事实。

