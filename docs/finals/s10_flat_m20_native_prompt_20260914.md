# 新对话执行：M20 Flat 原生配方＋S10 model0 热启动

在 `D:/Desktop/Code/rl_training` 执行本轮平地基础步态训练。先读取 AGENTS.md 和 `docs/finals/s10_flat_m20_native_20260914.md`。此前安排对话只准备代码并做零 PPO 检查，没有开始本轮 PPO。

## 用户已确认

- 当前云服务器 `paratera-rl-new`，4096 个并行环境。
- 先完成 1000 次新增 PPO，做阶段评估并交付给我看；本轮累计上限 5000 次，不直接把上限当作本阶段目标，不叠加任何旧预算。
- 从官方 `pretrained/s10/policy.onnx` actor 热启动；critic、optimizer、探索分布和迭代计数全部新建，初始 std=1。不得从之前平地研究 checkpoint 恢复。
- 任务：`Flat-M20-Native-57D-Deeprobotics-S10-v0`。不使用旧 Flat-M20、R2、R3 配置。
- 不使用子代理，不连接或控制实机，不停止其他任务。若要新增 A/B 训练，先询问用户有没有必要。

## 冻结配方

新配置直接继承上游 M20 Flat。恢复 `.005×4` 物理/控制周期、原生随机化及 policy 噪声、0–1 子步执行器延迟、航向生成、原生采样比例、`lr=1e-3 adaptive`、跟踪奖励 `std=sqrt(.5)`，以及全部奖励函数、参数、终止和 curriculum 的原生行为。上游版本固定为 `6d317dfb33060226139e38600510e1751372eb5d`。

只适配 S10 资产/电机参数、关节观测顺序和日志名称；actor 热启动是用户指定的初始化差异。轮角原值清零后仍按 M20 加 policy 噪声。不要把 critic 观测 scale 改成旧 S10 版本。

原生 Flat 关闭地形课程，M20 关闭速度课程；全局 gait_level 在新进程为0，部分奖励实际乘零。这是本次要复现的源码行为，不要擅自强设为1或启用另一套课程。航向生成器最终仍向 actor 提供 yaw-rate，不能把绝对航向塞进57D转速槽。

不增加参考动作、BC、保留损失、残速奖励，不修改门控、命令比例或动作限幅，不套用第三轮分组 KL 停止规则。保留原生 adaptive 和只读 M20 遥测；非有限数值或运行错误应保存可得现场并停止报告，不能静默改配方后继续算同一次实验。

## 执行

### 先同步并核对实际执行的代码，再启动 PPO

本地与服务器不会自动同步。服务器主目录 `/data/rl_training` 不是本轮最新版，不可直接在该目录运行训练。准备目录 `/data/rl_training/experiments/s10_flat_m20_native_20260914` 已完成零 PPO 检查，但也不能当作永远与本地一致。

2026-09-14 的只读核对见本地 `artifacts/s10_flat_m20_native_20260914/source_sync_check.json`：准备目录与本地的 173 个受检文件中 172 个一致，`s10_flat_acceptance.py` 仅报告文字仍写死“8个物理子步”，本地已改为读取实际 decimation；准备目录另有 31 个本地不存在的旧 Python 脚本。新任务配置、训练入口、奖励/命令/PPO、S10 资产和官方 ONNX 一致。这是当时的快照，启动时仍须核对当前文件。

1. **以本地当前工作区文件为准，包括未提交改动。** 在服务器 `/data/rl_training/experiments/` 下建立独立正式训练目录，从本地打包传入 `source/`、`scripts/`、`compose.yaml`、本轮文档和 AGENTS.md。代码目录从干净目录建立，不向旧代码树叠加覆盖，也不只依赖 git commit 或旧 `prepared_code.tar.gz`。保留准备目录及其他任务原样。
2. 核对相对路径集合和 SHA-256：至少覆盖 `source/`、`scripts/` 全部 Python 文件、包元数据、compose、本轮指令文档、官方 `pretrained/s10/policy.onnx` 和 S10 全部 USD/URDF/网格文件。模型子模块的导入依赖也须齐全。服务器已有的模型和 `cached_assets` 可复用；从服务器复制的受检资产必须与本地相同。排除 `__pycache__`、日志和训练输出，保存双方清单及差异结果到交付目录；缺失、内容差异和多余代码必须在训练前解决，不能只比较两边都有的文件。
3. 复用已验收的镜像 `rl-training:isaaclab-2.3.2`，准备检查使用的 image ID 是 `sha256:ced1adf5d96c0472dde5b5743a2b4367133d739b124e07726d4c02457a499cd4`。在正式目录运行 compose，确认宿主机该目录实际挂载到 `/workspace/rl_training`，容器工作目录及 Python 实际加载的 `rl_training`、任务配置和训练入口均来自此处。不能只确认宿主机文件存在，却运行镜像内旧副本或另一目录。记录正式目录、镜像 ID、挂载、模块路径和完整启动命令。
4. 对照本地 `artifacts/s10_flat_m20_native_20260914/native_check.json` 及保存配置，确认训练相关代码、模型和运行环境与已验收版本一致后复用物理检查；文档或上述报告文字变化不需要重复 GPU 检查。若存在影响训练/仿真的变化，先查明并按必要范围运行 `scripts/reinforcement_learning/rsl_rl/test_s10_flat_m20_native.py` 零 PPO 检查，不能用旧结果替变化后的版本背书。冻结正式目录后再开始训练，运行期间不从本地覆盖该目录。

正式入口：

```text
scripts/reinforcement_learning/rsl_rl/train.py --headless --task Flat-M20-Native-57D-Deeprobotics-S10-v0 --num_envs 4096 --seed 42 --max_iterations 1000 --actor_onnx pretrained/s10/policy.onnx --run_name native1000
```

云端只允许额外关闭天空 HDR、命令调试箭头等显示项，以及把资源路径指向已有 cached_assets；记录这些显示差异，不能借此关闭噪声或随机化。保留原生随机初始 episode 时钟。从 PowerShell 向 SSH 传脚本时清除 CR，避免把回车拼进 Kit 资源路径。

启动后核对实际落盘 env/agent/train_cfg、actor 热启动记录和初始 checkpoint：actor 来自官方、std=1、critic新建、optimizer为空、计数0、环境4096。配置不一致时先修正启动接线，不能继续训练名称相同但配方不同的任务。

## 1000 次后的观察与交付

不要只看总奖励，也不要因为早期严格停车未通过而临时调参或中止正常学习。

1. 用训练遥测报告实际命令分布、航向/速度误差、分项实际奖励贡献、episode长度、终止、学习率、KL和探索std走势。
2. 复用 play.py 的 `--s10_flat_eval --flat_acceptance` 做固定三轴指令验收；新任务已接入名义评估，评估时关闭随机化/噪声/延迟，训练保持原样。官方model0与最终1000模型使用本次`.005×4`相同条件各评估一次，不直接复用旧`.0025×8`数字冒称严格对照。
3. 逐方向报告前进、后退、侧移、转向的实际三轴速度和RMSE，以及归零后的残速、5秒漂移、跌倒/碰撞。保留原严格评分，同时说明幅值响应和跨轴运动。文件序号和完成更新数分开，不能把model_0_actor_warmstart计为一次更新。
4. 交付少量固定回合的原速对比录像，覆盖直行、侧移、转向和停车。保留checkpoint和实际配置；研究ONNX用真实仿真观测验证，不以导出成功代替行为达标。
5. 更新本轮记录、development_progress.md和development_experience.md，报告实际更新数、时间和资源；退出本任务容器。先交付1000次结果供我观察，不自动跑满5000，不覆盖官方模型。
