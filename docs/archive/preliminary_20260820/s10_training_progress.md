# S10 训练进度

本文件记录可复现的训练设计、结果和带触发条件的后续尝试。未实际运行的结果不记为完成。

## 当前基线

- 官方 57 维 actor 热启动为 174 维 actor；新增 117 个高度图输入权重初始为零。
- actor/critic 输入为 174/177，动作 16 维，command 保持 `[vx, vy, wz]`。
- 11 级单台阶 curriculum：15 cm 起步，每级 2.5 cm，最高 40 cm。
- 60% episode 使用低速正向攀爬命令；其余 40% 保留站立、横移、前后、转向和混合命令。
- 只有低速正向样本参与升降级：成功 `+1`，episode 结束未成功 `-1`，其他命令不改变 level。四个轮心都越过平台前缘、轮心高于平台面且机身直立时立即成功结束；不要求四轮同一帧都有接触，避免把短暂卸载但已经完整越过前缘的样本误判为失败。
- 速度跟踪仍是主奖励；`eligible_step_success_bonus=250` 只在 eligible episode 首次满足成功终止时触发。RewardManager 乘 `dt=0.02` 后一次性增加 `+5` return；没有 climb mode、gait state machine 或足端轨迹奖励。
- S10 不使用 M20 的 gait curriculum；继承的 torque、action smoothness、joint mirror 和 contact-force regularizer gate 固定为 1。
- M20 的关节加速度权重不能直接用于更轻、等效关节惯量约为 M20 35%～40% 的 S10。S10 使用 `joint_acc_l2=-1e-8`、`joint_acc_wheel_l2=-5e-9`，使 warm-start 实测加速度惩罚与速度跟踪奖励处于同一量级。
- Curriculum 的 eligible episode 是 `vx=0.15～0.6 m/s`、`|vy|<=0.05 m/s`、`|wz|<=0.05 rad/s` 的低速纯前进样本；非 eligible episode 不升也不降。按当前采样比例，约 61% episode eligible。

## 已运行实验

| 日期 | 实验 | 结果 | 结论 |
|---|---|---|---|
| 2026-08-16 | 8 env × 1 iteration warm-start smoke | 退出码 0，生成 warm-start checkpoint | 训练 pipeline 可运行 |
| 2026-08-16 | warm-start actor，固定 40 cm，1 episode | 0/1 成功，退出码 1 | 仅验证评估入口；未进行长训练 |
| 2026-08-16 | checkpoint/ONNX 检查 | 174→16，新增 117 列为零，导出成功 | 权重迁移和导出契约正确 |
| 2026-08-16 | 2048 env × 1 iteration | 退出码 0；49,152 steps；10,207 steps/s | 无 OOM、NaN 或 device-lost |
| 2026-08-16 | 4096 env × 1 iteration | 退出码 0；98,304 steps；17,256 steps/s；活动期采样显存约 5.4 GiB（非峰值） | 当前 RTX 4090 可显式使用 4096 env |
| 2026-08-16 | 4096 env × 50 iterations，M20 原始加速度权重 | 退出码 0；4,915,200 steps；约 25.9k steps/s；`joint_acc_l2=-41.53`、`joint_acc_wheel_l2=-31.21`，跟踪奖励合计 `+2.86`；level mean 最高 0.0060、最终 0.0058 | Pipeline 和 level 更新正常，但加速度惩罚淹没主奖励；该组只作为旧权重诊断基线 |
| 2026-08-16 | 4096 env × 50 iterations，S10 平衡权重与 curriculum 诊断 | 退出码 0；4,915,200 steps；约 26.6k steps/s；最终加速度惩罚合计 `-4.23`、跟踪奖励合计 `+3.59`；eligible 平均 59.1%，结束帧 success 平均 0.63%、最高 5.28%；level mean 最终/最高 0.0087 | 奖励量级已处于同一数量级；其他命令不计为失败，但 success 没有跨步锁存，0.63% 不能当作真实越障成功率 |
| 2026-08-16 | 4096 env × 100 iterations，四轮接触平台即成功终止 | 退出码 0，无 OOM/NaN/device-lost；9,830,400 steps；平均约 18.2k steps/s；eligible 平均 58.8%，严格四轮 eligible success 平均 0.44%、最高 2.81%、最终 0.83%；level mean 最高 0.0114、最终 0.0113；最终加速度惩罚合计 `-2.87`、跟踪奖励合计 `+2.76` | 成功终止与 curriculum 能正常联动，后半程成功信号增加但仍稀疏；新旧成功定义严格程度不同，不能直接用百分比横比；尚不能从未分桶日志判断是否应提高速度下限 |
| 2026-08-16 | `model_99`，固定 40 cm、`vx=0.30 m/s`、确定性 actor、100 episodes | 严格四轮成功 0/100，姿态跌倒 5/100，平均越障时间无值；未达到 90% 阈值，评估按设计返回 1 | 当前 checkpoint 尚无可靠的 40 cm 越障能力；该结果不区分速度不足、接近台阶后的动作失败或四轮接触条件未满足 |
| 2026-08-16 | `model_99` 高度×速度矩阵，每格 32 episode | 确定性 actor，共 640 episode；正式四轮几何成功集中在 15～20 cm，25/30/40 cm 全部为 0 | `0.15 m/s` 明显偏慢，`0.45～0.60 m/s` 较好；速度不能解释 25 cm 以上完全失败 |
| 2026-08-16 | `model_99` 真实成功轨迹侧视骨架 | 15 cm、`vx=0.45 m/s`，env 69 从 `t=0.00 s` 记录到 `t=3.34 s`；25 FPS、85 个真实采样帧，GIF 含结尾停留共 4.40 s；成功帧四轮接触均为 true；JSON、PNG 和 GIF 已归档到 `archive/preliminary_20260820/artifacts/` | 可视化来自 checkpoint 重放的 Isaac body 坐标，不是手工摆姿、插值或生成式示意图；生成流程见 `s10_training.md` |
| 2026-08-17 | 官方 ONNX fresh warm-start，最终几何条件，4096 env 长训 | 原计划 2000 iterations；在 iter 1332 主动停止，约 131M steps、1 h 23 min，无 OOM/NaN；mean level 在 iter 151 达最高 0.1753，之后长期回落到接近 0；停止前最近 100 iter eligible success 平均 0.98% | 进程稳定但训练目标塌缩；mean reward 升高主要来自速度跟踪和长 episode，不能代表越障改善 |
| 2026-08-17 | 同一长训 `model_100` 与 `model_1300` 高度×速度矩阵 | `model_100` 在 15 cm 四档为 `12.5/18.8/37.5/21.9%`，20 cm 仅 0.60 m/s 为 9.4%；`model_1300` 仅 15 cm、0.60 m/s 为 6.2%，其余全部为 0 | 早期 checkpoint 对 15 cm 有改善；继续 PPO 后策略退化为大多超时且不越障，应保留 `model_100`，不从 `model_1300` 续训 |
| 2026-08-17 | 从 `model_100` 加 `eligible_step_success_bonus`，4096 env × 100 iterations | 退出码 0，9,830,400 steps，最终 `model_199`；15 cm、0.60 m/s 从 21.9% 升到 50.0%；20 cm、0.45/0.60 m/s 为 6.2/3.1%；25/30/40 cm 全 0 | 一次性 `+5` bonus 能增强高速 15 cm 越障，但没有产生 25 cm 以上的抬腿策略，也没有阻止训练末段 eligible success 回落 |
| 2026-08-17 | `model_199` 比赛 MuJoCo 地图路径第 16 waypoint 重放 | 使用路径第 16 项（YAML `index:15`，`11.1225,33.0075,0.1`）并跟随下一 waypoint；0.60 m/s；机器人最多前进 1.24 m，base z 最高 0.737 m 后后翻，未越过约 37.5 cm 高差 | Isaac 15–20 cm 的改善没有迁移成比赛地图该处的可靠成功；真实 qpos 与 GIF 已归档到 `archive/preliminary_20260820/artifacts/` |

旧的 0.63% 是结束帧口径，不能当作真实越障率。四轮同时接触条件也已由矩阵证明过严；当前训练成功条件最终确定为四轮轮心几何上台且机身直立。

## 固定高度与速度矩阵

2026-08-16 使用 `model_99.pt`、确定性 actor、每格 32 episode。评估保留现有 eval 环境的摩擦、初始关节和初始横向/偏航随机性；禁用质量、惯量、质心和执行器增益随机化。正式成功条件为四个轮心都越过前缘、都高于平台面且机身直立：

| 台阶高度 | 0.15 m/s | 0.30 m/s | 0.45 m/s | 0.60 m/s |
|---:|---:|---:|---:|---:|
| 15 cm | 3.1% | 12.5% | 21.9% | 21.9% |
| 20 cm | 0% | 3.1% | 9.4% | 9.4% |
| 25 cm | 0% | 0% | 0% | 0% |
| 30 cm | 0% | 0% | 0% | 0% |
| 40 cm | 0% | 0% | 0% | 0% |

- 15 cm 的平均首次四轮越过时间依次为 `4.88/4.82/4.95/4.15 s`；20 cm 仅后三档成功，依次为 `6.80/3.22/4.73 s`。
- 同一批 episode 若使用旧机身条件，15 cm 四档为 `3.1/15.6/40.6/25.0%`，20 cm 为 `3.1/9.4/18.8/12.5%`。旧条件会在后轮尚未完整越过时提前成功。
- 若额外要求四轮同一帧都有接触，15 cm 仅 `0/3.1/3.1/0%`，20 cm 仅 `0/0/0/3.1%`。该条件会误伤轮子短暂卸载的完整越障，因此不再作为 curriculum 成功定义。
- 同一矩阵的官方 actor warm-start 对照：正式四轮几何成功只在 15 cm、`0.30/0.60 m/s` 出现 `6.2/3.1%`，20 cm 及以上全部为 0。当前 Isaac 任务没有复现原验证环境中 20～30 cm 的能力；`model_99` 相对 warm-start 有改善而非退化。

### 最终几何条件长训 checkpoint 对比

2026-08-17 使用同一确定性矩阵入口、每格 32 episode：

| checkpoint | 台阶高度 | 0.15 m/s | 0.30 m/s | 0.45 m/s | 0.60 m/s |
|---|---:|---:|---:|---:|---:|
| `model_100` | 15 cm | 12.5% | 18.8% | 37.5% | 21.9% |
| `model_100` | 20 cm | 0% | 0% | 0% | 9.4% |
| `model_100` | 25/30/40 cm | 0% | 0% | 0% | 0% |
| `model_1300` | 15 cm | 0% | 0% | 0% | 6.2% |
| `model_1300` | 20/25/30/40 cm | 0% | 0% | 0% | 0% |
| `model_199`（bonus） | 15 cm | 0% | 0% | 0% | 50.0% |
| `model_199`（bonus） | 20 cm | 0% | 0% | 6.2% | 3.1% |
| `model_199`（bonus） | 25/30/40 cm | 0% | 0% | 0% | 0% |

`model_1300` 几乎没有跌倒或越界，而是大多运行到 timeout；这不是成功条件过严造成的漏计，而是后期策略已经基本不完成越障。

当前服务器可稳定使用 `--num_envs=4096`。相比 2048 env，容量 smoke 吞吐约提升 69%；但在修正训练目标前不应继续增加 iterations。

## 正式训练观察项

- 观察 `Curriculum/terrain_levels/mean_level` 是否离开 level 0 并持续向 40 cm 推进。
- `Curriculum/terrain_levels/eligible_fraction`、`eligible_success_rate`、`move_up_rate`、`move_down_rate`：区分命令采样、真实成功和升降级结果。
- 长训验收时再按 15、25、30、35、40 cm 分级统计 eligible episode 成功率；短 smoke 不增加 level histogram。
- `track_lin_vel_xy_exp`、`flat_orientation_l2`、`joint_pos_limits` 和各 termination 比例。
- 完整 WASD 命令上的速度跟踪是否相对 warm-start 明显退化。
- GPU 显存、steps/s 和是否出现 NaN、OOM 或 Vulkan device-lost。

## 条件触发的后续尝试

按顺序一次只改一项：

1. 已完成：从官方 actor fresh warm-start 使用最终四轮几何条件；`model_100` 改善 15 cm，但继续训练后 curriculum 和矩阵均塌缩。
2. 已完成：从 `model_100` 加一次性 `+5` eligible success bonus；15 cm 高速成功率提高，但 25 cm 以上仍为 0，比赛地图约 37.5 cm 重放失败。
3. 下一步先对齐比赛地图该处与 Isaac 的接近距离、台阶碰撞几何、动力学和高度图数值，再决定是否增加足端/轮心抬升 shaping；不继续盲目增加 bonus 或 iterations。
4. 若提高速度下限后仍出现“reward 上升、越障下降”，增加一个很小的 eligible forward-progress 奖励；先不加高度奖励，避免原地抬升取巧。
5. 若能越过前缘但经常在台阶上翻倒，先检查 `flat_orientation_l2`、非法接触和 reset 统计；只有正常俯仰仍被明显压制时，才继续降低姿态惩罚。
6. 若 level 能上升但频繁在相邻等级间震荡，先增加升降级的连续成功/失败确认次数，而不是增加复杂奖励。
7. 若 WASD 跟踪退化，先提高对应命令采样比例或降低 60% 攀爬占比；不增加 command 维度。
8. 若动作抖动或接触冲击明显，先调整现有 action-rate、smoothness、torque、contact-force 权重；不增加 gait 状态机。
