# Flat phase A/B/C：各续训400次

用户于2026-09-17明确要求：C在B基础上启用`feet_air_time_ang_z_M20`，仅该项绕过`gait_level=0`，不将全局值设为1；A/B/C并行各续训400次。

| 组 | 起点 | 奖励变化 | 终点 |
|---|---|---|---|
| A | A500 `model_499.pt` | 原A配方 | 累计900 |
| B | B500 `model_499.pt` | 原B配方 | 累计900 |
| C | B500 `model_499.pt` | B + yaw air-time取消gait缩放 | 累计900 |

每组4096环境、24步rollout、400次PPO；累计新增117,964,800条转移。恢复actor、critic、Adam、探索log-std和优化器学习率，计数从500继续；仿真状态重新建立，不声称逐位重放历史随机数流。保存累计600/700/800/900四个checkpoint。新目录`artifacts/s10_flat_phase_abc_20260917`；原500轮实验保持原样。

C沿用该项原权重50、腾空阈值0.2秒、yaw门槛`abs(wz_cmd)>0.1`、足高阈值0.0。原公式在首次落脚时累计`last_air_time - 0.2`，短腾空也可能产生负值；足高判断、航向命令课程和其他奖励均未修改。全局gait_level始终0，其余受此系数控制的项保持原行为。

实现：共享奖励函数增加默认`use_gait_level=True`参数，仅C配置设置False。CPU检查`python scripts/reinforcement_learning/rsl_rl/test_s10_flat_phase_c.py`覆盖正负转向、混合、非yaw指令、接触序列、短/长腾空和默认零缩放。实际环境启动还核对配置差异及逐张量恢复状态。

执行与评估结果将在完成后追加；当前不预先声明效果改善。验收沿用之前37指令×10名义副本、目标轴逐2秒窗80%–120%、非目标轴串扰及持续机身/轮布局旋转标准。
