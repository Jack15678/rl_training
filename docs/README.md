# 文档索引

## 当前四方向训练

涉及实机感知或部署，先查 [S10 实机硬件与传感器](finals/s10_hardware_and_sensors.md)：用户确认配置、待核对接口、原始确认表及其对训练的约束。

1. [当前进度](finals/development_progress.md)：四个方向独立从官方 model0 开始的状态与执行约定。
2. [开发经验](finals/development_experience.md)：本轮新信息、运行环境与验证结果。
3. [官方 model0](../pretrained/s10/README.md)：唯一官方 actor 来源、57D／174D 热启动语义。
4. [平地训练思路](finals/training_plan_flat.md)：57D 基础控制、反馈时序、多轴跟踪与停止；[首轮验证结果与论文基准](finals/s10_flat_validation_results_20260906.md)、[第二轮奖励诊断与结果](finals/s10_flat_round2_results_20260906.md)、[第三轮行为保持与早停结果](finals/s10_flat_round3_results_20260907.md)。
5. [楼梯训练思路](finals/training_plan_stairs.md)：专家参考、双雷达高度图、缺测处理与感知历史恢复。
6. [鹅卵石训练思路](finals/training_plan_cobblestone.md)：固定石面、坡道、地图覆盖与滚动接触。
7. [高台阶训练思路](finals/training_plan_high_step.md)：完整专家攀爬、分阶段可见性与上台验收。
8. [训练方向与论文](finals/specialist_training_ideas_zijian_20260906.md)：方向来源、文献和可借鉴实现。
9. [S10 接口参考](finals/s10_interface_contract.md)：观测、动作与已有跨运行时证据。

## 历史归档

- [HLC／LLC 与 Teacher–Student 尝试](archive/finals_hlc_llc_20260906/README.md)：已结束路线的实验总结、原始记录与文件移动清单。
- [初赛归档](archive/preliminary_20260820/)：已整理的初赛材料，保持原状。

新输出使用 `logs/`、`artifacts/finals/`、`exported/finals/` 和 `releases/finals/` 下各方向独立目录。历史大文件位于本地 `archive/`，不进入当前训练自动选模范围。
