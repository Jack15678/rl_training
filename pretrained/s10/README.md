# 官方 S10 model0

本轮四个训练方向的统一 actor 来源为 [policy.onnx](policy.onnx)。

- 来源：官方 S10 policy；与此前保存的官方文件 SHA-256 一致。
- SHA-256：`0ac99f3093d4a984d7587b88d57300cbf7ec2f788401dfa1570d1e4800568f6b`。
- 网络：`57 → 512 → 256 → 128 → 16`，隐藏层 ELU。
- 接口：57D 本体感知／指令／上一动作，16D 腿部关节位置目标与轮速目标。
- ONNX 提供 actor，不包含本地 PPO 的 critic、optimizer 或训练进度。

本轮所称 model0 指这份官方 actor 起点。训练入口通过 `--actor_onnx pretrained/s10/policy.onnx` 创建新的 PPO run；生成的 `model_0_actor_warmstart.pt` 是该 run 的初始化快照。其他实验中的同名 model0 文件不自动具备这一来源。

对于 174D actor，复用 [现有热启动工具](../../scripts/reinforcement_learning/rsl_rl/onnx_actor_warmstart.py) 将前 57D 权重复制、新增 117D 高度图权重清零，其余层保持一致。critic、optimizer、探索分布和进度按新配置建立。

平地、楼梯、鹅卵石、高台阶各自从此文件初始化；不同方向不相互继承本轮或历史训练后的权重。旧 stable499 模型已移至 [历史模型归档](../../archive/finals_hlc_llc_20260906/pretrained/s10/s10_stairs_stable_up_57d_model499.onnx)。

验证命令：

```text
python scripts/reinforcement_learning/rsl_rl/test_onnx_actor_warmstart.py
```

该测试验证 ONNX 对照及 57D／174D 权重迁移，不代表物理控制和新任务能力已通过。

