import gymnasium as gym

for group in ("A", "B", "C", "D", "E"):
    gym.register(
        id=f"Flat-M20-Phase{group}-59D-Deeprobotics-S10-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.flat_m20_phase_env_cfg:DeeproboticsS10FlatM20Phase{group}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.flat_m20_phase_env_cfg:DeeproboticsS10FlatM20PhasePPORunnerCfg",
        },
    )

for group in ("A", "B"):
    gym.register(
        id=f"Flat-M20-R2{group}-57D-Deeprobotics-S10-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.flat_m20_round2_env_cfg:DeeproboticsS10FlatM20Round2{group}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.flat_m20_round2_env_cfg:DeeproboticsS10FlatM20Round2PPORunnerCfg",
        },
    )

from . import agents

gym.register(
    id="Flat-TurnStop-R2-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_turn_stop_round2_env_cfg:DeeproboticsS10FlatTurnStopRound2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.flat_turn_stop_round2_env_cfg:DeeproboticsS10FlatTurnStopRound2PPORunnerCfg",
    },
)

gym.register(
    id="Flat-TurnStop-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_turn_stop_env_cfg:DeeproboticsS10FlatTurnStopEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.flat_turn_stop_env_cfg:DeeproboticsS10FlatTurnStopPPORunnerCfg",
    },
)

gym.register(
    id="Flat-M20-Native-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_m20_native_env_cfg:DeeproboticsS10FlatM20NativeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.flat_m20_native_env_cfg:DeeproboticsS10FlatM20NativePPORunnerCfg",
    },
)

gym.register(
    id="Flat-M20-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_m20_env_cfg:DeeproboticsS10FlatM20EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.flat_m20_env_cfg:DeeproboticsS10FlatM20PPORunnerCfg",
    },
)

gym.register(
    id="Flat-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:DeeproboticsS10Flat57DEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.flat_env_cfg:DeeproboticsS10Flat57DPPORunnerCfg",
    },
)


gym.register(
    id="Step-Perceptive-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.step_env_cfg:DeeproboticsS10StepEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10StepPPORunnerCfg",
    },
)

gym.register(
    id="Stairs-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_env_cfg:DeeproboticsS10Stairs57DEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10Stairs57DPPORunnerCfg",
    },
)

gym.register(
    id="Stairs-Down-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_env_cfg:DeeproboticsS10StairsDown57DEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10StairsDown57DPPORunnerCfg",
    },
)

gym.register(
    id="Stairs-Stable-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_env_cfg:DeeproboticsS10StairsStable57DEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10StairsStable57DPPORunnerCfg",
    },
)

gym.register(
    id="Stairs-Down-Stable-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_env_cfg:DeeproboticsS10StairsDownStable57DEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10StairsDownStable57DPPORunnerCfg"
        ),
    },
)

gym.register(
    id="Stairs-Straight-Stable-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_env_cfg:DeeproboticsS10StairsStraightStable57DEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10StairsStraightStable57DPPORunnerCfg"
        ),
    },
)

gym.register(
    id="Step-Eval-Perceptive-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.step_env_cfg:DeeproboticsS10StepEvalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10StepPPORunnerCfg",
    },
)

gym.register(
    id="General-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.general_env_cfg:DeeproboticsS10General57DEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10General57DPPORunnerCfg",
    },
)

gym.register(
    id="General-Perceptive-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.general_env_cfg:DeeproboticsS10GeneralPerceptiveEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10GeneralPerceptivePPORunnerCfg"
        ),
    },
)


gym.register(
    id="General-SpeedTurn-57D-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.general_env_cfg:DeeproboticsS10GeneralSpeedTurn57DEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10GeneralSpeedTurn57DPPORunnerCfg"
        ),
    },
)

for task_id, env_cfg in (
    ("UnevenStairs-Open-57D-Deeprobotics-S10-v0", "DeeproboticsS10UnevenStairsOpenEnvCfg"),
    ("UnevenStairs-Closed-57D-Deeprobotics-S10-v0", "DeeproboticsS10UnevenStairsClosedEnvCfg"),
    ("DiscreteObstacle-Open-57D-Deeprobotics-S10-v0", "DeeproboticsS10DiscreteObstacleOpenEnvCfg"),
    ("DiscreteObstacle-Closed-57D-Deeprobotics-S10-v0", "DeeproboticsS10DiscreteObstacleClosedEnvCfg"),
):
    gym.register(
        id=task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.collision_reflex_env_cfg:{env_cfg}",
            "rsl_rl_cfg_entry_point": (
                f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10CollisionAblationPPORunnerCfg"
            ),
        },
    )


for suffix, config in (("C", "Control"), ("R", "Residual")):
    gym.register(
        id=f"Flat-M20-R3{suffix}-57D-Deeprobotics-S10-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.flat_m20_round3_env_cfg:DeeproboticsS10FlatM20Round3{config}EnvCfg",
                "rsl_rl_cfg_entry_point": f"{__name__}.flat_m20_round3_env_cfg:DeeproboticsS10FlatM20Round3PPORunnerCfg"},
    )
