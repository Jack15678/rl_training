import gymnasium as gym

from . import agents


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
    id="Step-Eval-Perceptive-Deeprobotics-S10-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.step_env_cfg:DeeproboticsS10StepEvalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DeeproboticsS10StepPPORunnerCfg",
    },
)
