from isaaclab.utils import configclass

from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.agents.rsl_rl_ppo_cfg import (
    DeeproboticsM20RoughPPORunnerCfg,
)


@configclass
class DeeproboticsS10StepPPORunnerCfg(DeeproboticsM20RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_s10_step"
        self.empirical_normalization = False
        self.policy.init_noise_std = 0.3
        self.policy.actor_hidden_dims = [512, 256, 128]
        self.policy.critic_hidden_dims = [512, 256, 128]
        self.policy.activation = "elu"
        self.algorithm.learning_rate = 3.0e-4
        self.algorithm.schedule = "adaptive"
        self.algorithm.desired_kl = 0.01


@configclass
class DeeproboticsS10Stairs57DPPORunnerCfg(DeeproboticsS10StepPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_s10_stairs_57d"
        self.max_iterations = 3000
        self.policy.init_noise_std = 0.2
        self.algorithm.learning_rate = 1.0e-4


@configclass
class DeeproboticsS10StairsDown57DPPORunnerCfg(DeeproboticsS10Stairs57DPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_s10_stairs_down_57d"


@configclass
class DeeproboticsS10StairsStable57DPPORunnerCfg(DeeproboticsS10Stairs57DPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "deeprobotics_s10_stairs_stable_57d"
        self.max_iterations = 500
        self.algorithm.learning_rate = 3.0e-5
