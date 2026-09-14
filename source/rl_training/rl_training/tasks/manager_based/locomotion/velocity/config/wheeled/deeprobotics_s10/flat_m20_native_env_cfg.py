"""M20 Flat recipe with only the S10 asset and ordered joint observations adapted."""

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from rl_training.assets.deeprobotics import DEEPROBOTICS_S10_PRECONVERTED_CFG
from rl_training.tasks.manager_based.locomotion.velocity import mdp
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.flat_env_cfg import (
    DeeproboticsM20FlatEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.agents.rsl_rl_ppo_cfg import (
    DeeproboticsM20FlatPPORunnerCfg,
)


@configclass
class DeeproboticsS10FlatM20NativeEnvCfg(DeeproboticsM20FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = DEEPROBOTICS_S10_PRECONVERTED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        for group in (self.observations.policy, self.observations.critic):
            # Wheel articulation indices need not equal slots in the ordered observation.
            group.joint_pos.func = mdp.s10_joint_pos_rel
            group.joint_pos.params = {
                "asset_cfg": SceneEntityCfg("robot", joint_names=self.joint_names, preserve_order=True),
                "wheel_count": 4,
            }
            group.joint_vel.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=self.joint_names, preserve_order=True
            )
        self.disable_zero_weight_rewards()


@configclass
class DeeproboticsS10FlatM20NativePPORunnerCfg(DeeproboticsM20FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "s10_flat_m20_native_20260914"
