"""Isaac Lab config/contract check; does not create a physics environment or PPO run."""

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import gymnasium as gym
import torch
from types import SimpleNamespace

from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.rough_env_cfg import (
    DeeproboticsM20RoughEnvCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.flat_m20_env_cfg import (
    DeeproboticsS10FlatM20EnvCfg, DeeproboticsS10FlatM20PPORunnerCfg,
)
from rl_training.tasks.manager_based.locomotion.velocity.mdp import rewards


def main():
    original = DeeproboticsM20RoughEnvCfg()
    cfg, ppo = DeeproboticsS10FlatM20EnvCfg(), DeeproboticsS10FlatM20PPORunnerCfg()
    assert "flat_m20_env_cfg" in gym.spec("Flat-M20-57D-Deeprobotics-S10-v0").kwargs["env_cfg_entry_point"]
    assert cfg.scene.num_envs == 4096 and ppo.max_iterations == 800 and not ppo.resume
    assert ppo.num_steps_per_env == 24 and ppo.policy.init_noise_std == 1.0
    assert ppo.algorithm.learning_rate == 1e-3 and ppo.algorithm.schedule == "adaptive"
    assert ppo.algorithm.num_learning_epochs == 5 and ppo.algorithm.num_mini_batches == 4
    assert cfg.sim.dt * cfg.decimation == 0.02 and cfg.sim.dt == 0.0025
    assert cfg.scene.contact_forces.update_period == cfg.sim.dt
    assert cfg.scene.terrain.terrain_generator is None and cfg.scene.terrain.terrain_type == "plane"
    assert cfg.scene.height_scanner is None and cfg.scene.height_scanner_base is not None
    assert all(getattr(cfg.curriculum, name) is None for name in ("terrain_levels", "command_levels", "gait_level"))
    assert rewards.gait_level == 1.0
    for name, term in vars(original.rewards).items():
        if term is not None and hasattr(term, "weight"):
            actual = getattr(cfg.rewards, name)
            assert actual is not None and actual.weight == term.weight, name
            if name not in ("stand_still", "hipx_joint_pos_penalty"):
                assert actual.func == term.func, name
    for name in ("feet_air_time_ang_z_M20", "feet_slide_ang_z_cmd", "rotation_gait_status", "rotation_gait_symmetry"):
        assert getattr(cfg.rewards, name).weight != 0
    assert not any(getattr(cfg.rewards, name, None) is not None for name in (
        "flat_reference", "zero_velocity_cost", "zero_wheel_velocity_cost", "stairs_progress", "eligible_step_success_bonus"
    ))
    assert cfg.rewards.track_lin_vel_xy_exp.func == rewards.track_lin_vel_xy_exp
    assert cfg.actions.joint_pos.joint_names == cfg.leg_joint_names
    assert cfg.actions.joint_vel.joint_names == cfg.wheel_joint_names and cfg.actions.joint_vel.scale == 5.0
    assert len(cfg.joint_names) == 16 and len(cfg.leg_joint_names) == 12
    assert cfg.observations.policy.base_lin_vel is None and cfg.observations.critic.base_lin_vel is not None
    for group in (cfg.observations.policy, cfg.observations.critic):
        assert group.height_scan is None and not group.enable_corruption
        assert group.joint_pos.params["asset_cfg"].preserve_order
        assert group.joint_vel.params["asset_cfg"].joint_names == cfg.joint_names
    assert all(a.min_delay == a.max_delay == 0 for a in cfg.scene.robot.actuators.values())
    assert not cfg.commands.base_velocity.heading_command and cfg.commands.base_velocity.rel_zero_vel_envs == 0.2
    assert cfg.commands.base_velocity.resampling_time_range == (10.0, 10.0)

    # A moving command must not be treated as standing, even with a motionless body.
    command = torch.tensor([[0., 0., 0.], [0., 0., .25], [0., .25, 0.]])
    data = SimpleNamespace(joint_pos=torch.full((3, 16), .1), default_joint_pos=torch.zeros(3, 16),
                           root_lin_vel_b=torch.zeros(3, 3))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)},
                          command_manager=SimpleNamespace(get_command=lambda _: command))
    for name in ("stand_still", "hipx_joint_pos_penalty"):
        term = getattr(cfg.rewards, name)
        cost = term.func(env, **term.params)
        assert cost[0] > 0 and torch.equal(cost[1:], torch.zeros(2)), name
    observation = cfg.observations.policy.joint_pos.func(env, **cfg.observations.policy.joint_pos.params)
    assert observation.shape == (3, 16) and not observation[:, -4:].any()
    assert observation[:, :12].eq(.1).all()
    print("S10_FLAT_M20_CONFIG_CHECK_OK: 4096 x 800, M20 rewards/PPO, S10 gates/order, no PPO executed")


try:
    main()
finally:
    app.close()
