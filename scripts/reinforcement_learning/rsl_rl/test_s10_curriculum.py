import unittest
from types import SimpleNamespace

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import torch

from rl_training.tasks.manager_based.locomotion.velocity.mdp.curriculums import (
    eligible_step_success_bonus,
    s10_stairs_success,
    s10_stairs_terrain_levels,
    s10_step_command_eligible,
    s10_step_success,
    s10_step_terrain_levels,
)


class _Terrain:
    def __init__(self):
        self.terrain_levels = torch.tensor([0, 1, 0, 10])
        self.max_terrain_level = 11

    def update_env_origins(self, env_ids, move_up, move_down):
        self.terrain_levels[env_ids] += move_up.long() - move_down.long()


class _Scene:
    def __init__(self):
        self.terrain = _Terrain()
        self.env_origins = torch.zeros(4, 3)
        wheel_pos = torch.tensor(
            [
                [[1.1, 0.0, 0.25]] * 4,
                [[1.1, 0.0, 0.25], [1.1, 0.0, 0.25], [0.9, 0.0, 0.25], [0.9, 0.0, 0.25]],
                [[1.1, 0.0, 0.25]] * 4,
                [[1.1, 0.0, 0.50]] * 4,
            ]
        )
        names = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]
        find_bodies = lambda _: (list(range(4)), names)
        self.robot = SimpleNamespace(
            data=SimpleNamespace(
                body_pos_w=wheel_pos,
                projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 4),
                root_lin_vel_b=torch.zeros(4, 3),
                root_ang_vel_b=torch.zeros(4, 3),
            ),
            find_bodies=find_bodies,
        )

    def __getitem__(self, name):
        return getattr(self, name)


class TestS10Curriculum(unittest.TestCase):
    def test_updates_only_eligible_episodes_and_reports_rates(self):
        commands = torch.tensor([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, 0.0, 0.0]])
        env = SimpleNamespace(
            scene=_Scene(),
            command_manager=SimpleNamespace(get_command=lambda _: commands),
        )

        self.assertEqual(s10_step_success(env).tolist(), [True, False, True, True])
        self.assertEqual(s10_step_command_eligible(env).tolist(), [True, True, False, True])
        self.assertEqual(eligible_step_success_bonus(env).tolist(), [True, False, False, True])
        result = s10_step_terrain_levels(env, torch.arange(4))

        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [1, 0, 0, 10])
        self.assertAlmostEqual(result["mean_level"].item(), 2.75)
        self.assertAlmostEqual(result["eligible_fraction"].item(), 0.75)
        self.assertAlmostEqual(result["eligible_success_rate"].item(), 2 / 3)
        self.assertAlmostEqual(result["move_up_rate"].item(), 1 / 3)
        self.assertAlmostEqual(result["move_down_rate"].item(), 1 / 3)

    def test_continuous_stairs_success_updates_height_level(self):
        scene = _Scene()
        scene.robot.data.body_pos_w[:, :, 0] = torch.tensor(
            [[2.0] * 4, [2.0, 2.0, 1.7, 2.0], [2.0] * 4, [2.0] * 4]
        )
        env = SimpleNamespace(scene=scene, episode_length_buf=torch.ones(4, dtype=torch.long))

        self.assertEqual(s10_stairs_success(env).tolist(), [True, False, True, True])
        scene.robot.data.root_lin_vel_b[0, 1] = 0.2
        self.assertEqual(
            s10_stairs_success(env, max_lateral_speed=0.12).tolist(),
            [False, False, True, True],
        )
        result = s10_stairs_terrain_levels(env, torch.arange(4))

        self.assertEqual(scene.terrain.terrain_levels.tolist(), [1, 0, 1, 10])
        self.assertAlmostEqual(result["success_rate"].item(), 0.75)
        self.assertAlmostEqual(result["move_up_rate"].item(), 0.5)
        self.assertAlmostEqual(result["move_down_rate"].item(), 0.25)

    def test_continuous_stairs_curriculum_ignores_initial_reset(self):
        scene = _Scene()
        scene.robot.data.body_pos_w[:, :, 0] = 2.0
        env = SimpleNamespace(scene=scene, episode_length_buf=torch.zeros(4, dtype=torch.long))

        result = s10_stairs_terrain_levels(env, torch.arange(4))

        self.assertEqual(scene.terrain.terrain_levels.tolist(), [0, 1, 0, 10])
        self.assertEqual(result["eligible_fraction"].item(), 0.0)
        self.assertEqual(result["success_rate"].item(), 0.0)
        self.assertEqual(result["move_up_rate"].item(), 0.0)
        self.assertEqual(result["move_down_rate"].item(), 0.0)


if __name__ == "__main__":
    program = unittest.main(exit=False)
    simulation_app.close()
    if not program.result.wasSuccessful():
        raise SystemExit(1)
