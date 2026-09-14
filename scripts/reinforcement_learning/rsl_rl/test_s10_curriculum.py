import unittest
from types import SimpleNamespace

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import torch
from isaaclab.managers import SceneEntityCfg

from rl_training.tasks.manager_based.locomotion.velocity.mdp.curriculums import (
    eligible_step_success_bonus,
    s10_mixed_terrain_levels,
    s10_stairs_success,
    s10_stairs_terrain_levels,
    s10_step_command_eligible,
    s10_step_success,
    s10_step_terrain_levels,
)
from rl_training.tasks.manager_based.locomotion.velocity.mdp.events import set_s10_terrain_friction
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_s10.general_env_cfg import (
    DeeproboticsS10GeneralPerceptiveEnvCfg,
    S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES,
    S10_GENERAL_PERCEPTIVE_TERRAINS_CFG,
    configure_s10_domain_randomization,
)
from rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards import (
    _s10_stairs_corridor_state,
    _s10_stairs_corridor_width,
)


class _Terrain:
    def __init__(self):
        self.terrain_levels = torch.tensor([0, 1, 0, 10])
        self.terrain_types = torch.tensor([5, 5, 14, 14])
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


    def test_general_perceptive_slippery_columns_get_low_friction(self):
        class RootView:
            def __init__(self):
                self.materials = torch.ones((4, 2, 3))

            def get_material_properties(self):
                return self.materials.clone()

            def set_material_properties(self, materials, _):
                self.materials = materials

        root_view = RootView()
        robot = SimpleNamespace(root_physx_view=root_view)
        terrain = SimpleNamespace(terrain_types=torch.tensor([0, 17, 18, 19]))

        class Scene:
            num_envs = 4

            def __getitem__(self, _):
                return robot

        scene = Scene()
        scene.terrain = terrain
        env = SimpleNamespace(scene=scene, device="cpu")
        set_s10_terrain_friction(
            env,
            None,
            SceneEntityCfg("robot"),
            slippery_type_range=(17, 19),
            normal_static_range=(1.0, 1.0),
            normal_dynamic_range=(1.0, 1.0),
            slippery_static_range=(0.5, 0.5),
            slippery_dynamic_range=(0.4, 0.4),
        )

        torch.testing.assert_close(
            env.s10_material_properties,
            torch.tensor([[1.0, 1.0], [0.5, 0.4], [0.5, 0.4], [1.0, 1.0]]),
        )

    def test_general_perceptive_interface_contract(self):
        cfg = DeeproboticsS10GeneralPerceptiveEnvCfg()
        expected_joints = [
            "fl_hipx_joint", "fl_hipy_joint", "fl_knee_joint",
            "fr_hipx_joint", "fr_hipy_joint", "fr_knee_joint",
            "hl_hipx_joint", "hl_hipy_joint", "hl_knee_joint",
            "hr_hipx_joint", "hr_hipy_joint", "hr_knee_joint",
            "fl_wheel_joint", "fr_wheel_joint", "hl_wheel_joint", "hr_wheel_joint",
        ]

        self.assertEqual(cfg.joint_names, expected_joints)
        self.assertEqual(cfg.actions.joint_pos.joint_names, expected_joints[:12])
        self.assertEqual(cfg.actions.joint_vel.joint_names, expected_joints[12:])
        self.assertEqual(cfg.actions.joint_pos.scale, {".*_hipx_joint": 0.125, "^(?!.*_hipx_joint).*": 0.25})
        self.assertEqual(cfg.actions.joint_vel.scale, 5.0)
        self.assertEqual(cfg.actions.joint_pos.clip, {".*": (-100.0, 100.0)})
        self.assertEqual(cfg.actions.joint_vel.clip, {".*": (-100.0, 100.0)})

        scanner = cfg.scene.height_scanner
        self.assertEqual(scanner.offset.pos, (0.3, 0.0, 20.0))
        self.assertEqual(scanner.ray_alignment, "yaw")
        self.assertEqual(scanner.pattern_cfg.resolution, 0.15)
        self.assertEqual(scanner.pattern_cfg.size, (1.8, 1.2))
        self.assertEqual(scanner.pattern_cfg.ordering, "yx")
        self.assertEqual(cfg.observations.policy.height_scan.clip, (-1.0, 1.0))

        self.assertEqual(cfg.decimation, 4)
        self.assertEqual(cfg.sim.dt, 0.005)
        leg = cfg.scene.robot.actuators["leg"]
        wheel = cfg.scene.robot.actuators["wheel"]
        self.assertEqual((leg.stiffness, leg.damping, leg.effort_limit, leg.velocity_limit), (80.0, 2.0, 50.0, 25.76))
        self.assertEqual((wheel.stiffness, wheel.damping, wheel.effort_limit, wheel.velocity_limit), (0.0, 0.6, 14.0, 65.5))

    def test_general_perceptive_randomization_stages(self):
        stage_zero = DeeproboticsS10GeneralPerceptiveEnvCfg()
        configure_s10_domain_randomization(stage_zero, 0)
        self.assertIsNone(stage_zero.events.randomize_rigid_body_material)
        self.assertIsNone(stage_zero.events.randomize_push_robot)
        self.assertIsNone(stage_zero.observations.policy.height_scan.noise)
        self.assertEqual(stage_zero.scene.robot.actuators["leg"].max_delay, 0)

        stage_two = DeeproboticsS10GeneralPerceptiveEnvCfg()
        configure_s10_domain_randomization(stage_two, 2)
        self.assertEqual(stage_two.domain_randomization_stage, 2)
        self.assertEqual(stage_two.scene.robot.actuators["leg"].max_delay, 2)
        self.assertEqual(
            stage_two.events.terrain_friction.params["normal_dynamic_range"], (0.3, 1.1)
        )
        self.assertEqual(
            stage_two.events.terrain_friction.params["slippery_dynamic_range"], (0.2, 0.6)
        )
        self.assertEqual(
            (stage_two.observations.policy.height_scan.noise.n_min, stage_two.observations.policy.height_scan.noise.n_max),
            (-0.03, 0.03),
        )

    def test_general_perceptive_reward_baseline(self):
        rewards = DeeproboticsS10GeneralPerceptiveEnvCfg().rewards
        self.assertEqual(
            {
                "track_lin_vel_xy_exp": rewards.track_lin_vel_xy_exp.weight,
                "track_ang_vel_z_exp": rewards.track_ang_vel_z_exp.weight,
                "lin_vel_z_l2": rewards.lin_vel_z_l2.weight,
                "ang_vel_xy_l2": rewards.ang_vel_xy_l2.weight,
                "joint_acc_l2": rewards.joint_acc_l2.weight,
                "joint_acc_wheel_l2": rewards.joint_acc_wheel_l2.weight,
                "action_rate_l2": rewards.action_rate_l2.weight,
                "action_smooth_l2": rewards.action_smooth_l2.weight,
            },
            {
                "track_lin_vel_xy_exp": 5.0,
                "track_ang_vel_z_exp": 2.0,
                "lin_vel_z_l2": -0.5,
                "ang_vel_xy_l2": -0.05,
                "joint_acc_l2": -1.0e-9,
                "joint_acc_wheel_l2": -5.0e-10,
                "action_rate_l2": -0.01,
                "action_smooth_l2": -0.025,
            },
        )

    def test_general_perceptive_terrain_mix_matches_planned_proportions(self):
        self.assertEqual(tuple(S10_GENERAL_PERCEPTIVE_TERRAIN_CATEGORIES.values()), (4, 4, 3, 3, 3, 2, 1))
        self.assertEqual(S10_GENERAL_PERCEPTIVE_TERRAINS_CFG.num_cols, 20)
        self.assertAlmostEqual(
            sum(terrain.proportion for terrain in S10_GENERAL_PERCEPTIVE_TERRAINS_CFG.sub_terrains.values()), 1.0
        )


    def test_mixed_terrain_categories_update_independently(self):
        terrain = SimpleNamespace(
            terrain_levels=torch.ones(12, dtype=torch.long),
            terrain_types=torch.tensor([0] * 4 + [1] * 4 + [2] * 4),
            max_terrain_level=10,
            cfg=SimpleNamespace(terrain_generator=SimpleNamespace(size=(8.0, 8.0))),
        )
        terrain.update_env_origins = lambda ids, up, down: terrain.terrain_levels.__setitem__(
            ids, terrain.terrain_levels[ids] + up.long() - down.long()
        )
        root_pos = torch.zeros(12, 3)
        root_pos[:4, 0] = 5.0
        root_pos[8:10, 0] = 5.0
        robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=root_pos))

        class Scene:
            env_origins = torch.zeros(12, 3)

            def __getitem__(self, _):
                return robot

        scene = Scene()
        scene.terrain = terrain
        commands = torch.tensor([[0.5, 0.0, 0.0]] * 12)
        env = SimpleNamespace(
            scene=scene,
            episode_length_buf=torch.ones(12, dtype=torch.long),
            command_manager=SimpleNamespace(get_command=lambda _: commands),
        )
        result = s10_mixed_terrain_levels(
            env,
            torch.arange(12),
            terrain_type_names=("easy", "hard", "mixed"),
            terrain_type_column_counts=(1, 1, 1),
        )

        self.assertEqual(terrain.terrain_levels.tolist(), [2] * 4 + [0] * 4 + [1] * 4)
        self.assertEqual(result["easy_success_rate"].item(), 1.0)
        self.assertEqual(result["hard_success_rate"].item(), 0.0)
        self.assertEqual(result["mixed_success_rate"].item(), 0.5)

    def test_stairs_corridor_width_anneals_to_target(self):
        env = SimpleNamespace(num_envs=2, device="cpu", common_step_counter=0)
        initial = _s10_stairs_corridor_width(env, (0.735, 0.490), start_width=1.20, curriculum_steps=6000)
        self.assertTrue(torch.allclose(initial, torch.tensor([1.2, 1.2])))
        env.common_step_counter = 6000
        final = _s10_stairs_corridor_width(env, (0.735, 0.490), start_width=1.20, curriculum_steps=6000)
        self.assertTrue(torch.allclose(final, torch.tensor([0.735, 0.490])))

    def test_stairs_corridor_allows_one_wheel_but_flags_two_on_one_side(self):
        width = torch.tensor([0.60, 0.60, 0.60])
        wheel_y = torch.tensor(
            [
                [0.29, 0.15, 0.15, -0.15],
                [0.29, 0.29, -0.15, -0.15],
                [0.15, 0.15, -0.15, -0.15],
            ]
        )
        overflow, same_side, base_over = _s10_stairs_corridor_state(
            wheel_y, torch.tensor([0.0, 0.0, 0.31]), width, wheel_half_width=0.0185
        )

        self.assertGreater(overflow[0].sum().item(), 0.0)
        self.assertEqual(same_side.tolist(), [False, True, False])
        self.assertEqual(base_over.tolist(), [False, False, True])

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
        self.assertEqual(
            s10_stairs_success(env, top_x=torch.tensor([1.8, 1.8, 2.1, 1.8])).tolist(),
            [True, False, False, True],
        )
        scene.robot.data.projected_gravity_b[3, 2] = -0.4
        self.assertEqual(s10_stairs_success(env).tolist(), [True, False, True, False])
        scene.robot.data.projected_gravity_b[3, 2] = -1.0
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
