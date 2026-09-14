import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled"
    / "deeprobotics_s10/collision_profiles.py"
)
SPEC = importlib.util.spec_from_file_location("s10_collision_profiles", MODULE_PATH)
profiles = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profiles)


class TestS10CollisionProfiles(unittest.TestCase):
    def test_ranges_monotonicity_late_outlier_and_reproducibility(self):
        for count in (6, 10, 14, 18):
            left = profiles.generate_stair_profile(
                np.random.default_rng(42 + count), 1.0, count, force_late_outlier=True
            )
            right = profiles.generate_stair_profile(
                np.random.default_rng(42 + count), 1.0, count, force_late_outlier=True
            )
            self.assertEqual(left, right)
            self.assertEqual(left.step_count, count)
            self.assertEqual(len(left.treads), count)
            self.assertTrue(all(0.05 <= value <= 0.27 for value in left.risers))
            self.assertTrue(all(0.20 <= value <= 0.45 for value in left.treads))
            self.assertIn(left.outlier_index, (count - 2, count - 1))
            self.assertTrue(all(a < b for a, b in zip((0.0,) + left.top_heights, left.top_heights)))
            self.assertLessEqual(left.first_step_distance + sum(left.treads), 7.8)

    def test_curriculum_caps_and_profile_count(self):
        self.assertEqual([profiles.outlier_cap(value) for value in (0.0, 0.25, 0.50, 0.75)], [0.12, 0.18, 0.22, 0.27])
        held_out = profiles.held_out_profiles()
        self.assertEqual(len(held_out), 6)
        self.assertEqual(held_out[1].risers[-1], 0.27)
        self.assertEqual([profile.step_count for profile in held_out], [14, 10, 14, 14, 10, 14])


if __name__ == "__main__":
    unittest.main()
