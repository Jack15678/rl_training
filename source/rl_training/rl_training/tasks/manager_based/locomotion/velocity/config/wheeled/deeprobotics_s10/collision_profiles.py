"""Pure profile sampling for the S10 collision-reflex ablation."""

from dataclasses import dataclass

import numpy as np


OUTLIER_CAPS = (0.12, 0.18, 0.22, 0.27)


@dataclass(frozen=True)
class StairProfile:
    risers: tuple[float, ...]
    treads: tuple[float, ...]
    first_step_distance: float
    outlier_index: int | None = None
    name: str = "random"

    @property
    def top_heights(self) -> tuple[float, ...]:
        return tuple(np.cumsum(self.risers).tolist())

    @property
    def step_count(self) -> int:
        return len(self.risers)


@dataclass(frozen=True)
class ObstacleProfile:
    starts: tuple[float, ...]
    heights: tuple[float, ...]
    depths: tuple[float, ...]


def outlier_cap(difficulty: float) -> float:
    return OUTLIER_CAPS[min(int(np.clip(difficulty, 0.0, 0.999999) * 4), 3)]


def generate_stair_profile(
    rng: np.random.Generator,
    difficulty: float,
    step_count: int,
    *,
    regular: bool = False,
    force_late_outlier: bool = False,
) -> StairProfile:
    if step_count not in (6, 10, 14, 18):
        raise ValueError(f"unsupported S10 step count: {step_count}")

    if regular:
        depth = float(rng.choice((0.25, 0.30, 0.40)))
        riser = float(rng.uniform(0.05, 0.10))
        first = float(rng.uniform(0.50, 0.70 if step_count == 18 and depth == 0.40 else 1.40))
        return StairProfile((riser,) * step_count, (depth,) * step_count, first, name="regular")

    # Keep the last tread before x=7.8 so the shared top_x=8.0 success check
    # always means every configured step was crossed.
    for _ in range(100):
        treads = rng.uniform(0.20, 0.45, step_count)
        first = float(rng.uniform(0.70, 1.50))
        if first + float(treads.sum()) <= 7.8:
            break
    else:
        raise RuntimeError("failed to sample a bounded S10 stair profile")

    risers = rng.uniform(0.05, 0.10, step_count)
    if force_late_outlier or rng.random() < 0.75:
        outlier = int(rng.integers(step_count - 2, step_count))
    else:
        outlier = int(rng.integers(1, step_count - 2))
    cap = outlier_cap(difficulty)
    risers[outlier] = rng.uniform(max(0.105, cap * 0.75), cap)
    return StairProfile(
        tuple(risers.tolist()), tuple(treads.tolist()), first, outlier_index=outlier, name="uneven"
    )


def generate_obstacle_profile(rng: np.random.Generator, difficulty: float, obstacle_count: int = 4) -> ObstacleProfile:
    depths = rng.uniform(0.10, 0.40, obstacle_count)
    starts = np.empty(obstacle_count)
    starts[0] = rng.uniform(0.80, 1.80)
    for index in range(1, obstacle_count):
        starts[index] = starts[index - 1] + depths[index - 1] + rng.uniform(0.65, 1.35)
    heights = rng.uniform(0.05, 0.12, obstacle_count)
    high = int(rng.integers(obstacle_count))
    cap = outlier_cap(difficulty)
    heights[high] = rng.uniform(max(0.12, cap * 0.75), cap)
    return ObstacleProfile(tuple(starts.tolist()), tuple(heights.tolist()), tuple(depths.tolist()))


def held_out_profiles() -> tuple[StairProfile, ...]:
    random_unseen = generate_stair_profile(np.random.default_rng(10042), 1.0, 14, force_late_outlier=True)
    return (
        StairProfile((0.07,) * 14, (0.30,) * 14, 1.0, name="regular_7cm"),
        StairProfile((0.07,) * 9 + (0.27,), (0.30,) * 10, 1.0, 9, "last_riser_27cm"),
        StairProfile((0.05, 0.10) * 7, (0.30,) * 14, 1.0, name="alternating_riser"),
        StairProfile((0.07,) * 14, (0.20, 0.45) * 7, 1.0, name="alternating_tread"),
        StairProfile((0.07,) * 5 + (0.22,) + (0.07,) * 4, (0.30,) * 10, 1.0, 5, "middle_outlier"),
        StairProfile(
            random_unseen.risers,
            random_unseen.treads,
            random_unseen.first_step_distance,
            random_unseen.outlier_index,
            "random_unseen_seed10042",
        ),
    )
