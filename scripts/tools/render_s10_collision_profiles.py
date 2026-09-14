"""Render deterministic side-view SVGs for manual profile inspection."""

import argparse
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODULE = (
    ROOT
    / "source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled"
    / "deeprobotics_s10/collision_profiles.py"
)
SPEC = importlib.util.spec_from_file_location("s10_collision_profiles", MODULE)
profiles = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profiles)


def render(output: Path) -> None:
    rows = profiles.held_out_profiles()
    width, row_height, scale_x, scale_z = 1200, 240, 125, 160
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{row_height * len(rows)}">']
    parts.append('<rect width="100%" height="100%" fill="#f7f3ea"/>')
    for row, profile in enumerate(rows):
        base_y = row * row_height + 180
        points = [(40.0, base_y), (40.0 + profile.first_step_distance * scale_x, base_y)]
        x, z = profile.first_step_distance, 0.0
        for riser, tread in zip(profile.risers, profile.treads):
            z += riser
            points.extend(((40 + x * scale_x, base_y - z * scale_z), (40 + (x + tread) * scale_x, base_y - z * scale_z)))
            x += tread
        points.extend(((40 + x * scale_x, base_y), (40.0, base_y)))
        path = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
        parts.append(f'<polygon points="{path}" fill="#d96c3f" fill-opacity="0.72" stroke="#24211d" stroke-width="2"/>')
        parts.append(f'<text x="40" y="{row * row_height + 25}" font-family="sans-serif" font-size="18">{profile.name}</text>')
        if profile.outlier_index is not None:
            parts.append(
                f'<text x="300" y="{row * row_height + 25}" font-family="sans-serif" font-size="16">'
                f'outlier={profile.risers[profile.outlier_index] * 100:.1f} cm, step={profile.outlier_index + 1}</text>'
            )
    parts.append("</svg>")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.output)
    print(args.output)
