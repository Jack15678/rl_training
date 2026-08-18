"""Render a captured S10 Isaac pose as a 2D side-view skeleton."""

import argparse
import json

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle


parser = argparse.ArgumentParser()
parser.add_argument("snapshot")
parser.add_argument("output")
args = parser.parse_args()

with open(args.snapshot, encoding="utf-8") as snapshot_file:
    snapshot = json.load(snapshot_file)

positions = snapshot["body_positions_xyz"]
step_height = snapshot["height_m"]
wheel_radius = 0.081
front_edge = 1.0

fig, ax = plt.subplots(figsize=(12, 6.75), dpi=160)
fig.patch.set_facecolor("#f7f8fa")
ax.set_facecolor("#f7f8fa")

# Terrain cross-section.
ax.add_patch(Rectangle((0.55, -0.04), front_edge - 0.55, 0.04, color="#626b75", zorder=1))
ax.add_patch(Rectangle((front_edge, -0.04), 1.05, step_height + 0.04, color="#d9a441", zorder=1))
ax.plot([0.55, front_edge, front_edge, 2.05], [0.0, 0.0, step_height, step_height], color="#303740", lw=2.2)
ax.axvline(front_edge, color="#b87616", lw=1.2, ls="--", alpha=0.7)


def xz(name):
    point = positions[name]
    return point[0], point[2]


def draw_leg(prefix, color, alpha, linestyle, zorder):
    names = ["base_link", f"{prefix}_hipx", f"{prefix}_hipy", f"{prefix}_knee", f"{prefix}_wheel"]
    points = [xz(name) for name in names]
    ax.plot(
        [point[0] for point in points],
        [point[1] for point in points],
        color=color,
        lw=3.0,
        alpha=alpha,
        ls=linestyle,
        solid_capstyle="round",
        zorder=zorder,
    )
    for name, point in zip(names[1:-1], points[1:-1]):
        ax.scatter(*point, s=34, color=color, edgecolor="#f7f8fa", linewidth=0.8, alpha=alpha, zorder=zorder + 1)
    wheel = points[-1]
    ax.add_patch(
        Circle(wheel, wheel_radius, facecolor="#f7f8fa", edgecolor=color, lw=3.0, alpha=alpha, zorder=zorder + 1)
    )
    ax.scatter(wheel[0], wheel[1], s=18, color=color, alpha=alpha, zorder=zorder + 2)
    return wheel


# Right side is farther from the camera; left side is drawn on top.
for leg in ("hr", "fr"):
    draw_leg(leg, "#7d8793", 0.72, "--", 3)
near_wheels = {leg: draw_leg(leg, "#1769aa", 1.0, "-", 6) for leg in ("hl", "fl")}

# Body side rails and center.
for rear, front, color, style, alpha, zorder in (
    ("hr_hipx", "fr_hipx", "#7d8793", "--", 0.72, 4),
    ("hl_hipx", "fl_hipx", "#1769aa", "-", 1.0, 7),
):
    rear_point, front_point = xz(rear), xz(front)
    ax.plot(
        [rear_point[0], front_point[0]],
        [rear_point[1], front_point[1]],
        color=color,
        lw=5.0,
        ls=style,
        alpha=alpha,
        solid_capstyle="round",
        zorder=zorder,
    )
ax.scatter(*xz("base_link"), s=78, color="#123b5d", edgecolor="#f7f8fa", linewidth=1.2, zorder=9)

# Physical annotations.
ax.annotate(
    "15 cm",
    xy=(0.96, step_height),
    xytext=(0.96, 0.0),
    arrowprops=dict(arrowstyle="<->", color="#7b4d0b", lw=1.4),
    ha="right",
    va="center",
    color="#7b4d0b",
)
ax.annotate(
    "vx = 0.45 m/s",
    xy=(1.56, 0.70),
    xytext=(1.20, 0.70),
    arrowprops=dict(arrowstyle="-|>", color="#1769aa", lw=2.0),
    ha="center",
    va="bottom",
    color="#1769aa",
)
ax.text(
    1.02,
    0.045,
    "platform top",
    color="#65420d",
    fontsize=9,
    ha="left",
    va="bottom",
)
ax.text(
    0.58,
    0.75,
    f"model_99  |  success at t = {snapshot['time_s']:.2f} s  |  all 4 wheels in contact",
    color="#303740",
    fontsize=12,
    ha="left",
    va="top",
)

ax.set_xlim(0.55, 1.95)
ax.set_ylim(-0.05, 0.80)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("forward position x (m)")
ax.set_ylabel("height z (m)")
ax.grid(True, color="#d8dde3", lw=0.7, alpha=0.7)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#9aa3ad")
ax.tick_params(colors="#4c5661")
ax.xaxis.label.set_color("#303740")
ax.yaxis.label.set_color("#303740")
fig.tight_layout()
fig.savefig(args.output, bbox_inches="tight", facecolor=fig.get_facecolor())
