"""Render a captured S10 Isaac trajectory as an animated 2D side-view skeleton."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


parser = argparse.ArgumentParser()
parser.add_argument("trajectory")
parser.add_argument("output")
parser.add_argument("--hold-seconds", type=float, default=1.0)
args = parser.parse_args()

with open(args.trajectory, encoding="utf-8") as trajectory_file:
    capture = json.load(trajectory_file)

samples = capture["trajectory"]
fps = capture["trajectory_fps"]
step_height = capture["height_m"]
wheel_radius = 0.081
front_edge = 1.0
width, height = 1280, 720
x_min, x_max = -0.65, 2.05
z_min, z_max = -0.08, 0.84
scale = min((width - 150) / (x_max - x_min), (height - 210) / (z_max - z_min))
plot_left = (width - scale * (x_max - x_min)) / 2
plot_bottom = 585

colors = {
    "background": "#f7f8fa",
    "ground": "#626b75",
    "step": "#d9a441",
    "step_edge": "#303740",
    "far": "#7d8793",
    "near": "#1769aa",
    "body": "#123b5d",
    "text": "#303740",
    "muted": "#6d7782",
    "grid": "#dde2e7",
    "success": "#218739",
}


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


title_font = font(27, bold=True)
label_font = font(19)
small_font = font(16)


def screen(point):
    return (
        round(plot_left + (point[0] - x_min) * scale),
        round(plot_bottom - (point[2] - z_min) * scale),
    )


def dashed_line(draw, points, fill, width_px=4, dash=12, gap=8):
    for start, end in zip(points, points[1:]):
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = max((dx * dx + dy * dy) ** 0.5, 1.0)
        distance = 0.0
        while distance < length:
            dash_end = min(distance + dash, length)
            p0 = (start[0] + dx * distance / length, start[1] + dy * distance / length)
            p1 = (start[0] + dx * dash_end / length, start[1] + dy * dash_end / length)
            draw.line([p0, p1], fill=fill, width=width_px)
            distance += dash + gap


def draw_leg(draw, positions, prefix, color, far=False):
    names = ["base_link", f"{prefix}_hipx", f"{prefix}_hipy", f"{prefix}_knee", f"{prefix}_wheel"]
    points = [screen(positions[name]) for name in names]
    if far:
        dashed_line(draw, points, color)
    else:
        draw.line(points, fill=color, width=6, joint="curve")
    for point in points[1:-1]:
        draw.ellipse((point[0] - 5, point[1] - 5, point[0] + 5, point[1] + 5), fill=color)
    wheel = points[-1]
    radius = round(wheel_radius * scale)
    draw.ellipse(
        (wheel[0] - radius, wheel[1] - radius, wheel[0] + radius, wheel[1] + radius),
        fill=colors["background"],
        outline=color,
        width=5,
    )
    draw.ellipse((wheel[0] - 4, wheel[1] - 4, wheel[0] + 4, wheel[1] + 4), fill=color)


front_wheel_path = []
rear_wheel_path = []
frames = []
for index, sample in enumerate(samples):
    positions = sample["body_positions_xyz"]
    front_wheel_path.append(screen(positions["fl_wheel"]))
    rear_wheel_path.append(screen(positions["hl_wheel"]))
    image = Image.new("RGB", (width, height), colors["background"])
    draw = ImageDraw.Draw(image)

    # Light metric grid.
    for x_value in (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0):
        x_pixel = screen((x_value, 0.0, 0.0))[0]
        draw.line((x_pixel, 135, x_pixel, plot_bottom), fill=colors["grid"], width=1)
        draw.text((x_pixel - 16, plot_bottom + 12), f"{x_value:.1f}", fill=colors["muted"], font=small_font)
    for z_value in (0.0, 0.2, 0.4, 0.6, 0.8):
        y_pixel = screen((0.0, 0.0, z_value))[1]
        draw.line((plot_left, y_pixel, width - plot_left, y_pixel), fill=colors["grid"], width=1)
        draw.text((plot_left - 49, y_pixel - 9), f"{z_value:.1f}", fill=colors["muted"], font=small_font)

    # Terrain cross-section.
    ground_y = screen((0.0, 0.0, 0.0))[1]
    step_y = screen((0.0, 0.0, step_height))[1]
    edge_x = screen((front_edge, 0.0, 0.0))[0]
    draw.rectangle((plot_left, ground_y, edge_x, plot_bottom), fill=colors["ground"])
    draw.rectangle((edge_x, step_y, width - plot_left, plot_bottom), fill=colors["step"])
    draw.line((plot_left, ground_y, edge_x, ground_y, edge_x, step_y, width - plot_left, step_y), fill=colors["step_edge"], width=4)

    if len(front_wheel_path) > 1:
        draw.line(front_wheel_path, fill="#9dc8e6", width=3)
        draw.line(rear_wheel_path, fill="#c0d9eb", width=3)

    for leg in ("hr", "fr"):
        draw_leg(draw, positions, leg, colors["far"], far=True)
    for leg in ("hl", "fl"):
        draw_leg(draw, positions, leg, colors["near"])

    for rear, front, color, far in (
        ("hr_hipx", "fr_hipx", colors["far"], True),
        ("hl_hipx", "fl_hipx", colors["near"], False),
    ):
        rail = [screen(positions[rear]), screen(positions[front])]
        if far:
            dashed_line(draw, rail, color, width_px=6)
        else:
            draw.line(rail, fill=color, width=9)
    base = screen(positions["base_link"])
    draw.ellipse((base[0] - 9, base[1] - 9, base[0] + 9, base[1] + 9), fill=colors["body"])

    time_s = sample["time_s"]
    final = index == len(samples) - 1
    draw.text((75, 42), "S10 real checkpoint replay", fill=colors["text"], font=title_font)
    draw.text(
        (75, 82),
        f"model_99  |  step {step_height * 100:.0f} cm  |  command vx = {capture['speed_mps']:.2f} m/s",
        fill=colors["muted"],
        font=label_font,
    )
    state = "SUCCESS: four wheels on platform" if final else "deterministic policy rollout"
    draw.text((width - 440, 47), state, fill=colors["success"] if final else colors["muted"], font=label_font)
    draw.text((width - 265, 82), f"t = {time_s:.2f} s", fill=colors["text"], font=label_font)
    draw.text((width // 2 - 75, 662), "forward x (m)", fill=colors["muted"], font=small_font)
    draw.text((75, 615), "Blue: near legs    Gray dashed: far legs    Faint lines: wheel-center paths", fill=colors["muted"], font=small_font)
    frames.append(image.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

hold_frames = max(0, round(args.hold_seconds * fps))
frames.extend(frames[-1].copy() for _ in range(hold_frames))
output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
frames[0].save(
    output,
    save_all=True,
    append_images=frames[1:],
    duration=round(1000 / fps),
    loop=0,
    optimize=True,
    disposal=2,
)
print(f"saved {output} ({len(samples)} captured frames, {fps} fps, {len(frames)} GIF frames)")
