"""Render all S10 stair-training cells from one checkpoint capture."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


parser = argparse.ArgumentParser()
parser.add_argument("capture")
parser.add_argument("output_png")
parser.add_argument("output_mp4")
args = parser.parse_args()

with open(args.capture, encoding="utf-8") as capture_file:
    capture = json.load(capture_file)

cells = capture["cells"]
if len(cells) not in (33, 132):
    raise ValueError(f"Expected 33 legacy or 132 extended cells, got {len(cells)}.")
if sorted({cell["height_m"] for cell in cells}) != [round(0.08 + 0.01 * i, 2) for i in range(11)]:
    raise ValueError("Capture does not contain the 11 expected stair heights.")
if sorted({cell["depth_m"] for cell in cells}) != [0.25, 0.30, 0.40]:
    raise ValueError("Capture does not contain the three expected tread depths.")
extended = "step_count" in cells[0]
if extended and sorted({cell["step_count"] for cell in cells}) != [6, 10, 14, 18]:
    raise ValueError("Capture does not contain the four expected step counts.")

name_to_id = {name: index for index, name in enumerate(capture["body_names"])}
sample_dt = float(capture["sample_dt"])
video_fps = 10
cell_width, cell_height = 310, 220
title_height = 90
row_count = len(cells) // 11
width, height = 11 * cell_width, title_height + row_count * cell_height
x_min = -0.40
x_max = max(0.50 + int(cell.get("step_count", 6)) * float(cell["depth_m"]) for cell in cells) + 0.8
z_min = -0.05
z_max = max(int(cell.get("step_count", 6)) * float(cell["height_m"]) for cell in cells) + 0.4


def font(size, bold=False):
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(filename, size)
    except OSError:
        return ImageFont.load_default()


title_font = font(28, True)
label_font = font(16, True)
small_font = font(13)


def draw_cell(draw, cell, column, row, time_s):
    left, top = column * cell_width, title_height + row * cell_height
    right, bottom = left + cell_width, top + cell_height
    draw.rectangle((left, top, right - 1, bottom - 1), fill="#f8fafc", outline="#cbd5e1")

    plot_left, plot_top = left + 10, top + 34
    plot_right, plot_bottom = right - 10, bottom - 27
    scale = min((plot_right - plot_left) / (x_max - x_min), (plot_bottom - plot_top) / (z_max - z_min))

    def screen(point):
        return (
            round(plot_left + (point[0] - x_min) * scale),
            round(plot_bottom - (point[2] - z_min) * scale),
        )

    stair_height = float(cell["height_m"])
    tread_depth = float(cell["depth_m"])
    num_steps = int(cell.get("step_count", (6.0 - 2.0 - 2.0) // (2.0 * tread_depth) + 1))
    terrain = [screen((x_min, 0.0, 0.0)), screen((0.50, 0.0, 0.0))]
    for step in range(num_steps):
        x0 = 0.50 + step * tread_depth
        x1 = x0 + tread_depth
        z = (step + 1) * stair_height
        terrain.extend((screen((x0, 0.0, z)), screen((x1, 0.0, z))))
    terrain.extend((screen((x_max, 0.0, num_steps * stair_height)), (plot_right, plot_bottom)))
    draw.polygon(terrain, fill="#d6a447")
    draw.line(terrain[:-1], fill="#6b4b16", width=2, joint="curve")

    trajectory = cell["trajectory"]
    frame_index = min(int(time_s / sample_dt), len(trajectory) - 1)
    positions = trajectory[frame_index]

    def point(name):
        return screen(positions[name_to_id[name]])

    for prefix, color, line_width in (("hr", "#94a3b8", 2), ("fr", "#94a3b8", 2), ("hl", "#1479b8", 3), ("fl", "#1479b8", 3)):
        joints = [point("base_link"), point(f"{prefix}_hipx"), point(f"{prefix}_hipy"), point(f"{prefix}_knee"), point(f"{prefix}_wheel")]
        draw.line(joints, fill=color, width=line_width, joint="curve")
        wheel = joints[-1]
        radius = max(3, round(0.081 * scale))
        draw.ellipse((wheel[0] - radius, wheel[1] - radius, wheel[0] + radius, wheel[1] + radius), outline=color, width=2)
    draw.ellipse((*[value - 3 for value in point("base_link")], *[value + 3 for value in point("base_link")]), fill="#0f3d5e")

    finished = time_s >= (len(trajectory) - 1) * sample_dt
    status = (
        f"OK {cell['success_time_s']:.2f}s"
        if finished and cell["success"]
        else cell["termination"].upper()
        if finished
        else f"t={time_s:.1f}s"
    )
    status_color = "#15803d" if finished and cell["success"] else "#b91c1c" if finished else "#64748b"
    cell_label = f"{stair_height * 100:.0f} cm" + (f" · {num_steps}" if extended else "")
    draw.text((left + 10, top + 8), cell_label, fill="#1e293b", font=label_font)
    draw.text((right - 92, top + 9), status, fill=status_color, font=small_font)


def render(time_s):
    image = Image.new("RGB", (width, height), "#e9eef3")
    draw = ImageDraw.Draw(image)
    draw.text((18, 13), "S10 57D checkpoint — all procedural stair-training cells", fill="#102a43", font=title_font)
    draw.text(
        (18, 52),
        f"command vx = {capture['command_mps']:.2f} m/s  |  columns: riser height 8–18 cm  |  rows: step count × tread depth",
        fill="#52606d",
        font=small_font,
    )
    for index, cell in enumerate(cells):
        draw_cell(draw, cell, index % 11, index // 11, time_s)
    row_labels = (
        [f"{count} steps · {depth} cm" for count in (6, 10, 14, 18) for depth in (25, 30, 40)]
        if extended
        else [f"depth {depth} cm" for depth in (25, 30, 40)]
    )
    for row, label in enumerate(row_labels):
        draw.text((4, title_height + row * cell_height + 190), label, fill="#334e68", font=small_font)
    return image


max_time = max((len(cell["trajectory"]) - 1) * sample_dt for cell in cells)
png_path = Path(args.output_png)
mp4_path = Path(args.output_mp4)
png_path.parent.mkdir(parents=True, exist_ok=True)
mp4_path.parent.mkdir(parents=True, exist_ok=True)
render(max_time + 1.0).save(png_path)

ffmpeg = shutil.which("ffmpeg")
if ffmpeg is None:
    raise RuntimeError("ffmpeg is required to render the matrix video.")
process = subprocess.Popen(
    [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(video_fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ],
    stdin=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
for frame in range(round((max_time + 1.0) * video_fps) + 1):
    process.stdin.write(render(frame / video_fps).tobytes())
process.stdin.close()
stderr = process.stderr.read().decode(errors="replace")
if process.wait() != 0:
    raise RuntimeError(stderr)

print(f"saved {png_path}")
print(f"saved {mp4_path}")
