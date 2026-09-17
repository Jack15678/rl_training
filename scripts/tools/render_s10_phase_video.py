"""Render recorded S10 MuJoCo states at simulation-time speed, with command/velocity captions."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--xml', type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.recording.with_suffix('.json').read_text())
    samples = np.load(args.recording)['samples']
    assert metadata['complete'] and np.isfinite(samples).all()
    assert np.all(np.diff(samples[:, 0]) > 0) and samples.shape[1] == 51
    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 540
    renderer = mujoco.Renderer(model, height=540, width=960)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'base_link')
    camera.azimuth, camera.elevation, camera.distance = 135., -25., 2.3
    option = mujoco.MjvOption()
    mujoco.mjv_defaultOption(option)
    option.geomgroup[1] = 0
    font = ImageFont.truetype('C:/Windows/Fonts/consola.ttf', 19)
    small = ImageFont.truetype('C:/Windows/Fonts/consola.ttf', 16)
    q = samples[:, 9:13]
    yaw = np.unwrap(np.arctan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]),
                             1-2*(q[:, 2]**2+q[:, 3]**2)))
    output = args.recording.with_suffix('.mp4')
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
               '-pixel_format', 'rgb24', '-video_size', '960x540', '-framerate', '25',
               '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    duration = sum(p[0] for p in metadata['phases'])
    times = np.arange(0., duration, .04)
    indices = np.searchsorted(samples[:, 0], times, side='right')-1
    indices = np.maximum(indices, 0)
    try:
        for t, index in zip(times, indices):
            row = samples[index]
            data.qpos[:] = row[6:29]
            data.qvel[:] = row[29:51]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera, scene_option=option)
            picture = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(picture)
            draw.rectangle((0, 0, 960, 102), fill=(20, 27, 36))
            color = {'A': '#6fbcff', 'B': '#71dfb2', 'C': '#ffbd69'}[metadata['model'][0]]
            draw.text((16, 8), f"{metadata['model']}  |  {metadata['case'].upper()}  |  MuJoCo sim2sim", font=font, fill=color)
            draw.text((16, 36), 'CMD vx {:+.2f} m/s   vy {:+.2f} m/s   wz {:+.2f} rad/s'.format(*row[3:6]), font=font, fill='white')
            window = samples[max(0, index-20):index+1]
            headings = yaw[max(0, index-20):index+1]
            vx = np.mean(np.cos(headings)*window[:, 29]+np.sin(headings)*window[:, 30])
            vy = np.mean(-np.sin(headings)*window[:, 29]+np.cos(headings)*window[:, 30])
            wz = np.mean(window[:, 34])
            draw.text((16, 65), f'ACT vx {vx:+.2f} m/s   vy {vy:+.2f} m/s   wz {wz:+.2f} rad/s', font=font, fill='#d3dce6')
            baseline_t = 38. if t >= 38. else 3.
            baseline = np.searchsorted(samples[:, 0], baseline_t)
            rotated = math.degrees(yaw[index]-yaw[min(baseline, len(yaw)-1)]) if t >= 3. else 0.
            draw.rectangle((0, 488, 960, 540), fill=(20, 27, 36))
            draw.text((16, 494), f't {t:05.2f}s / {duration:.0f}s   yaw since command {rotated:+.0f} deg   RL state {int(row[2])}', font=small, fill='white')
            draw.text((16, 517), f'1x simulation time | 25 fps | sim/wall rate {metadata["realtime_factor"]:.2f} | phase 0.6 s', font=small, fill='#aebdcb')
            # A world-fixed heading dial makes body rotation visible even with a tracking camera.
            cx, cy, radius = 895, 169, 39
            draw.ellipse((cx-radius, cy-radius, cx+radius, cy+radius), fill='#14202d', outline='#8997a5', width=2)
            angle = yaw[index]
            draw.line((cx, cy, cx+32*math.sin(angle), cy-32*math.cos(angle)), fill=color, width=4)
            draw.text((cx-17, cy-radius-23), '+X', font=small, fill='white')
            if abs(t-8.) < .01:
                picture.save(args.recording.with_suffix('.jpg'))
            process.stdin.write(np.asarray(picture).tobytes())
    finally:
        process.stdin.close()
        renderer.close()
    assert process.wait() == 0
    print(f'{output.name}: {len(times)} frames, {duration}s', flush=True)


if __name__ == '__main__':
    main()
