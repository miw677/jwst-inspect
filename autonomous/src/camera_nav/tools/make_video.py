"""Assemble the progress video from composed frames: title card, mission, hover card, hover clip, end card.

Runs on the workstation host (python3 with PIL, ffmpeg with libx264; no GPU).
Usage: python3 tools/make_video.py <video_dir>   (expects frames/dev000/comp, frames/hover/comp, mission/runs/...)
Writes <video_dir>/out/jwst_camera_nav_progress_1080p.mp4 and ..._720p.mp4.
"""
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
BG, WHITE, GREY, CYAN = (16, 20, 24), (235, 235, 235), (160, 160, 160), (80, 200, 255)


def card(path, lines):
    im = Image.new('RGB', (1920, 1080), BG); d = ImageDraw.Draw(im)
    y = 330
    for text, size, bold, col in lines:
        f = ImageFont.truetype(BOLD if bold else FONT, size)
        w = d.textlength(text, font=f); d.text(((1920 - w) / 2, y), text, font=f, fill=col); y += int(size * 1.7)
    im.save(path)


def run(cmd):
    print(' '.join(cmd), flush=True); subprocess.run(cmd, check=True)


def main():
    V = Path(sys.argv[1]).resolve(); out = V / 'out'; out.mkdir(exist_ok=True)
    m = json.loads((V / 'mission/runs/pt-dev000-g1/score.json').read_text()); h = json.loads((V / 'mission/runs/pt-hover-dev000/score.json').read_text())
    s = m['score']
    card(out / 'c1.png', [('JWST inspector: camera-only navigation', 64, True, WHITE),
                          ('Full inspection mission with the path-traced navigation camera (Isaac Sim RTX)', 34, False, CYAN),
                          (f'{s["captures"]} science photos   ·   4 of 4 targets   ·   HOME within {s["home_error_m"]:.2f} m   ·   closest approach {s["min_clearance_m"]:.2f} m (keep-out 2.0 m)', 30, False, WHITE),
                          ('Position from camera landmarks + IMU + star tracker only; a frozen PPO policy chooses where to look', 28, False, GREY),
                          ('Development start dev000, flown 30 Oct 2026', 28, False, GREY)])
    card(out / 'c2.png', [('Hover demo: fly to a chosen point and hold it', 56, True, WHITE),
                          ('Target: centre of the primary mirror. Hover point: 2.7 m outside the keep-out sphere, camera on the target.', 30, False, CYAN),
                          (f'Same camera-only navigation, path-traced camera; held for 120 s, closest approach {h["score"]["min_clearance_m"]:.2f} m', 28, False, GREY)])
    card(out / 'c3.png', [('Where it stands, 30 Oct 2026', 56, True, WHITE),
                          ('Development starts: fast renderer 10 of 12 HOME, path-traced camera 8 of 10 HOME', 32, False, WHITE),
                          ('Camera views are re-rendered at the logged true pose; the third-person view is for the viewer only', 26, False, GREY),
                          ('Next: freeze the setup, then the 31-mission study on unseen final starts', 28, False, CYAN)])
    enc = ['-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', '24']
    segs = [('s1.mp4', ['-loop', '1', '-framerate', '24', '-t', '5', '-i', str(out / 'c1.png')]),
            ('s2.mp4', ['-framerate', '24', '-i', str(V / 'frames/dev000/comp/%06d.jpg')]),
            ('s3.mp4', ['-loop', '1', '-framerate', '24', '-t', '4', '-i', str(out / 'c2.png')]),
            ('s4.mp4', ['-framerate', '12', '-i', str(V / 'frames/hover/comp/%06d.jpg')]),
            ('s5.mp4', ['-loop', '1', '-framerate', '24', '-t', '5', '-i', str(out / 'c3.png')])]
    for name, inp in segs:
        if (V / 'frames/hover/comp').exists() or name != 's4.mp4':
            run(['ffmpeg', '-y', '-loglevel', 'error'] + inp + ['-vf', 'scale=1920:1080'] + enc + [str(out / name)])
    (out / 'list.txt').write_text(''.join(f"file '{out / n}'\n" for n, _ in segs if (out / n).exists()))
    full = out / 'jwst_camera_nav_progress_1080p.mp4'
    run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(out / 'list.txt'), '-c', 'copy', '-movflags', '+faststart', str(full)])
    run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(full), '-vf', 'scale=1280:720', '-c:v', 'libx264', '-preset', 'slow', '-crf', '27',
         '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out / 'jwst_camera_nav_progress_720p.mp4')])
    for f in (full, out / 'jwst_camera_nav_progress_720p.mp4'):
        print(f, round(f.stat().st_size / 1e6, 1), 'MB', flush=True)


if __name__ == '__main__':
    main()
