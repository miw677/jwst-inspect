"""Assemble the study video: title, levels, L1 perception card, one path-traced mission, L3 card, end card.

Every number on a card is read from the analysis outputs (tools/study_stats.py --out stats.json and
tools/l1_l2_tables.py --out tables.json); only the end card's lines come from a text file written after the results.
Runs on the workstation host (python3 with PIL, ffmpeg with libx264; no GPU).

Usage: python3 tools/make_study_video.py <video_dir> --run pt-final005 [--every 2.4] [--end end.txt] [--flight <run_dir>]
                                         [--note TEXT]
  <video_dir>/stats.json, <video_dir>/tables.json      analysis outputs
  <video_dir>/frames/<run>/comp/NNNNNN.jpg             tools/compose_video.py output for that mission
  --flight <run_dir>                                   a re-flown mission of that start: its own outcomes go on the
                                                       mission card instead of the study's (tools/study_stats.py mission())
  --note TEXT                                          a mission-card line saying where the clip was flown and rendered
Writes <video_dir>/out/jwst_r2p_study_1080p.mp4 and ..._720p.mp4.
"""
import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from study_stats import mission

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; BOLD = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
MONO = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
BG, WHITE, GREY, CYAN, AMBER = (16, 20, 24), (235, 235, 235), (160, 160, 160), (80, 200, 255), (255, 176, 0)
FPS = 30
HEAD = 'headline final001-019'


def card(path, lines, y=300):
    """lines: (text, size, style, colour); style is 'bold', 'mono' or ''."""
    im = Image.new('RGB', (1920, 1080), BG); d = ImageDraw.Draw(im)
    for text, size, style, col in lines:
        font = {'bold': BOLD, 'mono': MONO}.get(style, FONT); f = ImageFont.truetype(font, size)
        while d.textlength(text, font=f) > 1800:   # shrink lines that would run off the frame
            f = ImageFont.truetype(font, f.size - 2)
        w = d.textlength(text, font=f); d.text(((1920 - w) / 2, y), text, font=f, fill=col); y += int(size * 1.6)
    im.save(path)


def run(cmd):
    print(' '.join(cmd), flush=True); subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video_dir'); ap.add_argument('--run', required=True)
    ap.add_argument('--every', type=float, default=2.4, help='sim seconds between rendered frames (render_video_frames.py --every)')
    ap.add_argument('--end', default=None, help='text file: one end-card line per line')
    ap.add_argument('--flight', default=None, help='run directory of a re-flown mission shown in the clip')
    ap.add_argument('--note', default=None, help='mission-card line saying where the clip was flown and rendered')
    a = ap.parse_args()
    V = Path(a.video_dir).resolve(); out = V / 'out'; out.mkdir(exist_ok=True)
    S = json.loads((V / 'stats.json').read_text()); T = json.loads((V / 'tables.json').read_text())
    M = mission(Path(a.flight)) if a.flight else S['missions'][a.run]; C = S['contrasts'][HEAD]; L1 = T[f'L1 {HEAD}']['cells']
    n = C['fast-truth']['n']; speed = a.every * FPS

    card(out / 'c1.png', [('Raster to path tracing: does camera-only navigation transfer?', 58, 'bold', WHITE),
                          ('JWST inspection with a frozen PPO viewpoint policy and landmark-based navigation', 32, '', CYAN),
                          (f'{n} unseen headline starts (plus final000) · three arms flown on each: truth pose, fast raster camera, '
                           'path-traced camera', 28, '', WHITE),
                          ('Pre-registered analysis; the science images use the same renderer in every arm', 26, '', GREY)], y=340)
    card(out / 'c2.png', [('Four levels, the same missions', 56, 'bold', WHITE),
                          ('L0  truth: the vehicle is given its true pose', 32, '', WHITE),
                          ('L1  perception: every recorded nav frame rendered both ways, six detectors scored', 32, '', WHITE),
                          ('L2  decisions: the recorded mission replayed with each estimated pose', 32, '', WHITE),
                          ('L3  closed loop: full missions with the camera in the loop', 32, '', WHITE)], y=300)

    def row(label, d):
        c = L1[d]; return (f'{label:<34}{c["FAST"]["consensus_ready"] * 100:>8.1f}%{c["PT"]["consensus_ready"] * 100:>13.1f}%', 30, 'mono', WHITE)
    frames = L1['dr-v2']['FAST']['frames']; cr = lambda d, r: L1[d][r]['consensus_ready']
    loss = sum([cr('fast-m1', 'FAST') - cr('fast-m1', 'PT'), cr('fast-m2', 'FAST') - cr('fast-m2', 'PT'),
                cr('pt-m1', 'PT') - cr('pt-m1', 'FAST'), cr('pt-m2', 'PT') - cr('pt-m2', 'FAST')]) / 4
    card(out / 'c3.png', [('L1 perception: frames with a position fix (6 or more correct landmarks)', 44, 'bold', WHITE),
                          (f'{frames:,} recorded nav frames from the headline starts, each rendered with the fast raster '
                           'and with path tracing', 28, '', GREY),
                          (f'{"detector":<34}{"raster":>9}{"path-traced":>14}', 30, 'mono', CYAN),
                          row('flown detector (domain-randomised)', 'dr-v2'),
                          row('trained on raster, seed 1', 'fast-m1'), row('trained on raster, seed 2', 'fast-m2'),
                          row('trained on path tracing, seed 1', 'pt-m1'), row('trained on path tracing, seed 2', 'pt-m2'),
                          (f'A detector trained on one renderer loses {loss * 100:.0f} percentage points of fixes on the other '
                           '(mean of four)', 28, '', AMBER)], y=260)

    D = T['L2 decision replay'][HEAD]; nd = D['decisions']; pc = lambda k: 100 * k / nd
    span = lambda xs: f'{min(map(pc, xs)):.0f}-{max(map(pc, xs)):.0f}%'
    own = [D['changed_vs_truth'][k] for k in ('fast-dr-v2', 'fast-fl-v1', 'fast-fast-m1', 'fast-fast-m2', 'pt-pt-m1', 'pt-pt-m2')]
    off = [D['invalid_estimate'][k] for k in ('pt-fast-m1', 'pt-fast-m2', 'fast-pt-m1', 'fast-pt-m2')]
    card(out / 'c3b.png', [('L2 decisions: does the camera change what the policy picks next?', 46, 'bold', WHITE),
                           (f'{nd:,} decisions from the {D["starts"]} headline truth missions, each re-decided with the pose '
                            'estimated from raster and from path-traced frames', 28, '', GREY),
                           (f'flown detector: raster and path-traced picks differ on {pc(D["fast_vs_pt"]["dr-v2"]):.1f}% '
                            'of decisions', 32, '', WHITE),
                           (f'detectors trained on one renderer, used on the other: no valid fix at {span(off)} of decisions', 32, '', WHITE),
                           (f'baseline, detector on its own renderer vs the true pose: {span(own)} of picks change '
                            '(the policy has near-ties)', 26, '', GREY)], y=330)

    stop = 'returned HOME' if M['success'] else str(M['stop'])
    card(out / 'c4.png', [(f'Closed loop with the path-traced camera: start {a.run.split("-")[1]}', 50, 'bold', WHITE),
                          (f'{stop} · {M["captures_passed"]} science photos · {M["targets_met"]} of 4 targets · '
                           f'closest approach {M["min_clearance_m"]:.2f} m (keep-out 2.0 m)', 30, '', CYAN),
                          *([(a.note, 28, '', AMBER)] if a.note else []),
                          ('Nav view re-rendered at the logged true pose; landmarks from the flight detector', 28, '', GREY),
                          (f'Third-person view is for the viewer only · x{speed:.0f} speed', 28, '', GREY)], y=380)

    ft, pt, fp = C['fast-truth'], C['pt-truth'], C['fast-pt']
    lines = [('L3 closed loop: returned home with at least 2 m clearance', 46, 'bold', WHITE),
             (f'truth pose {ft["success"][1]}/{ft["n"]}   ·   fast raster {ft["success"][0]}/{ft["n"]}', 34, '', WHITE)]
    if pt:
        lines.append((f'path-traced camera {pt["success"][0]}/{pt["n"]}', 34, '', WHITE))
        lines.append((f'starts where only one camera arm succeeded: path-traced {fp["discordant"]["b_only"]}, '
                      f'raster {fp["discordant"]["a_only"]} (McNemar p = {fp["mcnemar_p"]:.2f})', 28, '', CYAN))
        cl = pt['continuous'].get('min_clearance_m')
        if cl and cl['ci95']:
            lines.append((f'closest approach, path-traced minus truth: {cl["mean_diff"]:+.2f} m '
                          f'[{cl["ci95"][0]:+.2f}, {cl["ci95"][1]:+.2f}]', 28, '', GREY))
    card(out / 'c5.png', lines, y=360)
    end = [l.rstrip('\n') for l in open(a.end)] if a.end else ['Analysis code and logs: repository tag study-v1']
    card(out / 'c6.png', [('What this shows', 52, 'bold', WHITE)] + [(l, 30, '', WHITE) for l in end if l], y=360)

    enc = ['-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', str(FPS)]
    still = lambda c, t: ['-loop', '1', '-framerate', str(FPS), '-t', str(t), '-i', str(out / c)]
    segs = [('s1.mp4', still('c1.png', 8)), ('s2.mp4', still('c2.png', 9)), ('s3.mp4', still('c3.png', 12)),
            ('s3b.mp4', still('c3b.png', 11)), ('s4.mp4', still('c4.png', 7)),
            ('s5.mp4', ['-framerate', str(FPS), '-i', str(V / 'frames' / a.run / 'comp/%06d.jpg')]),
            ('s6.mp4', still('c5.png', 11)), ('s7.mp4', still('c6.png', 12))]
    for name, inp in segs:
        run(['ffmpeg', '-y', '-loglevel', 'error'] + inp + ['-vf', 'scale=1920:1080'] + enc + [str(out / name)])
    (out / 'list.txt').write_text(''.join(f"file '{out / n}'\n" for n, _ in segs))
    full = out / 'jwst_r2p_study_1080p.mp4'
    run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(out / 'list.txt'), '-c', 'copy', '-movflags', '+faststart', str(full)])
    run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(full), '-vf', 'scale=1280:720', '-c:v', 'libx264', '-preset', 'slow', '-crf', '27',
         '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out / 'jwst_r2p_study_720p.mp4')])
    for f in (full, out / 'jwst_r2p_study_720p.mp4'):
        print(f, round(f.stat().st_size / 1e6, 1), 'MB', flush=True)


if __name__ == '__main__':
    main()
