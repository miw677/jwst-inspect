"""Stage 3 results figure: confirmed damage per mission by chooser, camera and truth arms (bars = mean, dots = starts).

  python tools/plot_stage3.py <missions_dir> <out.png> [--prefix d3 e3]
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(); ap.add_argument('missions'); ap.add_argument('out'); ap.add_argument('--prefix', nargs=2, default=['d3', 'e3'])
a = ap.parse_args()
CH = [('s1', 'S1 nearest', '#2a78d6'), ('s2', 'S2 threshold', '#eb6834'), ('ppo', 'PPO', '#1baf7a')]
INK, MUTED, GRID, BG = '#2b2b29', '#6f6e69', '#e4e3df', '#fcfcfb'


def load(prefix):
    out = {}
    for d in Path(a.missions).glob(f'{prefix}-*'):
        s = json.loads((d / 'score.json').read_text()); r = s['revisit']
        if r['started_s'] is None:
            continue
        _, ch, start = d.name.split('-'); out.setdefault(ch, {})[start] = len(r['confirmed_targets'])
    starts = set.intersection(*(set(v) for v in out.values()))   # matched starts only
    return {ch: [out[ch][s] for s in sorted(starts)] for ch in out}, len(starts)


def font(n):
    for f in ('arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(f, n)
        except OSError:
            pass
    return ImageFont.load_default()


S = 2; W, H = 1100 * S, 580 * S
im = Image.new('RGB', (W, H), BG); g = ImageDraw.Draw(im)
ft, fl, fs = font(22 * S), font(15 * S), font(13 * S)
g.text((40 * S, 20 * S), 'Confirmed damage sites per mission, Stage 3 with the Stage 2 detector', font=ft, fill=INK)
g.text((40 * S, 52 * S), 'Bars: mean over matched starts. Dots: individual starts. 15 damage targets + 15 decoys, 30-min revisit window.', font=fs, fill=MUTED)
y0, y1, ymax = 470 * S, 110 * S, 10
Y = lambda v: y0 - (y0 - y1) * v / ymax
for p, (prefix, title) in enumerate(zip(a.prefix, ('Camera navigation (flown estimate)', 'Truth state (reference)'))):
    data, n = load(prefix)
    x0 = 80 * S + p * 520 * S
    g.text((x0, 84 * S), f'{title}, n = {n} starts', font=fl, fill=INK)
    for v in range(0, ymax + 1, 2):
        g.line([(x0, Y(v)), (x0 + 440 * S, Y(v))], fill=GRID, width=S)
        g.text((x0 - 26 * S, Y(v) - 8 * S), str(v), font=fs, fill=MUTED)
    for i, (ch, name, col) in enumerate(CH):
        vals = data.get(ch, []); m = sum(vals) / len(vals)
        cx = x0 + 80 * S + i * 140 * S; bw = 70 * S
        g.rounded_rectangle([cx - bw // 2, Y(m), cx + bw // 2, y0], radius=4 * S, fill=col)
        g.rectangle([cx - bw // 2, Y(m) + 4 * S, cx + bw // 2, y0], fill=col)          # square at the baseline
        for k, v in enumerate(vals):
            dx = (k - (len(vals) - 1) / 2) * 4 * S
            g.ellipse([cx + dx - 4 * S, Y(v) - 4 * S, cx + dx + 4 * S, Y(v) + 4 * S], fill=INK, outline=BG, width=S)
        g.text((cx, y0 + 18 * S), name, font=fl, fill=INK, anchor='mm')
        g.text((cx, y0 + 40 * S), f'mean {m:.2f}', font=fs, fill=MUTED, anchor='mm')
    g.line([(x0, y0), (x0 + 440 * S, y0)], fill=MUTED, width=S)
im = im.resize((W // S, H // S), Image.LANCZOS); im.save(a.out); print('saved', a.out)
