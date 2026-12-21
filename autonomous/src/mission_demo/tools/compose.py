"""Compose the demo video from one recorded mission: same look as the earlier 63-capture mission video, more panels.

  python tools/compose.py <work_dir> --run <name> --out <dir> [--backdrop sky.jpg] [--geometry geometry.npz --geometry-metadata geometry.json]
      [--preview t1,t2,...] [--encode] [--ffmpeg ffmpeg]

CPU only. Reads what the flight and the render steps wrote under <work_dir> and draws every frame:
  missions/<run>/{trajectory,events,captures}.jsonl, score.json     the flown mission (no numbers are invented here)
  frames/<run>/{nav,sci}, nav.jsonl, sci.jsonl                      what the flight's cameras and U-Net produced
  chase/<run>/chase, frames.jsonl                                   path-traced third-person view at the logged poses
  site/<run>/{shots,scores}.json, *__{d,h}.npy, *__heat.npy         telephoto frames at the flown poses, detector scores
  lwir/<run>/lwir.json, *.npz                                       thermal zoom frames at the flown poses

The mission clock runs continuously, no cuts. Only the replay speed changes, and it is always on screen.
"""
import argparse
import bisect
import json
import subprocess
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

W, H, FPS = 1920, 1080, 24
YELLOW, BLUE, ORANGE, GREEN, RED, PALE, SOFT = '#ffff00', '#57b5f5', '#f0b83e', '#b8e771', '#ff5a5f', '#b8dce1', '#aac4cc'
PHASES = [('coverage', 'Coverage flight', BLUE), ('revisit', 'Damage revisits', ORANGE), ('hover', 'Hover', '#d68cff'), ('home', 'Return HOME', GREEN)]
FAMILY = {'micrometeoroid_crater': 'crater', 'film_perforation': 'perforation', 'membrane_or_panel_tear': 'tear', 'healthy': 'healthy decoy'}
LEFT = (40, 150, 1150, 880)            # schematic pane
FONT_DIR = '/usr/share/fonts/truetype/liberation'


def jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def fonts(a):
    reg, bold = a.font or f'{FONT_DIR}/LiberationSans-Regular.ttf', a.bold_font or f'{FONT_DIR}/LiberationSans-Bold.ttf'
    cache = {}

    def F(size, b=False):
        k = (size, b)
        if k not in cache: cache[k] = ImageFont.truetype(bold if b else reg, size)
        return cache[k]
    return F


class Mission:
    def __init__(self, work, run):
        m = Path(work) / 'missions' / run
        self.T = jsonl(m / 'trajectory.jsonl'); self.ev = jsonl(m / 'events.jsonl'); self.caps = jsonl(m / 'captures.jsonl')
        self.score = json.loads((m / 'score.json').read_text()); self.cfg = json.loads((m / 'config.json').read_text())
        self._t = [r['t'] for r in self.T]; self.t = np.array(self._t); self.p = np.array([r['p'] for r in self.T])
        self.v = np.array([r['v'] for r in self.T]); self.clear = np.array([r['clear'] for r in self.T])
        self.err = np.array([r.get('pos_err') or 0. for r in self.T]); self.sig = np.array([r.get('sig_pos') or 0. for r in self.T])
        self.est = np.array([r['est_p'] if r.get('est_p') else r['p'] for r in self.T])
        ev = lambda name: next((e for e in self.ev if e.get('event') == name), None)
        self.rev_start = ev('revisit_start')['t']; self.hover_start = ev('hover_start'); self.hover_end = ev('hover_end'); self.home_start = ev('revisit_home')['t']
        self.results = [e for e in self.ev if e.get('event') == 'revisit_capture']; self.cues = ev('stage2_cues')
        self.t_end = float(self.t[-1])
        d = np.diff(self.p, axis=0); self.path = np.concatenate([[0.], np.cumsum(np.linalg.norm(d, axis=1))])
        self.dv = self.score.get('delta_v_mps', {})

    def index(self, t):
        return max(0, bisect.bisect_right(self._t, t) - 1)

    def phase(self, t):
        if t < self.rev_start: return 'coverage'
        if self.hover_start and self.hover_start['t'] <= t < self.hover_end['t']: return 'hover'
        if t >= self.home_start: return 'home'
        return 'revisit'


def build_timeline(M, a):
    """Video frame -> mission time. Speed per mission-time span, with short ramps; the clock never jumps."""
    spans = [(0, 40, a.speed_start), (M.rev_start - 8, M.rev_start + 18, a.speed_cue)]
    for e in M.results:
        spans.append((e['t'] - 7, e['t'] + 1.5, a.speed_capture))
    if M.hover_start:
        spans.append((M.hover_start['t'] - 1, M.hover_end['t'] + 1, a.speed_hover))
    def base(t):
        if t < M.rev_start: return a.speed_coverage
        if t >= M.home_start: return a.speed_home
        return a.speed_revisit
    dt = 0.1; ts = np.arange(0, M.t_end + dt, dt); sp = np.array([base(t) for t in ts], float)
    for t0, t1, s in spans:
        sp[(ts >= t0) & (ts <= t1)] = np.minimum(sp[(ts >= t0) & (ts <= t1)], s)
    # Limit the speed change: geometric ramp over mission time, both ways, so no jolt.
    r = a.ramp ** (dt * 2)
    for _ in range(2):
        for i in range(1, len(sp)): sp[i] = min(sp[i], sp[i - 1] * r)
        for i in range(len(sp) - 2, -1, -1): sp[i] = min(sp[i], sp[i + 1] * r)
    vt = np.concatenate([[0.], np.cumsum(dt / sp[:-1])])            # video seconds at each mission time
    n = int(vt[-1] * FPS) + 1
    mission = np.interp(np.arange(n) / FPS, vt, ts)
    speed = np.interp(mission, ts, sp)
    return mission, speed


class Schematic:
    """The fixed 3D view of the earlier video: canonical JWST triangles under one orthographic camera, Milky Way behind."""

    def __init__(self, a, M, F):
        x0, y0, x1, y1 = LEFT; self.box = LEFT
        g = np.load(a.geometry); mesh, ids = g['triangles'], g['path_ids']; meta = json.loads(Path(a.geometry_metadata).read_text())
        right = np.array([.70710678, .70710678, 0]); up = np.array([-.35355339, .35355339, .8660254]); depth = np.cross(right, up)
        pts = np.concatenate([M.p, mesh.reshape(-1, 3)])
        proj = np.stack([pts @ right, pts @ up], 1); low, high = proj.min(0), proj.max(0); center = (low + high) / 2
        scale = min((x1 - x0) / (high[0] - low[0]), (y1 - y0) / (high[1] - low[1])) * .9

        def project(p):
            q = (np.stack([np.asarray(p) @ right, np.asarray(p) @ up], -1) - center) * scale
            return np.stack([(x0 + x1) / 2 + q[..., 0], (y0 + y1) / 2 - q[..., 1]], -1)
        self.project = project
        img = Image.new('RGB', (W, H), '#000000')
        if a.backdrop:
            with Image.open(a.backdrop) as s:
                sky = ImageOps.fit(s.convert('RGB'), (x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
            img.paste(ImageEnhance.Brightness(sky).enhance(.32), (x0, y0))
        d = ImageDraw.Draw(img)
        mean = {'goldanodised': (178, 139, 62), 'silverblanket': (214, 212, 208), 'goldkapton': (186, 150, 86), 'titanium': (150, 150, 150), 'solarcell': (40, 50, 90)}
        comp = ['goldanodised' if 'Mirror/' in p else 'silverblanket' if '/Sunshield/' in p else 'solarcell' if '/SolarArray/' in p else 'goldkapton' if '/Bus/' in p else 'titanium' for p in meta['paths']]
        n = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0]); shade = np.abs(n @ depth) / np.maximum(np.linalg.norm(n, axis=1), 1e-10)
        tris = project(mesh)
        for i in np.argsort(mesh.mean(1) @ depth):
            c = tuple((np.array(mean[comp[ids[i]]]) * (.55 + .45 * shade[i])).astype(int))
            d.polygon([tuple(p) for p in tris[i]], fill=c)
        self.base = img


def tonemap(hdr, ref=None):
    """Display only: Reinhard on radiance scaled so the frame's bright end (or the given reference) reads."""
    x = np.asarray(hdr, np.float32).clip(0)
    s = ref if ref is not None else max(np.percentile(x.mean(-1), 99.5), 1e-6)
    x = x / s * 1.5; x = x / (1 + x)
    return (np.power(x, 1 / 2.2).clip(0, 1) * 255).astype(np.uint8), s


def contain(img, box):
    return ImageOps.contain(img, box, Image.Resampling.LANCZOS)


class Assets:
    def __init__(self, work, run):
        w = Path(work)
        self.frames = w / 'frames' / run; self.chase_dir = w / 'chase' / run; self.site = w / 'site' / run; self.lwir = w / 'lwir' / run
        self.sci = jsonl(self.frames / 'sci.jsonl'); self.sci_t = [s['t'] for s in self.sci]
        self.nav = jsonl(self.frames / 'nav.jsonl'); self.nav_t = [n['t'] for n in self.nav]
        ch = jsonl(self.chase_dir / 'frames.jsonl'); ch = sorted({f['name']: f for f in ch}.values(), key=lambda f: f['t'])
        self.chase = ch; self.chase_t = [f['t'] for f in ch]
        self.shots = json.loads((self.site / 'shots.json').read_text()) if (self.site / 'shots.json').exists() else []
        self.scores = {s['shot']: s for s in json.loads((self.site / 'scores.json').read_text())} if (self.site / 'scores.json').exists() else {}
        self.lw = {r['key']: r for r in json.loads((self.lwir / 'lwir.json').read_text())} if (self.lwir / 'lwir.json').exists() else {}
        self.cache = {}

    def _img(self, key, loader):
        c = self.cache
        if key not in c:
            if len(c) > 40: c.clear()
            c[key] = loader()
        return c[key]

    def sci_panels(self, t, box):
        i = bisect.bisect_right(self.sci_t, t) - 1
        if i < 0: return None
        def load():
            return (contain(Image.open(self.frames / 'sci' / f'{i:03d}_rgb.jpg').convert('RGB'), box), contain(Image.open(self.frames / 'sci' / f'{i:03d}_mask.png').convert('RGB'), box))
        return i, self._img(('sci', i, box), load)

    def nav_panel(self, t, box):
        i = max(0, bisect.bisect_right(self.nav_t, t) - 1)
        if not self.nav: return None
        n = self.nav[i]

        def load():
            im = Image.open(self.frames / 'nav' / f"{n['name']}.jpg").convert('RGB'); d = ImageDraw.Draw(im)
            for (u, v), used in zip(n['uv'], n['used']):
                d.ellipse([u / 2 - 7, v / 2 - 7, u / 2 + 7, v / 2 + 7], outline='#3cdc5a' if used else '#ffb000', width=2)
            return contain(im, box)
        return n, self._img(('nav', i, box), load)

    def chase_panel(self, t, box):
        if not self.chase: return None
        i = max(0, bisect.bisect_right(self.chase_t, t) - 1); f = self.chase[i]
        return self._img(('chase', i, box), lambda: contain(Image.open(self.chase_dir / 'chase' / f"{f['name']}.jpg").convert('RGB'), box))

    def shot_for(self, key, kind='capture'):
        return next((s for s in self.shots if s['key'] == key and s['kind'] == kind), None)

    def hover_shot(self, t):
        hs = [s for s in self.shots if s['kind'] == 'hover' and s['t'] <= t + 1e-6]
        return hs[-1] if hs else None

    def telephoto(self, s, box, crop_px=64, crop_py=54):
        """Full telephoto frame with the site ringed, the site crop, and the healthy reference crop (same display scale)."""
        def load():
            d = np.load(self.site / f"{s['shot']}__d.npy", mmap_mode='r'); hp = self.site / f"{s['shot']}__h.npy"
            u, v = int(round(s['u'])), int(round(s['v']))
            y0, x0 = np.clip(v - crop_py // 2, 0, d.shape[0] - crop_py), np.clip(u - crop_px // 2, 0, d.shape[1] - crop_px)
            cd = np.asarray(d[y0:y0 + crop_py, x0:x0 + crop_px, :3], np.float32)
            ref = max(np.percentile(cd.mean(-1), 99.8), 1e-6)
            full, _ = tonemap(np.asarray(d[::2, ::2, :3], np.float32))
            fi = Image.fromarray(full); dr = ImageDraw.Draw(fi); dr.ellipse([u / 2 - 44, v / 2 - 44, u / 2 + 44, v / 2 + 44], outline=YELLOW, width=7)
            cdi = Image.fromarray(tonemap(cd, ref)[0]).resize(box, Image.NEAREST); chi = None
            if hp.exists():
                h = np.load(hp, mmap_mode='r'); chi = Image.fromarray(tonemap(np.asarray(h[y0:y0 + crop_py, x0:x0 + crop_px, :3], np.float32), ref)[0]).resize(box, Image.NEAREST)
            return contain(fi, box), cdi, chi, (int(x0), int(y0), crop_px)
        return self._img(('tele', s['shot'], box), load)

    def hover_window(self, s, box, w=300, h=250):
        """The same fixed part of the telephoto frame through the hold, so the site's own drift in the frame is what moves."""
        hs = [x for x in self.shots if x['kind'] == 'hover'] or [s]
        u0, v0 = int(np.mean([x['u'] for x in hs])), int(np.mean([x['v'] for x in hs]))

        def load():
            d = np.load(self.site / f"{s['shot']}__d.npy", mmap_mode='r'); y0, x0 = np.clip(v0 - h // 2, 0, d.shape[0] - h), np.clip(u0 - w // 2, 0, d.shape[1] - w)
            c = np.asarray(d[y0:y0 + h, x0:x0 + w, :3], np.float32); im = Image.fromarray(tonemap(c, max(np.percentile(c.mean(-1), 99.8), 1e-7))[0]).resize(box, Image.BICUBIC)
            k = box[0] / w; x, y = (s['u'] - x0) * k, (s['v'] - y0) * k; dr = ImageDraw.Draw(im); dr.ellipse([x - 30, y - 30, x + 30, y + 30], outline=YELLOW, width=2)
            return im
        return self._img(('hwin', s['shot'], box), load)

    def lwir_panels(self, key, box):
        r = self.lw.get(key)
        if r is None: return None

        def load():
            z = np.load(self.lwir / r['file'])
            hk, ck = z['healthy'], z['combined']; u0, v0 = int(r['col']), int(r['row'])
            near = hk[max(0, v0 - 120):v0 + 120, max(0, u0 - 120):u0 + 120]; lo, hi = np.nanpercentile(near, 2) - 6, np.nanpercentile(near, 99.5) + 6      # display range around the site's surface
            stops = np.array([[0, 0, 0], [59, 13, 107], [186, 33, 84], [250, 140, 10], [255, 255, 217]], float); x = np.linspace(0, 1, len(stops))
            def colour(a):
                n = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1); return np.stack([np.interp(n, x, stops[:, i]) for i in range(3)], -1).astype(np.uint8)
            im = Image.fromarray(colour(ck)); d = ImageDraw.Draw(im); u, v = r['col'], r['row']
            d.ellipse([u - 22, v - 22, u + 22, v + 22], outline='#ffffff', width=2)
            delta = np.abs(ck - hk); dn = (np.clip(delta / max(np.nanmax(delta), 1e-6), 0, 1) ** .5 * 255).astype(np.uint8)
            di = Image.fromarray(np.stack([dn, dn, dn], -1)); d2 = ImageDraw.Draw(di); d2.ellipse([u - 22, v - 22, u + 22, v + 22], outline=YELLOW, width=2)
            return contain(im, box), contain(di, box)
        return r, self._img(('lwir', key, box), load)


def plot_hold(M, t, box, F):
    """Hover: distance from the hold point, true and on the vehicle's own estimate, and speed, from the mission's 1 Hz samples."""
    w, h = box; im = Image.new('RGB', box, '#0a0d10'); d = ImageDraw.Draw(im)
    s0, s1 = M.hover_start['t'], M.hover_end['t']; goal = np.array(M.hover_start['goal'])
    i0, i1 = M.index(s0), M.index(s1); i = min(M.index(t), i1)
    tt = M.t[i0:i1 + 1] - s0; dist = np.linalg.norm(M.p[i0:i1 + 1] - goal, axis=1) * 100; est = np.linalg.norm(M.est[i0:i1 + 1] - goal, axis=1) * 100
    speed = np.linalg.norm(M.v[i0:i1 + 1], axis=1) * 1000; n = i - i0 + 1
    ax = [(26, h // 2 - 8, 'Distance from hold point (cm)', [(dist, BLUE, 'true'), (est, GREEN, 'on its estimate')], 15.), (h // 2 + 22, h - 20, 'Speed (mm/s)', [(speed, ORANGE, '')], 30.)]
    x0, x1 = 44, w - 10
    for y0, y1, label, lines, top in ax:
        d.text((x0, y0 - 19), label, font=F(14), fill=PALE)
        d.rectangle([x0, y0, x1, y1], outline='#39424a'); d.text((8, y0 - 2), f'{top:.0f}', font=F(12), fill=SOFT); d.text((24, y1 - 13), '0', font=F(12), fill=SOFT)
        lx = x1 - 96
        for series, col, tag in lines:
            if n > 1: d.line([(x0 + (x1 - x0) * tt[k] / (s1 - s0), y1 - (y1 - y0) * min(series[k], top) / top) for k in range(n)], fill=col, width=2)
            if tag: d.text((lx, y1 - 18 if col == GREEN else y0 + 3), tag, font=F(13), fill=col)
    d.text((x0, h - 17), '0 s', font=F(12), fill=SOFT); d.text((x1 - 38, h - 17), f'{s1 - s0:.0f} s', font=F(12), fill=SOFT)
    return im


class Composer:
    def __init__(self, a):
        self.a = a; self.F = fonts(a); self.M = Mission(a.work, a.run); self.A = Assets(a.work, a.run)
        self.S = Schematic(a, self.M, self.F); self.mission, self.speed = build_timeline(self.M, a)
        M = self.M
        self.xy = self.S.project(M.p); self.home_xy = self.S.project(M.p[0][None])[0]
        self.cap_xy = [(c['t'], self.S.project(M.p[M.index(c['t'])][None])[0]) for c in M.caps]
        s = M.score['score']; rv = M.score['revisit']
        self.stats = (f"{s['captures']} science captures | {len(rv['confirmed_any'])} damage sites confirmed | {M.path[-1]:.0f} m flown | "
                      f"closest {s['min_clearance_m']:.2f} m | {s['home_error_m'] * 100:.1f} cm home error")
        at = lambda t: int(np.searchsorted(self.mission, t))
        self.chapters = [(0, 1, 'Coverage flight', 'Frozen PPO picks each view. Position comes only from the camera, IMU and star tracker.', BLUE),
                         (at(M.rev_start) - 2 * FPS, 2, 'Detect damage', 'Detector cues from the coverage looks; a learned chooser picks the sites worth revisiting.', ORANGE),
                         (at(M.hover_start['t']), 3, f"Hover at {M.hover_start['key']}", f"Station-keeping {M.hover_end['t'] - M.hover_start['t']:.0f} s at a confirmed crater, instruments on the site.", '#d68cff'),
                         (at(M.home_start), 4, 'Return HOME', 'Revisit budget done: the inspector flies home on its own estimate.', GREEN)]
        self.static = self.static_layer()

    def static_layer(self):
        F = self.F; img = self.S.base.copy(); d = ImageDraw.Draw(img)
        d.text((40, 20), 'Autonomous inspection of JWST', font=F(36, True), fill='white')
        d.text((40, 72), 'One continuous flight: camera-only navigation, damage detection, hover at a damaged site, return home', font=F(21), fill=PALE)
        d.text((40, 108), 'Recorded mission replay. 3D schematic from recorded trajectory and canonical JWST geometry', font=F(17), fill=SOFT)
        lx = 48; ly = LEFT[1] + 8
        d.ellipse((lx, ly + 5, lx + 8, ly + 13), fill=YELLOW); d.text((lx + 16, ly), 'Capture positions', font=F(16), fill='#d3dadd')
        d.polygon([(lx + 4, ly + 25), (lx + 10, ly + 32), (lx + 4, ly + 39), (lx - 2, ly + 32)], fill=RED); d.text((lx + 16, ly + 23), 'Damage confirmed', font=F(16), fill='#d3dadd')
        d.polygon([(lx + 4, ly + 48), (lx + 10, ly + 55), (lx + 4, ly + 62), (lx - 2, ly + 55)], outline='#d3dadd'); d.text((lx + 16, ly + 46), 'Healthy decoy cleared', font=F(16), fill='#d3dadd')
        if self.a.backdrop:
            d.text((40, LEFT[3] + 6), 'Illustrative sky: ESO/S. Brunier · CC BY 4.0', font=F(15), fill=SOFT)
        d.text((40, 978), self.stats, font=F(21), fill='white')
        d.text((40, 1012), 'Simulated mission. One selected flight, not a statistic; study results are reported separately.', font=F(16), fill=PALE)
        return img

    def timeline_bar(self, d, t):
        M, F = self.M, self.F; x0, x1, y = 40, LEFT[2], 918; T = M.t_end
        hs, he = (M.hover_start['t'], M.hover_end['t']) if M.hover_start else (None, None)
        spans = [(0, M.rev_start, BLUE), (M.rev_start, hs, ORANGE), (hs, he, '#d68cff'), (he, M.home_start, ORANGE), (M.home_start, T, GREEN)]
        X = lambda v: x0 + (x1 - x0) * v / T
        for a0, a1, col in spans:
            d.rectangle([X(a0), y, X(a1), y + 12], outline=col, fill=col if t >= a1 else None)
            if a0 < t < a1: d.rectangle([X(a0), y, X(t), y + 12], fill=col)
        for c, _ in self.cap_xy:
            d.line([X(c), y - 5, X(c), y - 1], fill=YELLOW if c <= t else '#555533')
        for e in M.results:
            d.polygon([(X(e['t']), y + 15), (X(e['t']) + 4, y + 21), (X(e['t']) - 4, y + 21)], fill=(RED if e['outcome'] == 'confirmed' else '#d3dadd') if e['t'] <= t else '#553333')
        d.line([X(t), y - 8, X(t), y + 24], fill='white', width=2)
        ph = M.phase(t)
        for i, (k, label, col) in enumerate(PHASES):
            d.text((x0 + i * 205, y + 26), f'{i + 1}. {label}', font=F(17, ph == k), fill=col if ph == k else '#6d7a80')

    def left(self, img, t):
        M = self.M; d = ImageDraw.Draw(img); F = self.F; i = M.index(t)
        idx = list(range(0, i, 8)) + [i]
        if len(idx) > 1:
            # split the path by phase colour
            rs = M.index(M.rev_start)
            pre = [k for k in idx if k <= rs]; post = [k for k in idx if k >= rs]
            if len(pre) > 1: d.line([tuple(self.xy[k]) for k in pre], fill=BLUE, width=3)
            if len(post) > 1: d.line([tuple(self.xy[k]) for k in post], fill=ORANGE, width=3)
        for c, (x, y) in self.cap_xy:
            if c <= t: d.ellipse((x - 3.5, y - 3.5, x + 3.5, y + 3.5), fill=YELLOW)
        for e in M.results:
            if e['t'] <= t:
                x, y = self.xy[M.index(e['t'])]
                pts = [(x, y - 8), (x + 8, y), (x, y + 8), (x - 8, y)]
                if e['outcome'] == 'confirmed': d.polygon(pts, fill=RED, outline='white')
                else: d.polygon(pts, outline='#d3dadd')
        hx, hy = self.home_xy; ix, iy = self.xy[i]
        d.line((hx, hy, hx + 28, hy - 34), fill=ORANGE); d.text((hx + 32, hy - 52), 'Home', font=F(18), fill=ORANGE)
        d.ellipse((hx - 7, hy - 7, hx + 7, hy + 7), fill=ORANGE, outline='white')
        ring = M.phase(t) == 'hover'
        if ring:
            r = 16 + 4 * np.sin(t * 1.3); d.ellipse((ix - r, iy - r, ix + r, iy + r), outline='#d68cff', width=3)
        d.line((ix, iy, ix - 28, iy + 34), fill=GREEN); d.text((ix - 90, iy + 36), 'Inspector', font=F(18), fill=GREEN)
        d.ellipse((ix - 7, iy - 7, ix + 7, iy + 7), fill=GREEN, outline='white')
        self.timeline_bar(d, t)

    def clock(self, d, t, speed, y):
        F = self.F; M = self.M; end = M.t_end
        d.text((1180, y), f'Simulated mission {int(t // 60)}m {t % 60:04.1f}s / {int(end // 60)}m {end % 60:04.1f}s', font=F(23), fill='white')
        sp = f'{speed:.0f}x' if speed >= 10 else f'{speed:.1f}x'
        r = M.T[M.index(t)]; extra = f"  |  Position error {r.get('pos_err') or 0:.2f} m  |  Clearance {r['clear']:.1f} m" if M.phase(t) != 'coverage' else ''
        d.text((1180, y + 32), f'Replay speed {sp}  |  ' + ('No cuts' if extra else 'Continuous recorded trajectory; no cuts') + extra, font=F(16), fill=PALE)

    def telemetry(self, d, t, y):
        M, F = self.M, self.F; r = M.T[M.index(t)]
        speed = np.linalg.norm(r['v']); mode = r.get('mode', '')
        rows = [f"Position error (true) {r.get('pos_err') or 0:.3f} m   filter 1σ {r.get('sig_pos') or 0:.3f} m",
                f"Clearance {r['clear']:.2f} m (keep-out 2.0 m)   speed {speed * 100:.1f} cm/s   nav {mode}"]
        for k, s in enumerate(rows): d.text((1180, y + k * 24), s, font=F(16), fill=PALE)

    def right_coverage(self, img, d, t):
        F, A = self.F, self.A; box = (345, 288)
        d.text((1180, 120), 'Actual RGB input', font=F(20), fill=ORANGE); d.text((1540, 120), 'Flown prediction', font=F(20), fill=ORANGE)
        p = A.sci_panels(t, box)
        if p is None:
            d.text((1180, 250), 'No onboard capture yet', font=F(20), fill=PALE)
        else:
            i, (a, b) = p
            img.paste(a, (1180, 150 + (288 - a.height) // 2)); img.paste(b, (1540, 150 + (288 - b.height) // 2))
            d.text((1180, 442), f'Capture {i + 1}/{len(A.sci)} at {A.sci_t[i]:,.1f} simulated s', font=F(18), fill=ORANGE)
        for k, (label, col) in enumerate([('Mirror', '#57b5f5'), ('Sunshield', '#f0b83e'), ('Body', '#e6575c'), ('Other', '#919191'), ('Background', '#141920')]):
            x = 1540 + (k % 3) * 118; y = 442 + (k // 3) * 22
            d.rectangle((x, y + 2, x + 12, y + 14), fill=col, outline='#c3cdd2'); d.text((x + 17, y), label, font=F(14), fill=PALE)

    def right_lower(self, img, d, t, y=492):
        F, A = self.F, self.A
        d.text((1180, y), 'Third-person view (path traced)', font=F(18), fill=ORANGE); d.text((1625, y), 'Navigation camera (flown)', font=F(18), fill=ORANGE)
        c = A.chase_panel(t, (430, 242))
        if c is not None: img.paste(c, (1180, y + 28))
        n = A.nav_panel(t, (260, 217))
        if n is not None:
            rec, im = n; img.paste(im, (1625, y + 28))
            u = sum(rec['used']); d.text((1625, y + 28 + im.height + 3), f'landmarks in fix {u}', font=F(14), fill='#3cdc5a')
            d.text((1775, y + 28 + im.height + 3), f'unused {len(rec["used"]) - u}', font=F(14), fill='#ffb000')

    def unseen(self, key):
        """The cue of a candidate no coverage look resolved is neutral (dmg/detect.py UNSEEN_CUE)."""
        c = next((c for c in (self.M.cues or {}).get('cues', []) if c['key'] == key), None)
        return c is not None and c['bin'] == 'unseen' and not c['lwir']

    def board(self, d, t, y):
        """The revisit list so far: site, family, Stage 2 cue, what the camera frame shows."""
        M, F, A = self.M, self.F, self.A; done = [e for e in M.results if e['t'] <= t]
        d.text((1180, y), 'Site', font=F(14, True), fill=SOFT); d.text((1262, y), 'Type', font=F(14, True), fill=SOFT); d.text((1400, y), 'Cue', font=F(14, True), fill=SOFT)
        d.text((1500, y), 'Frame detector', font=F(14, True), fill=SOFT); d.text((1630, y), 'Flight rule (at the true pose)', font=F(14, True), fill=SOFT)
        for k, e in enumerate(done):
            yy = y + 19 + k * 17; s = A.shot_for(e['key']); sc = A.scores.get(s['shot']) if s else None; lw = A.lw.get(e['key'])
            d.text((1180, yy), e['key'], font=F(14), fill='white'); d.text((1262, yy), FAMILY.get(s['family'] if s else 'healthy', ''), font=F(14), fill=PALE)
            d.text((1400, yy), 'unseen' if self.unseen(e['key']) else f"{e['cue']:.2f}" if e.get('cue') is not None else '', font=F(14), fill=PALE)
            hit = False
            if lw is not None: txt = f"LWIR {lw['contrast_k']:.1f} K"; hit = lw.get('observable', False)
            elif sc is not None and sc.get('p_site') is not None: txt = f"p = {sc['p_site']:.2f}"; hit = sc['p_site'] >= .5
            else: txt = ''
            d.text((1500, yy), txt, font=F(14, hit), fill=RED if hit else PALE)
            d.text((1630, yy), {'confirmed': 'confirmed', 'cleared_healthy': 'cleared', 'not_resolved': 'not resolved'}.get(e['outcome'], e['outcome']), font=F(14), fill='#d3dadd')

    def right_detect(self, img, d, t):
        F, A, M = self.F, self.A, self.M; box = (345, 288)
        last = [e for e in M.results if e['t'] <= t + 2.5]
        if not last:
            d.text((1180, 120), 'Stage 2 cues at the end of coverage', font=F(20), fill=ORANGE)
            allc = M.cues['cues'] if M.cues else []; cues = sorted(allc, key=lambda c: (-c['cue'], zlib.crc32(c['key'].encode())))[:12]
            nd = sum(not c['key'].startswith('A') for c in allc)
            d.text((1180, 152), f'{len(allc) - nd} candidate sites and {nd} healthy decoys the flight cannot tell apart. The top 12:', font=F(16), fill=PALE)
            d.text((1180, 174), 'the learned chooser plans its revisits from these cues, delta-v used and time left.', font=F(16), fill=PALE)
            for k, c in enumerate(cues):
                y = 208 + k * 19; d.text((1180, y), c['key'], font=F(14), fill='white')
                d.rectangle([1280, y + 3, 1280 + 300, y + 13], outline='#39424a'); d.rectangle([1280, y + 3, 1280 + 300 * c['cue'], y + 13], fill=ORANGE)
                d.text((1590, y), 'not seen in coverage: neutral' if self.unseen(c['key']) else f"{c['cue']:.2f}" + (' (thermal)' if c['lwir'] else ''), font=F(14), fill=PALE)
            return
        e = last[-1]; s = A.shot_for(e['key']); key = e['key']; fam = s['family'] if s else 'healthy'
        lw = A.lwir_panels(key, box) if fam == 'membrane_or_panel_tear' else None
        if lw is not None:
            r, (a, b) = lw
            d.text((1180, 120), f'Thermal zoom 72.8 mm: {key}', font=F(20), fill=ORANGE); d.text((1540, 120), 'Change vs healthy scene', font=F(20), fill=ORANGE)
            img.paste(a, (1180, 150)); img.paste(b, (1540, 150))
            d.text((1180, 442), f"Tear at {r['range_m']:.1f} m: {r['contrast_k']:.1f} K change vs the healthy scene (threshold {r['threshold_k']:.2f} K)", font=F(16), fill=RED if r.get('observable') else PALE)
            d.text((1180, 464), 'Thermal frame rendered at the flown pose from the digital twin thermal record', font=F(14), fill=SOFT)
            return
        if s is None:
            d.text((1180, 250), f'{key}: no frame', font=F(18), fill=PALE); return
        full, cd, ch, (x0, y0, size) = A.telephoto(s, box)
        sc = A.scores.get(s['shot'], {})
        d.text((1180, 120), f'Telephoto 150 mm: {key}', font=F(20), fill=ORANGE); d.text((1540, 120), 'Site, 64 x 54 px crop', font=F(20), fill=ORANGE)
        img.paste(full, (1180, 150 + (288 - full.height) // 2)); img.paste(cd, (1540, 150))
        if ch is not None:
            sm = ch.resize((110, 92), Image.NEAREST); img.paste(sm, (1540 + 345 - 110, 150 + 288 - 92)); ImageDraw.Draw(img).rectangle([1540 + 345 - 110, 150 + 288 - 92, 1540 + 345, 150 + 288], outline='#c3cdd2')
            d.rectangle([1540 + 345 - 110, 150 + 288 - 112, 1540 + 345, 150 + 288 - 93], fill='#0b0f12'); d.text((1540 + 345 - 104, 150 + 288 - 111), 'healthy scene', font=F(13), fill='#d3dadd')
        p = sc.get('p_site'); ph = sc.get('p_site_h')
        d.text((1180, 442), f"{FAMILY.get(fam, fam).capitalize()} at {s['range_m']:.1f} m" + (f": detector p = {p:.2f}" if p is not None else '') + (f" (healthy frame {ph:.3f})" if ph is not None else ''), font=F(18), fill=RED if (p or 0) >= .5 else PALE)
        if sc.get('peak_uv'):
            d.text((1180, 466), f"Whole-frame scan, not told where to look: peak {sc['peak_p']:.2f}, {sc['peak_dist_px']:.0f} px from the site", font=F(14), fill=SOFT)

    def right_hover(self, img, d, t):
        F, A, M = self.F, self.A, self.M; box = (345, 288); key = M.hover_start['key']
        s = A.hover_shot(t) or A.shot_for(key); elapsed = t - M.hover_start['t']
        d.text((1180, 120), f'Hover at {key}: telephoto', font=F(20), fill='#d68cff'); d.text((1540, 120), 'Holding on the camera estimate', font=F(20), fill='#d68cff')
        if s is not None:
            img.paste(A.hover_window(s, box), (1180, 150))
            sc = A.scores.get(s['shot'], {})
            if sc.get('p_site') is not None:
                d.text((1180, 442), f"Crater at {s['range_m']:.1f} m, detector p = {sc['p_site']:.2f}" + (f"; scan peak {sc['peak_dist_px']:.0f} px from it" if sc.get('peak_uv') else ''), font=F(16), fill=RED if sc['p_site'] >= .5 else PALE)
        img.paste(plot_hold(M, t, box, F), (1540, 150))
        g = np.array(M.hover_start['goal']); i0, i = M.index(M.hover_start['t']), M.index(t)
        dist = np.linalg.norm(M.p[i0:i + 1] - g, axis=1) * 100; est = np.linalg.norm(M.est[i0:i + 1] - g, axis=1) * 100
        d.text((1180, 464), f"Hold {min(elapsed, M.hover_end['t'] - M.hover_start['t']):5.1f} s of {M.hover_end['t'] - M.hover_start['t']:.0f} s   within {est.max():.1f} cm on its estimate, {dist.max():.1f} cm true", font=F(16), fill='white')

    SCOPE = {'coverage': 'Navigation: landmarks from the camera + IMU + star tracker. Third-person view is for the viewer; the vehicle never sees it.',
             'revisit': 'In flight, cues come from the detector score table and sites are confirmed by the digital twin observability rule. Frame scores are the detector run after the flight.',
             'hover': 'The hold runs on the camera estimate. The true distance from the hold point is mostly the error of that estimate.',
             'home': 'In flight, cues come from the detector score table and sites are confirmed by the digital twin observability rule. Frame scores are the detector run after the flight.'}

    def banner(self, img, k):
        """Chapter line over the schematic for a few seconds after each phase starts."""
        for k0, n, title, text, col in self.chapters:
            if k0 <= k < k0 + int(4.5 * FPS):
                x0, y0, x1 = LEFT[0] + 200, LEFT[1] + 8, LEFT[2] - 8
                fade = min(1., (k - k0) / 8, (k0 + int(4.5 * FPS) - k) / 8)
                layer = Image.new('RGB', (x1 - x0, 62), '#0b0f12'); d = ImageDraw.Draw(layer)
                d.rectangle([0, 0, 5, 62], fill=col); d.text((16, 6), f'{n}. {title}', font=self.F(23, True), fill='white'); d.text((16, 36), text, font=self.F(16), fill=PALE)
                box = (x0, y0, x1, y0 + 62); img.paste(Image.blend(img.crop(box), layer, .92 * fade), box)

    def frame(self, k):
        t = float(self.mission[k]); speed = float(self.speed[k]); img = self.static.copy(); self.left(img, t); self.banner(img, k); d = ImageDraw.Draw(img); ph = self.M.phase(t)
        d.text((40, 1038), self.SCOPE[ph], font=self.F(16), fill=PALE)
        if ph == 'coverage' and t < self.M.rev_start - 2:
            self.right_coverage(img, d, t)
        elif ph == 'hover':
            self.right_hover(img, d, t)
        else:
            self.right_detect(img, d, t)
        self.right_lower(img, d, t, 492)
        if ph == 'coverage':
            self.clock(d, t, speed, 770); self.telemetry(d, t, 830)
        else:
            self.clock(d, t, speed, 770); self.board_or_telemetry(d, t)
        return img

    def board_or_telemetry(self, d, t):
        self.board(d, t, 828)

    def final(self):
        """Last frame with the mission summary over the top right panels (the final hold)."""
        M, F, A = self.M, self.F, self.A; img = self.frame(len(self.mission) - 1); d = ImageDraw.Draw(img); s = M.score['score']; rv = M.score['revisit']
        d.rectangle([1170, 110, 1910, 484], fill='#050708', outline='#39424a')
        d.text((1186, 122), 'Mission summary', font=F(26, True), fill=ORANGE)
        fams = {}
        for k in rv['confirmed_any']:
            f = A.shot_for(k); f = FAMILY.get(f['family'] if f else '', 'site'); fams[f] = fams.get(f, 0) + 1
        decoys = sum(e['outcome'] == 'cleared_healthy' for e in M.results); comp = s['components']; met = sum(c['targets_met'] for c in comp.values())
        g = np.array(M.hover_start['goal']); i0, i1 = M.index(M.hover_start['t']), M.index(M.hover_end['t'])
        dist = np.linalg.norm(M.p[i0:i1 + 1] - g, axis=1) * 100; est = np.linalg.norm(M.est[i0:i1 + 1] - g, axis=1) * 100; sp = np.linalg.norm(M.v[i0:i1 + 1], axis=1) * 1000
        scored = [A.scores[A.shot_for(e['key'])['shot']] for e in M.results if A.shot_for(e['key']) and A.shot_for(e['key'])['shot'] in A.scores]
        flagged = lambda fam: f"{sum((x.get('p_site') or 0) >= .5 for x in scored if x['family'] == fam)} of {sum(x['family'] == fam for x in scored)}"
        rows = [('Coverage', f"{met} of {len(comp)} component targets met, {s['captures']} captures, {M.score['decisions']} PPO decisions"),
                ('Damage', f"{len(rv['confirmed_any'])} sites confirmed: " + ', '.join(f"{v} {k}{'s' if v > 1 else ''}" for k, v in fams.items()) + f"; {decoys} decoys cleared"),
                ('Detector', f"frames scoring p >= 0.5: {flagged('micrometeoroid_crater')} craters, {flagged('film_perforation')} perforations, {flagged('healthy')} decoys"),
                ('Thermal', f"tears {', '.join(f'{r['contrast_k']:.1f}' for r in A.lw.values())} K against a {max([r['threshold_k'] for r in A.lw.values()] or [0]):.2f} K threshold"),
                ('Hover', f"{M.hover_end['t'] - M.hover_start['t']:.0f} s at {M.hover_start['key']}: within {est.max():.1f} cm of the hold point on its estimate ({dist.max():.1f} cm true)"),
                ('Navigation', f"camera, IMU and star tracker; {M.score['mode_ticks'].get('NOMINAL', 0) * 100 / sum(M.score['mode_ticks'].values()):.0f} % nominal, no fail-soft events"),
                ('Safety', f"closest {s['min_clearance_m']:.2f} m (keep-out 2.0 m), home error {s['home_error_m'] * 100:.1f} cm"),
                ('Delta-v', f"coverage {M.dv.get('coverage', 0):.1f} m/s, revisits and hover {M.dv.get('revisit', 0):.1f} m/s (ideal actuators)")]
        for k, (a, b) in enumerate(rows):
            d.text((1186, 164 + k * 39), a, font=F(18, True), fill='white'); d.text((1296, 166 + k * 39), b, font=F(16), fill=PALE)
        return img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('work'); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--backdrop'); ap.add_argument('--geometry', required=True); ap.add_argument('--geometry-metadata', required=True)
    ap.add_argument('--font'); ap.add_argument('--bold-font'); ap.add_argument('--ffmpeg', default='ffmpeg')
    ap.add_argument('--preview', default=''); ap.add_argument('--encode', action='store_true'); ap.add_argument('--name', default='jwst_mission_demo')
    ap.add_argument('--speed-start', type=float, default=12.0); ap.add_argument('--speed-coverage', type=float, default=95.0); ap.add_argument('--speed-cue', type=float, default=3.0)
    ap.add_argument('--speed-revisit', type=float, default=45.0); ap.add_argument('--speed-capture', type=float, default=2.5)
    ap.add_argument('--speed-hover', type=float, default=5.0); ap.add_argument('--speed-home', type=float, default=45.0); ap.add_argument('--ramp', type=float, default=1.35)
    ap.add_argument('--hold-s', type=float, default=8.0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    C = Composer(a); n = len(C.mission)
    print(f'{n} frames, {n / FPS:.1f} s; mission {C.M.t_end:.0f} s; {C.stats}', flush=True)
    if a.preview:
        for v in a.preview.split(','):
            if v == 'final':
                C.final().save(out / 'preview-final.png'); continue
            t = float(v); k = int(np.searchsorted(C.mission, t)); C.frame(min(k, n - 1)).save(out / f'preview-{int(t):05d}.png'); print('preview', t, 'video', round(k / FPS, 1), flush=True)
    if a.encode:
        movie = out / f'{a.name}_1080p.mp4'
        p = subprocess.Popen([a.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', 'pipe:0', '-an',
                              '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(movie)], stdin=subprocess.PIPE)
        for k in range(n):
            p.stdin.write(C.frame(k).tobytes())
            if k % 240 == 0: print(k, '/', n, flush=True)
        last = C.final().tobytes()
        for _ in range(int(a.hold_s * FPS)): p.stdin.write(last)
        p.stdin.close(); assert p.wait() == 0
        (out / 'edit.json').write_text(json.dumps(dict(fps=FPS, frames=n + int(a.hold_s * FPS), final_hold_s=a.hold_s, mission_time_s=[round(float(x), 2) for x in C.mission[::FPS]],
                                                       speed=[round(float(x), 2) for x in C.speed[::FPS]])))
        subprocess.check_call([a.ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(movie), '-vf', 'scale=1280:720:flags=lanczos', '-c:v', 'libx264', '-preset', 'medium', '-crf', '21',
                               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out / f'{a.name}_720p.mp4')])
        print('wrote', movie, flush=True)


if __name__ == '__main__':
    main()
