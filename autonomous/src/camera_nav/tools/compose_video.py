"""Compose the mission video frames from tools/render_video_frames.py output and the mission log.

Layout (1920x1080): third-person chase view (top left, 1280x720); nav camera with the detector's landmarks
(top right; green = in the consensus position fix, amber = detected but not used); telemetry (right); top-down
map of true vs estimated path and a mission timeline (bottom left). Detections are recomputed with the flight
detector on the re-rendered nav frame; the telemetry numbers are the logged flight values.

Usage (Isaac python for torch): /root/isaacpy.sh tools/compose_video.py <run_dir> <frames_dir> [--title T]
    [--target x,y,z] [--goal x,y,z] [--speed-note "x96"]
Writes <frames_dir>/comp/NNNNNN.jpg (encode with ffmpeg afterwards).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
CENTER = np.array([-3.9768, 5.2e-6, 5.2436]); SHELL_R = 14.444 + 1.738; KEEPOUT_R = SHELL_R + 2.0
GREEN, AMBER, WHITE, GREY, CYAN, RED = (60, 220, 90), (255, 176, 0), (235, 235, 235), (150, 150, 150), (80, 200, 255), (255, 80, 80)


def rot(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def chase_project(X, eye, look, w=1280, h=720, hfov=60.):
    f = np.asarray(look) - eye; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); u = np.cross(r, f)
    d = np.asarray(X) - eye; z = d @ f
    if z <= .1: return None
    fx = w / 2 / np.tan(np.radians(hfov) / 2)
    return w / 2 + fx * (d @ r) / z, h / 2 - fx * (d @ u) / z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run'); ap.add_argument('frames')
    ap.add_argument('--title', default='JWST inspector: camera-only navigation (path-traced nav camera)')
    ap.add_argument('--target', default=None); ap.add_argument('--goal', default=None)
    ap.add_argument('--speed-note', default='')
    ap.add_argument('--max-frames', type=int, default=0, help='compose only the first N rendered frames (tests)')
    ap.add_argument('--part', default='0/1', help='k/n: compose every n-th frame starting at k (parallel jobs; numbering stays global)')
    a = ap.parse_args()
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont
    from oa.camera import NavCamera
    from oa.detector import Detector, load_landmarks
    from oa.reloc import known_attitude_position
    fp = font_manager.findfont('DejaVu Sans'); fpb = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight='bold'))
    F = lambda s, b=False: ImageFont.truetype(fpb if b else fp, s)
    run, fr = Path(a.run), Path(a.frames); (fr / 'comp').mkdir(exist_ok=True)
    T = [json.loads(l) for l in open(run / 'trajectory.jsonl')]
    tt = np.array([r['t'] for r in T]); P = np.array([r['p'] for r in T]); E = np.array([r['est_p'] if r.get('est_p') else r['p'] for r in T])
    err = np.array([r.get('pos_err') or 0. for r in T]); sig = np.array([r.get('sig_pos') or 0. for r in T])
    caps = [json.loads(l) for l in open(run / 'captures.jsonl')]; cap_t = np.array([c['t'] for c in caps])
    score = json.loads((run / 'score.json').read_text())
    frames = [json.loads(l) for l in open(fr / 'frames.jsonl')]
    frames = sorted({f['name']: f for f in frames}.values(), key=lambda f: f['t'])
    if a.max_frames: frames = frames[:a.max_frames]
    tgt = np.array([float(v) for v in a.target.split(',')]) if a.target else None
    goal = np.array([float(v) for v in a.goal.split(',')]) if a.goal else None
    cam = NavCamera(); _, L = load_landmarks('/root/v3/data/landmarks-v4.json')
    import torch
    det = Detector('/root/v3/data/detector-dr-v2.ts', device='cuda' if torch.cuda.is_available() else 'cpu', sha=None)
    t_end = tt[-1]

    # Persistent matplotlib panels: map (bottom left) and error/sigma (right).
    fig_m = plt.figure(figsize=(6.4, 3.6), dpi=100, facecolor='#101418'); axm = fig_m.add_axes([.06, .1, .5, .82])
    axm.set_facecolor('#101418'); axm.set_aspect('equal'); axm.tick_params(colors='#999', labelsize=7)
    for sp in axm.spines.values(): sp.set_color('#444')
    th = np.linspace(0, 2 * np.pi, 200)
    axm.fill(CENTER[0] + SHELL_R * np.cos(th), CENTER[1] + SHELL_R * np.sin(th), color='#2a3440', lw=0)
    axm.plot(CENTER[0] + KEEPOUT_R * np.cos(th), CENTER[1] + KEEPOUT_R * np.sin(th), color='#aa4444', lw=.8, ls='--')
    axm.text(CENTER[0], CENTER[1], 'JWST', color='#8899aa', ha='center', va='center', fontsize=8)
    lim = np.abs(P[:, :2] - CENTER[:2]).max() + 3
    axm.set_xlim(CENTER[0] - lim, CENTER[0] + lim); axm.set_ylim(CENTER[1] - lim, CENTER[1] + lim)
    l_true, = axm.plot([], [], color='#4fc3f7', lw=1.2, label='true path')
    l_est, = axm.plot([], [], color='#ffb000', lw=.9, ls='--', label='camera estimate')
    s_cap = axm.scatter([], [], s=9, color='#e53935', zorder=3, label='science photo')
    p_now, = axm.plot([], [], 'o', color='white', ms=5)
    if goal is not None: axm.plot([goal[0]], [goal[1]], marker='x', color='#e040fb', ms=8, mew=2, label='hover point')
    axm.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=8, facecolor='#101418', edgecolor='#444', labelcolor='#ddd')
    axm.set_title('top-down map (x-y, m)', color='#bbb', fontsize=8)
    fig_e = plt.figure(figsize=(6.0, 2.2), dpi=100, facecolor='#101418'); axe = fig_e.add_axes([.1, .2, .86, .68])
    axe.set_facecolor('#101418'); axe.tick_params(colors='#999', labelsize=7)
    for sp in axe.spines.values(): sp.set_color('#444')
    l_err, = axe.plot([], [], color='#4fc3f7', lw=1, label='true position error')
    l_sig, = axe.plot([], [], color='#ffb000', lw=1, label='filter uncertainty (1σ)')
    axe.axhline(.35, color='#aa4444', lw=.7, ls='--'); axe.text(0, .36, ' capture tolerance 0.35 m', color='#aa6666', fontsize=7, transform=axe.get_yaxis_transform())
    axe.set_ylim(0, .5); axe.set_xlabel('mission time (s)', color='#999', fontsize=7); axe.set_ylabel('m', color='#999', fontsize=7)
    axe.legend(loc='upper left', fontsize=7, facecolor='#101418', edgecolor='#444', labelcolor='#ddd', ncol=2)

    def fig_img(fig):
        fig.canvas.draw(); return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])

    part, nparts = (int(v) for v in a.part.split('/'))
    for k, f in enumerate(frames):
        if k % nparts != part: continue
        i = int(np.argmin(np.abs(tt - f['t']))); r = T[i]; t = r['t']
        canvas = Image.new('RGB', (1920, 1080), (16, 20, 24)); dr = ImageDraw.Draw(canvas)
        # Third-person view.
        ch = Image.open(fr / 'chase' / (f['name'] + '.jpg')).convert('RGB'); dc = ImageDraw.Draw(ch)
        for X, col, lab in ((tgt, (224, 64, 251), 'target point'), (goal, (224, 64, 251), 'hover point')):
            if X is None: continue
            uv = chase_project(X, np.array(f['eye']), np.array(f['look']))
            if uv and 0 <= uv[0] < 1280 and 0 <= uv[1] < 720:
                u, v = uv; dc.ellipse([u - 9, v - 9, u + 9, v + 9], outline=col, width=2); dc.text((u + 12, v - 8), lab, fill=col, font=F(16))
        canvas.paste(ch, (0, 0))
        dr.rectangle([0, 0, 1280, 34], fill=(0, 0, 0)); dr.text((12, 6), a.title, fill=WHITE, font=F(20, True))
        dr.text((12, 690), 'third-person view (for the viewer only; the vehicle never sees this)', fill=GREY, font=F(15))
        # Nav camera with detections.
        nav = np.asarray(Image.open(fr / 'nav' / (f['name'] + '.png')).convert('RGB'))
        d = det.predict(nav); conf = np.asarray(d['confidence']); uv = np.asarray(d['uv_px'])
        R = rot(r['q']); fix = known_attitude_position(cam, R, L, d, min_inliers=6, rng=np.random.default_rng(0))
        used = np.zeros(len(conf), bool)
        if fix is not None:
            Pc = ((L - np.asarray(fix['p_body'])) @ R - cam.t_B) @ cam.R_B_C; uvp = cam.project(Pc)
            used = (conf >= .5) & (np.linalg.norm(uv - np.nan_to_num(uvp, nan=1e6), axis=1) < 6)
        nv = Image.fromarray(nav); dn = ImageDraw.Draw(nv)
        for j in np.flatnonzero(conf >= .5):
            col = GREEN if used[j] else AMBER; u, v = uv[j]
            dn.ellipse([u - 11, v - 11, u + 11, v + 11], outline=col, width=3)
        if tgt is not None:
            Pc = ((tgt[None] - np.asarray(r['p'])) @ R - cam.t_B) @ cam.R_B_C
            if Pc[0, 2] > 0:
                u, v = cam.project(Pc)[0]
                if 0 <= u < 1232 and 0 <= v < 1028: dn.line([u - 25, v, u + 25, v], fill=(224, 64, 251), width=3); dn.line([u, v - 25, u, v + 25], fill=(224, 64, 251), width=3)
        canvas.paste(nv.resize((640, 534)), (1280, 0))
        dr.rectangle([1280, 0, 1920, 30], fill=(0, 0, 0)); dr.text((1290, 6), 'navigation camera (what the vehicle sees)', fill=WHITE, font=F(16, True))
        dr.text((1290, 506), f'used in the position fix: {int(used.sum())}', fill=GREEN, font=F(15, True))
        dr.text((1530, 506), f'detected, not used: {int((conf >= .5).sum() - used.sum())}', fill=AMBER, font=F(15, True))
        # Telemetry.
        x0, y0 = 1296, 548
        phase = {'acquisition': 'acquiring', 'approach': 'flying to a view', 'inspection': 'taking science photos', 'return': 'returning HOME',
                 'goto': 'flying to the hover point', 'hover': 'HOVERING at the point'}.get(r['phase'], r['phase'])
        ncap = int((cap_t <= t + 1e-6).sum())
        rows = [(f'mission time  {t:6.0f} s {a.speed_note}', WHITE, 22, True),
                (f'activity      {phase}', CYAN, 19, False),
                (f'nav mode      {r.get("mode", "")}   (estimate from the camera + IMU)', WHITE, 17, False),
                (f'position error (true)  {r.get("pos_err") or 0:.3f} m    filter 1σ  {r.get("sig_pos") or 0:.3f} m', WHITE, 17, False),
                (f'landmarks in filter update  {r.get("n_acc") or 0}     clearance  {r["clear"]:.2f} m (keep-out 2.0 m)', WHITE, 17, False),
                (f'science photos  {ncap}' + (f'  of {len(caps)}' if t >= t_end - 1 else ''), WHITE, 17, False)]
        y = y0
        for txt, col, sz, b in rows:
            dr.text((x0, y), txt, fill=col, font=F(sz, b)); y += sz + 9
        if np.any(np.abs(cap_t - t) < 2.5):
            dr.rectangle([x0 - 6, y + 2, x0 + 300, y + 34], fill=(120, 20, 20)); dr.text((x0, y + 6), 'SCIENCE PHOTO TAKEN', fill=WHITE, font=F(18, True))
        m = (tt <= t) & (tt >= t - 900)
        l_err.set_data(tt[m], err[m]); l_sig.set_data(tt[m], sig[m]); axe.set_xlim(max(0, t - 900), max(900, t))
        canvas.paste(fig_img(fig_e).resize((620, 227)), (1290, 845))
        # Map + timeline.
        m = tt <= t
        l_true.set_data(P[m, 0], P[m, 1]); l_est.set_data(E[m, 0], E[m, 1]); p_now.set_data([r['p'][0]], [r['p'][1]])
        cm = cap_t <= t
        s_cap.set_offsets(np.array([[c['p'][0], c['p'][1]] for c, ok in zip([T[int(np.argmin(np.abs(tt - c['t'])))] for c in caps], cm) if ok]).reshape(-1, 2))
        canvas.paste(fig_img(fig_m).resize((800, 360)).crop((0, 0, 800, 360)), (0, 720))
        bx, by, bw = 820, 1040, 440
        dr.text((bx, 740), 'mission timeline', fill=GREY, font=F(15))
        dr.rectangle([bx, by - 24, bx + bw, by - 8], outline=GREY)
        dr.rectangle([bx, by - 24, bx + int(bw * min(1, t / t_end)), by - 8], fill=(40, 90, 140))
        for c in cap_t: dr.line([bx + int(bw * c / t_end), by - 30, bx + int(bw * c / t_end), by - 2], fill=(229, 57, 53) if c <= t else (90, 40, 40))
        stop = str(score['stop_reason']).replace('voluntary_estimated_HOME_return', 'HOME reached').replace('hover_done', 'hover complete')
        summary = [f'mission ended at {t_end:.0f} s: {stop}',
                   f'{score["score"]["captures"]} science photos, closest approach {score["score"]["min_clearance_m"]:.2f} m',
                   'navigation: camera landmarks + IMU + star tracker only']
        for j, s in enumerate(summary): dr.text((bx, 780 + 26 * j), s, fill=WHITE if j < 2 else GREY, font=F(16))
        canvas.save(fr / 'comp' / f'{k:06d}.jpg', quality=90)
        if (k + 1) % 100 == 0: print(f'{k + 1}/{len(frames)} composed', flush=True)
    print('done', len(frames), flush=True)


if __name__ == '__main__':
    main()
