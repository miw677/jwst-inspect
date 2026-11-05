#!/usr/bin/env python3
"""Difference maps of JWST primary segment C3 across the 2022 May micrometeoroid hit from pinned flight WSS OPD products: shape, peak position in segment coordinates, low-order content and localisation tests."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dtlib import damage_sources as ds  # noqa: E402  sha256 and UTC stamps


def knob(name, default, cast=float):
    """An environment knob with its documented default."""
    return cast(os.environ.get(name, default))


SEG_ORDER = os.environ.get("DT_C3SEG_ORDER", "A1,A2,A3,A4,A5,A6,B1,C1,B2,C2,B3,C3,B4,C4,B5,C5,B6,C6").split(",")  # HEX<seg>Z keyword order of the RESULT_PHASE header
SEGMENT = os.environ.get("DT_C3SEG_SEGMENT", "C3")
PRE = os.environ.get("DT_C3SEG_PRE", "R2022052301-NRCA3_FP1-57.fits")  # last sensing before the hit
HITS = os.environ.get("DT_C3SEG_HITS", "O2022052501-NRCA3_FP1-59.fits,R2022052701-NRCA3_FP1-0.fits").split(",")  # sensings after the hit, before any C3 correction
POSTS = os.environ.get("DT_C3SEG_POSTS", "R2022052701-NRCA3_FP1-1.fits,R2022062004-NRCA3_FP1-1.fits,R2023050804-NRCA3_FP1-1.fits").split(",")  # sensings after corrective moves
PITCH_M = knob("DT_C3SEG_PITCH_M", "0.026127267240226452")  # WSS pupil pixel pitch, from the c3_wfs_measurement summary (segment area over median segment pixels)
N_CORR = knob("DT_C3SEG_CORRECTABLE_MODES", "6", int)  # piston, tip, tilt, power, two astigmatisms (Acton 2023 p12 and p14)
N_MODES = knob("DT_C3SEG_MODES", "37", int)  # hexike basis size for the spectrum (through n=8)
NOISE_NM = knob("DT_C3SEG_NOISE_NM", "11.731495749471192")  # sensing-difference noise of the other segments, from the c3_wfs_measurement summary
EE_RADII = [float(v) for v in os.environ.get("DT_C3SEG_EE_RADII_M", "0.1,0.2,0.3,0.4,0.5,0.6").split(",")]  # encircled-energy radii about the peak
SMOOTH_PX = knob("DT_C3SEG_PEAK_SMOOTH_PX", "1.5")  # Gaussian smoothing sigma for locating the peak, in pixels
ANG_STEP = knob("DT_C3SEG_HEX_ANGLE_STEP_DEG", "0.25")  # angular step of the support-function scan that finds the hexagon edges
DPI = knob("DT_C3SEG_DPI", "160", int)


def noll_nm(count: int) -> list[tuple[int, int]]:
    """First Zernike (n, m) pairs in Noll order."""
    pairs = [(n, m) for n in range(0, 16) for m in range(-n, n + 1, 2)]

    def j(n, m):
        k = n * (n + 1) // 2 + abs(m)
        return k + 1 if (m >= 0 and n % 4 in (2, 3)) or (m <= 0 and n % 4 in (0, 1)) else k
    return sorted(pairs, key=lambda t: j(*t))[:count]


def zernike(n, m, r, t):
    """Unnormalised Zernike polynomial on polar coordinates."""
    rad = sum((-1) ** k * factorial(n - k) / (factorial(k) * factorial((n + abs(m)) // 2 - k) * factorial((n - abs(m)) // 2 - k)) * r ** (n - 2 * k) for k in range((n - abs(m)) // 2 + 1))
    return rad if m == 0 else rad * (np.cos(m * t) if m > 0 else np.sin(-m * t))


def basis(x, y, rcirc, count):
    """Unit-RMS orthonormal hexike columns over the given pixels, Gram-Schmidt of Noll Zernikes about the hexagon centre."""
    r, t = np.hypot(x, y) / rcirc, np.arctan2(y, x)
    q, rr = np.linalg.qr(np.array([zernike(n, m, r, t) for n, m in noll_nm(count)]).T)
    # sign of each column follows its Zernike so coefficients read with the usual sense
    return q * np.sign(np.diag(rr)) * np.sqrt(len(x))


def fit(values, b):
    c, *_ = np.linalg.lstsq(b, values, rcond=None)
    return c, values - b @ c


def hexagon(x, y):
    """Regular-hexagon frame of a pixel set from its support function: edge normals, apothems and the centre from opposite-edge midpoints."""
    phis = np.deg2rad(np.arange(0.0, 60.0, ANG_STEP))
    supp = lambda p: np.max(x * np.cos(p) + y * np.sin(p)) + 0.5  # noqa: E731  half a pixel to the pixel edge
    score = [sum(supp(p + k * np.pi / 3) for k in range(6)) for p in phis]
    phi0 = phis[int(np.argmin(score))]
    normals = phi0 + np.arange(6) * np.pi / 3
    apo = np.array([supp(p) for p in normals])
    # centre offset that equalises opposite apothems
    cx = sum((apo[k] - apo[k + 3]) / 2 * np.cos(normals[k]) for k in range(3)) * 2 / 3
    cy = sum((apo[k] - apo[k + 3]) / 2 * np.sin(normals[k]) for k in range(3)) * 2 / 3
    apo_c = np.array([supp(p) - (cx * np.cos(p) + cy * np.sin(p)) for p in normals])
    return {"phi0_deg": float(np.rad2deg(phi0)), "normals": normals, "apothem_px": apo_c, "centre_px": (float(cx), float(cy))}


def smooth(img, sel, sigma):
    """Normalised Gaussian smoothing restricted to the segment pixels."""
    from scipy.ndimage import gaussian_filter
    num = gaussian_filter(np.where(sel, img, 0.0), sigma)
    den = gaussian_filter(sel.astype(float), sigma)
    return np.where(sel, num / np.maximum(den, 1e-9), np.nan)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--opd-dir", type=Path, required=True, help="directory of pinned WSS OPD FITS products")
    ap.add_argument("--manifest", type=Path, required=True, help="manifest.csv of the attempt that pinned them (url, sha256, retrieved_at_utc)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.io import fits

    t0 = time.perf_counter()
    out = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(args.manifest).set_index("id")
    files = [PRE, *HITS, *POSTS]
    print(f"[c3 seg] out={out} segment={SEGMENT} pre={PRE} hits={HITS} posts={POSTS} pitch_m={PITCH_M} corr_modes={N_CORR} modes={N_MODES}", flush=True)
    label = SEG_ORDER.index(SEGMENT) + 1
    maps, inputs = {}, []
    for f in files:
        p = args.opd_dir / f
        sha = ds.sha256_file(p)
        if sha != man.loc[f, "sha256"]:
            raise RuntimeError(f"{f}: sha256 {sha} does not match the pinned {man.loc[f, 'sha256']}")
        with fits.open(p) as h:
            ph = h["RESULT_PHASE"]
            maps[f] = {"opd_nm": ph.data.astype(float) * 1e3, "mask": h["PUPIL_MASK"].data.astype(int), "date_obs": f"{h[0].header['DATE-OBS']}T{h[0].header['TIME-OBS']}",
                       "hdr": {k: ph.header[k] * 1e3 for k in ph.header if k.startswith(f"HEX{SEGMENT}Z")}, "op_type": h[0].header.get("OP_TYPE"), "units": ph.header.get("XCONTENT")}
        inputs.append({"file": f, "url": man.loc[f, "url"], "sha256": sha, "retrieved_at_utc": man.loc[f, "retrieved_at_utc"], "date_obs": maps[f]["date_obs"], "op_type": maps[f]["op_type"]})
        print(f"[c3 seg] loaded {f} date_obs={maps[f]['date_obs']} op_type={maps[f]['op_type']} sha256={sha[:12]} units={maps[f]['units']!r}", flush=True)
    pd.DataFrame(inputs).to_csv(out / "inputs.csv", index=False)
    mask = maps[PRE]["mask"]
    for f in files:
        if not np.array_equal(maps[f]["mask"], mask):
            raise RuntimeError(f"{f}: PUPIL_MASK differs from {PRE}")
    sel = mask == label
    yy, xx = np.nonzero(sel)
    pupil_c = np.argwhere(mask > 0).mean(0)[::-1]
    hx = hexagon(xx.astype(float), yy.astype(float))
    cxp, cyp = hx["centre_px"]
    x, y = xx - cxp, yy - cyp
    apo = float(np.median(hx["apothem_px"]))
    rcirc = apo * 2 / np.sqrt(3)
    full_hex = int(round(6 * apo**2 / np.sqrt(3)))
    radial = np.array([cxp, cyp]) - pupil_c
    radial_u = radial / np.linalg.norm(radial)
    print(f"[c3 seg] {SEGMENT} label={label} pixels={sel.sum()} full-hexagon pixels={full_hex} centre_px=({cxp:.2f},{cyp:.2f}) apothem_px={hx['apothem_px'].round(2).tolist()} "
          f"flat-to-flat={2 * apo * PITCH_M:.3f} m edge-normal phi0={hx['phi0_deg']:.2f} deg pupil-centre distance={np.linalg.norm(radial) * PITCH_M:.3f} m", flush=True)
    B = basis(x, y, rcirc, N_MODES)
    nm = noll_nm(N_MODES)

    def frame(px, py):
        """Peak position in segment coordinates: offset, radius fraction, edge distances, and radial/tangential components relative to the primary-mirror centre."""
        dx, dy = px - cxp, py - cyp
        dist_edges = [float(hx["apothem_px"][k] - (dx * np.cos(n) + dy * np.sin(n))) for k, n in enumerate(hx["normals"])]
        k = int(np.argmin(dist_edges))
        edge_n = np.array([np.cos(hx["normals"][k]), np.sin(hx["normals"][k])])
        verts = [np.array([np.cos(n + np.pi / 6), np.sin(n + np.pi / 6)]) * rcirc for n in hx["normals"]]
        dv = [float(np.hypot(dx - v[0], dy - v[1])) for v in verts]
        return {"dx_m": dx * PITCH_M, "dy_m": dy * PITCH_M, "r_m": float(np.hypot(dx, dy)) * PITCH_M, "r_over_apothem": float(np.hypot(dx, dy)) / apo,
                "radial_m": float(dx * radial_u[0] + dy * radial_u[1]) * PITCH_M, "tangential_m": float(-dx * radial_u[1] + dy * radial_u[0]) * PITCH_M,
                "nearest_edge": k, "nearest_edge_dist_m": dist_edges[k] * PITCH_M, "edge_dists_m": [d * PITCH_M for d in dist_edges],
                "nearest_edge_normal_dot_radial": float(edge_n @ radial_u), "nearest_vertex_dist_m": min(dv) * PITCH_M}

    rows, diffs = [], {}
    if len(HITS) < 2:
        raise RuntimeError("DT_C3SEG_HITS needs two post-hit sensings for the repeatability check")
    pairs = [(h, PRE, "hit-pre") for h in HITS] + [(p, PRE, "post-pre") for p in POSTS] + [(p, HITS[0], "post-hit") for p in POSTS] + [(HITS[1], HITS[0], "hit-hit")]
    for b_f, a_f, kind in pairs:
        d = (maps[b_f]["opd_nm"] - maps[a_f]["opd_nm"])[sel]
        c, res_all = fit(d, B)
        _, res_c = fit(d, B[:, :N_CORR])
        _, res_p = fit(d, B[:, :1])
        img = np.full(mask.shape, np.nan)
        img[sel] = res_c
        sm = smooth(np.nan_to_num(img), sel, SMOOTH_PX)
        pk = np.unravel_index(np.nanargmax(np.abs(sm)), sm.shape)
        pos = frame(pk[1], pk[0])
        r_pk = np.hypot(xx - pk[1], yy - pk[0]) * PITCH_M
        ee = {f"ee_{r:.2f}m": float(np.sum(res_c[r_pk <= r] ** 2) / np.sum(res_c**2)) for r in EE_RADII}
        af = {f"area_{r:.2f}m": float(np.mean(r_pk <= r)) for r in EE_RADII}
        by_m, by_n = {}, {}
        for (n, m), cj in zip(nm, c, strict=True):
            if n == 0:
                continue
            by_m[abs(m)] = by_m.get(abs(m), 0.0) + cj**2
            by_n[n] = by_n.get(n, 0.0) + cj**2
        tot = float(np.mean(res_p**2))
        row = {"pair": f"{b_f}|{a_f}", "kind": kind, "b_date": maps[b_f]["date_obs"], "a_date": maps[a_f]["date_obs"],
               "rms_piston_removed_nm": float(np.sqrt(tot)), "rms_corr_removed_nm": float(np.sqrt(np.mean(res_c**2))), "rms_after_basis_nm": float(np.sqrt(np.mean(res_all**2))),
               "frac_var_in_correctable": 1 - float(np.mean(res_c**2)) / tot, "frac_var_in_basis": 1 - float(np.mean(res_all**2)) / tot,
               "peak_px_x": int(pk[1]), "peak_px_y": int(pk[0]), "peak_smoothed_nm": float(sm[pk]), "peak_raw_nm": float(img[pk]),
               **{k: v for k, v in pos.items() if k != "edge_dists_m"}, **ee, **af,
               **{f"var_m{m}_nm2": v for m, v in sorted(by_m.items())}, **{f"var_n{n}_nm2": v for n, v in sorted(by_n.items())}}
        rows.append(row)
        diffs[kind + ":" + b_f] = {"d": d, "res_c": res_c, "res_all": res_all, "c": c, "sm": sm, "pk": pk, "pos": pos}
        print(f"[c3 seg] {kind} {b_f} - {a_f}: piston-removed {row['rms_piston_removed_nm']:.1f} nm, after {N_CORR} modes {row['rms_corr_removed_nm']:.1f} nm, after {N_MODES} {row['rms_after_basis_nm']:.1f} nm; "
              f"peak ({pk[1]},{pk[0]}) {row['peak_smoothed_nm']:.0f} nm smoothed at r={pos['r_m']:.3f} m ({pos['r_over_apothem']:.2f} apothem), radial {pos['radial_m']:+.3f} m tangential {pos['tangential_m']:+.3f} m, "
              f"nearest edge {pos['nearest_edge']} at {pos['nearest_edge_dist_m']:.3f} m; EE(0.3 m)={ee['ee_0.30m']:.2f} vs area {af['area_0.30m']:.2f}", flush=True)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "difference_summary.csv", index=False)
    coef = pd.DataFrame({"noll_j": np.arange(1, N_MODES + 1), "n": [p[0] for p in nm], "m": [p[1] for p in nm],
                         **{k: v["c"] for k, v in diffs.items()}})
    coef.to_csv(out / "hexike_coefficients_nm.csv", index=False)

    # persistence of the uncorrectable part: correlation of each post-pre residual with the hit-pre residual
    ref = diffs["hit-pre:" + HITS[0]]["res_c"]
    corr = [{"pair": k, "corr_with_hit_resid": float(np.corrcoef(ref, v["res_c"])[0, 1]),
             "proj_gain": float(ref @ v["res_c"] / (ref @ ref))} for k, v in diffs.items() if k.split(":")[0] in ("hit-pre", "post-pre")]
    pd.DataFrame(corr).to_csv(out / "residual_persistence.csv", index=False)
    for r in corr:
        print(f"[c3 seg] residual persistence {r['pair']}: correlation {r['corr_with_hit_resid']:.3f}, gain {r['proj_gain']:.3f}", flush=True)

    # pixels inside the fitted hexagon that the WSS does not report (strut shadow and edge losses)
    gy, gx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    inside = np.all([(gx - cxp) * np.cos(n) + (gy - cyp) * np.sin(n) <= a - 0.5 for n, a in zip(hx["normals"], hx["apothem_px"], strict=True)], axis=0)
    hidden = inside & ~sel
    hy, hxp = np.nonzero(hidden)
    print(f"[c3 seg] unreported pixels inside the {SEGMENT} hexagon: {hidden.sum()} ({hidden.sum() / inside.sum():.3f} of the hexagon)", flush=True)

    # Gaussian bump on top of the correctable modes; its centre may fall on unreported pixels
    from scipy.optimize import least_squares
    S0 = (1.0, 2.0, 4.0, 8.0, 16.0)  # starting widths in pixels
    dimples = []
    for key, v in diffs.items():
        if key.split(":")[0] not in ("hit-pre", "post-pre"):
            continue
        dk = v["d"]

        def model(p, dk=dk):
            g = p[0] * np.exp(-((xx - p[1]) ** 2 + (yy - p[2]) ** 2) / (2 * p[3] ** 2))
            return fit(dk - g, B[:, :N_CORR])[1]
        sols = [least_squares(model, [v["sm"][v["pk"]], v["pk"][1], v["pk"][0], s0], bounds=([-np.inf, xx.min(), yy.min(), 0.5], [np.inf, xx.max(), yy.max(), 4 * apo])) for s0 in S0]
        sol = min(sols, key=lambda s: s.cost)
        amp, x0, y0, sg = sol.x
        g_all = amp * np.exp(-((gx - x0) ** 2 + (gy - y0) ** 2) / (2 * sg**2))
        dmin_hidden = float(np.min(np.hypot(hxp - x0, hy - y0))) * PITCH_M
        row = {"pair": key, "amp_nm": float(amp), "x_px": float(x0), "y_px": float(y0), "sigma_m": float(sg * PITCH_M), "fwhm_m": float(2.3548 * sg * PITCH_M),
               "rms_after_corr_nm": float(np.sqrt(np.mean(v["res_c"] ** 2))), "rms_after_corr_plus_bump_nm": float(np.sqrt(np.mean(model(sol.x) ** 2))),
               "centre_reported": bool(sel[int(round(y0)), int(round(x0))]), "centre_to_unreported_m": dmin_hidden,
               "bump_volume_frac_unreported": float(g_all[hidden].sum() / g_all[inside].sum()), "costs_by_start": [float(s.cost) for s in sols],
               **{f"pos_{k}": val for k, val in frame(x0, y0).items() if k != "edge_dists_m"}}
        dimples.append(row)
        print(f"[c3 seg] bump fit {key}: amp {amp:.0f} nm sigma {row['sigma_m']:.3f} m (FWHM {row['fwhm_m']:.3f} m) centre r={row['pos_r_m']:.3f} m radial {row['pos_radial_m']:+.3f} tangential {row['pos_tangential_m']:+.3f}, "
              f"centre reported={row['centre_reported']} {dmin_hidden:.3f} m from unreported pixels, {row['bump_volume_frac_unreported']:.2f} of the bump unreported; "
              f"rms after {N_CORR} modes {row['rms_after_corr_nm']:.1f} -> with bump {row['rms_after_corr_plus_bump_nm']:.1f} nm (noise {NOISE_NM:.1f})", flush=True)
    pd.DataFrame(dimples).to_csv(out / "bump_fits.csv", index=False)
    dimple = dimples[1] if len(dimples) > 1 else dimples[0]

    # directional power of the high-order residual: hexagonal (rib-aligned) directions against the rest
    hi = np.zeros(mask.shape)
    hi[sel] = diffs["hit-pre:" + HITS[0]]["res_all"]
    F = np.abs(np.fft.fftshift(np.fft.fft2(hi))) ** 2
    ky, kx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(mask.shape[0])), np.fft.fftshift(np.fft.fftfreq(mask.shape[1])), indexing="ij")
    kr, ka = np.hypot(kx, ky), np.mod(np.rad2deg(np.arctan2(ky, kx)), 180.0)
    band = (kr > 1.0 / (2 * apo)) & (kr < 0.5)
    rel = np.mod(ka - hx["phi0_deg"], 60.0)
    on = band & ((rel < 7.5) | (rel > 52.5))
    off = band & (rel > 22.5) & (rel < 37.5)
    dirpow = {"edge_normal_power_per_bin": float(F[on].mean()), "mid_direction_power_per_bin": float(F[off].mean()), "ratio": float(F[on].mean() / F[off].mean())}
    hi_pre = np.zeros(mask.shape)
    others = [lab for lab in range(1, len(SEG_ORDER) + 1) if lab != label]
    print(f"[c3 seg] high-order residual directional power edge-normal/mid ratio {dirpow['ratio']:.2f}", flush=True)
    # same statistic for the same-epoch differences of the other segments, as the noise reference
    ref_ratios = []
    for lab in others:
        s2 = mask == lab
        y2, x2 = np.nonzero(s2)
        h2 = hexagon(x2.astype(float), y2.astype(float))
        b2 = basis(x2 - h2["centre_px"][0], y2 - h2["centre_px"][1], np.median(h2["apothem_px"]) * 2 / np.sqrt(3), N_MODES)
        _, r2 = fit((maps[HITS[0]]["opd_nm"] - maps[PRE]["opd_nm"])[s2], b2)
        hi_pre[:] = 0
        hi_pre[s2] = r2
        F2 = np.abs(np.fft.fftshift(np.fft.fft2(hi_pre))) ** 2
        rel2 = np.mod(ka - h2["phi0_deg"], 60.0)
        ref_ratios.append(float(F2[band & ((rel2 < 7.5) | (rel2 > 52.5))].mean() / F2[band & (rel2 > 22.5) & (rel2 < 37.5)].mean()))
    dirpow["other_segments_ratio_median"] = float(np.median(ref_ratios))
    dirpow["other_segments_ratio_range"] = [float(min(ref_ratios)), float(max(ref_ratios))]
    print(f"[c3 seg] other segments' ratio median {dirpow['other_segments_ratio_median']:.2f} range {dirpow['other_segments_ratio_range']}", flush=True)

    # figures
    def seg_img(vals):
        img = np.full(mask.shape, np.nan)
        img[sel] = vals
        return img[yy.min() - 2:yy.max() + 3, xx.min() - 2:xx.max() + 3]
    ext = [(xx.min() - 2 - cxp - 0.5) * PITCH_M, (xx.max() + 2 - cxp + 0.5) * PITCH_M, (yy.min() - 2 - cyp - 0.5) * PITCH_M, (yy.max() + 2 - cyp + 0.5) * PITCH_M]
    hexv = np.array([[np.cos(n + np.pi / 6), np.sin(n + np.pi / 6)] for n in hx["normals"]] + [[np.cos(hx["normals"][0] + np.pi / 6), np.sin(hx["normals"][0] + np.pi / 6)]]) * rcirc * PITCH_M

    def deco(ax, pos=None):
        ax.plot(hexv[:, 0], hexv[:, 1], "k-", lw=0.8)
        ax.plot(0, 0, "k+", ms=8)
        ax.annotate("", xy=(radial_u[0] * -0.35, radial_u[1] * -0.35), xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": "0.3"})
        if pos is not None:
            ax.plot(pos["dx_m"], pos["dy_m"], "o", mfc="none", mec="m", ms=10, mew=1.5)
        ax.set_xlabel("segment x (m, pupil-array columns)")
        ax.set_ylabel("segment y (m, pupil-array rows)")
        ax.set_aspect("equal")

    panels = [("hit-pre:" + HITS[0], "d", "hit - pre, piston removed"), ("hit-pre:" + HITS[0], "res_c", f"hit - pre, {N_CORR} correctable modes removed"),
              ("hit-pre:" + HITS[0], "res_all", f"hit - pre, {N_MODES} modes removed"), ("hit-pre:" + HITS[1], "res_c", f"second post-hit sensing - pre, {N_CORR} modes removed"),
              ("post-pre:" + POSTS[0], "res_c", f"after first correction - pre, {N_CORR} modes removed"), ("post-pre:" + POSTS[-1], "res_c", f"{maps[POSTS[-1]]['date_obs'][:10]} - pre, {N_CORR} modes removed")]
    fig, axs = plt.subplots(2, 3, figsize=(15, 9.5))
    fig_meta = []
    for ax, (key, fld, title) in zip(axs.flat, panels, strict=True):
        v = diffs[key][fld] - (diffs[key][fld].mean() if fld == "d" else 0.0)
        lim = float(np.nanpercentile(np.abs(v), 99))
        im = ax.imshow(seg_img(v), origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
        deco(ax, diffs[key]["pos"] if fld == "res_c" else None)
        ax.set_title(f"{title}\nrms {np.sqrt(np.mean(v**2)):.1f} nm", fontsize=9)
        plt.colorbar(im, ax=ax, label="OPD difference (nm)", shrink=0.8)
        fig_meta.append({"panel": title, "pair": key, "field": fld, "rms_nm": float(np.sqrt(np.mean(v**2))), "colour_limit_nm": lim})
    fig.suptitle(f"JWST {SEGMENT} flight WSS OPD differences across the 2022 May hit (black hexagon: fitted segment edge; +: centre; arrow: toward primary-mirror centre; magenta: smoothed peak)", fontsize=10)
    fig.tight_layout()
    p1 = out / "figures/c3_difference_maps.png"
    fig.savefig(p1, dpi=DPI)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    j = np.arange(1, N_MODES + 1)
    for key, lab in [("hit-pre:" + HITS[0], "hit - pre"), ("hit-pre:" + HITS[1], "second hit sensing - pre"), ("post-pre:" + POSTS[0], "first correction - pre"), ("post-pre:" + POSTS[-1], "latest - pre")]:
        axs[0].plot(j[1:], diffs[key]["c"][1:], "o-", ms=3, label=lab)
    axs[0].axvspan(1.5, N_CORR + 0.5, color="0.9")
    axs[0].axhline(0, color="k", lw=0.5)
    axs[0].set_xlabel("Noll index j (shaded: correctable)")
    axs[0].set_ylabel("hexike coefficient (nm rms)")
    axs[0].legend(fontsize=7)
    r0 = summ[summ.pair == f"{HITS[1]}|{PRE}"].iloc[0]
    ms_ = sorted(int(k[5:-4]) for k in summ.columns if k.startswith("var_m") and np.isfinite(r0[k]))
    axs[1].bar(ms_, [np.sqrt(r0[f"var_m{m}_nm2"]) for m in ms_])
    axs[1].set_xlabel("azimuthal order |m| (excluding piston)")
    axs[1].set_ylabel("rms in second hit sensing - pre (nm)")
    axs[2].plot(EE_RADII, [r0[f"ee_{r:.2f}m"] for r in EE_RADII], "o-", label="residual energy within r of peak")
    axs[2].plot(EE_RADII, [r0[f"area_{r:.2f}m"] for r in EE_RADII], "s--", label="segment area within r of peak")
    axs[2].set_xlabel("radius about smoothed peak (m)")
    axs[2].set_ylabel("fraction")
    axs[2].legend(fontsize=8)
    axs[2].set_title(f"second hit sensing - pre after {N_CORR} modes; bump fit sigma {dimple['sigma_m']:.2f} m", fontsize=9)
    fig.tight_layout()
    p2 = out / "figures/c3_difference_spectrum.png"
    fig.savefig(p2, dpi=DPI)
    plt.close(fig)

    summary = {"segment": SEGMENT, "label": label, "pixels": int(sel.sum()), "full_hexagon_pixels": full_hex, "pitch_m": PITCH_M,
               "hexagon": {"centre_px": hx["centre_px"], "edge_normal_phi0_deg": hx["phi0_deg"], "apothem_px": hx["apothem_px"].tolist(), "flat_to_flat_m": 2 * apo * PITCH_M,
                           "pupil_centre_px": pupil_c.tolist(), "segment_centre_distance_m": float(np.linalg.norm(radial) * PITCH_M), "radial_unit": radial_u.tolist()},
               "noise_nm": NOISE_NM, "bump_fit_second_hit": dimple, "bump_fits": dimples, "unreported_hexagon_pixels": int(hidden.sum()), "directional_power": dirpow, "header_hex_coeffs_nm": {f: maps[f]["hdr"] for f in files},
               "inputs": inputs, "elapsed_s": time.perf_counter() - t0}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    for p, meta in [(p1, fig_meta), (p2, {"rows": "difference_summary.csv second-hit row", "coefficients": "hexike_coefficients_nm.csv", "dimple": dimple})]:
        side = {"figure": p.name, "sha256": ds.sha256_file(p), "generated_utc": ds.utc_now(), "tool": "digital_twin/tools/c3_segment_change.py", "inputs": inputs,
                "segment": SEGMENT, "pitch_m": PITCH_M, "correctable_modes": N_CORR, "basis_modes": N_MODES, "panels": meta,
                "orientation": "pupil-array columns and rows of the WSS PUPIL_MASK; the sky or V2/V3 sense of these axes is not established here"}
        p.with_suffix(".sidecar.json").write_text(json.dumps(side, indent=1, default=float))
        print(f"[c3 seg] wrote {p} sha256={side['sha256'][:12]} and its sidecar", flush=True)
    print(f"[c3 seg] done in {time.perf_counter() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
