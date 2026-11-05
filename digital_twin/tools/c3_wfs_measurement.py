#!/usr/bin/env python3
"""Model how JWST wavefront sensing reports the CP1b C3 crater (flight WSS pupil sampling, removal of the segment modes the actuators correct, segment RMS), check the model on the flight C3 OPDs, and evaluate the analytic beryllium penetration and depth/diameter gate."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from datetime import UTC, datetime
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dtlib import damage_sources as ds  # noqa: E402  fetch, page text and fact matching
from dtlib import sph_crater as sc  # noqa: E402  surface maps and the CP1b segment wavefront
import crater_shape_check as csc  # noqa: E402  Table V reading and equation (1)


def knob(name, default, cast=float):
    """An environment knob with its documented default."""
    return cast(os.environ.get(name, default))


STPSF_COMMIT = os.environ.get("DT_C3WFS_STPSF_COMMIT", "b64e5f5d4136bff0f2d866eeae59e58231db38e9")  # last commit touching stpsf/mast_wss.py when this tool was written
OPD_START = os.environ.get("DT_C3WFS_OPD_START", "2022-05-15")  # flight WSS OPD window around the 2022 May C3 hit
OPD_END = os.environ.get("DT_C3WFS_OPD_END", "2022-07-31")
N_MODES = knob("DT_C3WFS_CORRECTABLE_MODES", "6", int)  # piston, tip, tilt, power, two astigmatisms (Acton 2023 p12 and p14)
N_OFFSETS = knob("DT_C3WFS_SUBPIXEL_OFFSETS", "9", int)  # crater positions per axis across one WSS pixel
NOISE_K = knob("DT_C3WFS_FOOTPRINT_SIGMA", "3")  # footprint threshold in units of the sensing-difference noise of the other segments
OUTER_FRAC = knob("DT_C3WFS_OUTER_RADIUS_FRAC", "0.9")  # outer surface ring out to this fraction of the SPH domain radius
OUTER_DR_FACTOR = knob("DT_C3WFS_OUTER_DR_FACTOR", "4")  # outer annulus width in fine spacings
REPRO_TOL = knob("DT_C3WFS_REPRO_TOL", "1e-3")  # relative tolerance on reproducing the CP1b segment WFE from the rebuilt map
EJECTA_FRAC = knob("DT_SPH_EJECTA_SPEED_FRAC", "0.02")  # the CP1b ejecta rule
DIAG_MODES = [int(v) for v in os.environ.get("DT_C3WFS_DIAG_MODES", "11,22,37").split(",")]  # basis sizes for decomposing the flight hit (through spherical, n=6, n=8)
PITCH_M = os.environ.get("DT_C3WFS_PITCH_M")  # WSS pupil pixel pitch; default derived from the flight mask and the segment area
SEG_LABEL = os.environ.get("DT_C3WFS_C3_LABEL")  # PUPIL_MASK label of C3; default is the segment with the largest change over the hit

REFS = [
    {"id": "acton_2023", "url": "https://ntrs.nasa.gov/api/citations/20230011349/downloads/20_Acton_121800U-2.pdf", "kind": "pdf",
     "citation": "Acton, D. S. et al. (2022), Wavefront sensing and controls for the James Webb Space Telescope: commissioning results, Proc. SPIE 12180, 121800U, NTRS 20230011349"},
    {"id": "acton_2018", "url": "https://www.spacefoundation.org/wp-content/uploads/2019/07/Acton-Scott_WAVEFRONT-SENSING-AND-CONTROL-FOR-THE-JAMES-WEBB-SPACE-TELESCOPE.pdf", "kind": "pdf",
     "citation": "Acton, D. S., Dean, B., Feinberg, L., Perrin, M., Lajoie, C., Lallo, M. (2018), Wavefront sensing and control for the James Webb Space Telescope, 34th Space Symposium"},
    {"id": "mcelwain_2023", "url": "https://arxiv.org/pdf/2301.01779", "kind": "pdf",
     "citation": "McElwain, M. W., Feinberg, L. D., Perrin, M. D. et al. (2023), The JWST Mission: Optical Telescope Element Design, Development, and Performance, PASP 135, 058001, arXiv 2301.01779"},
    {"id": "lajoie_2023", "url": "https://arxiv.org/pdf/2307.11179", "kind": "pdf",
     "citation": "Lajoie, C.-P. et al. (2023), A Year of Wavefront Sensing with JWST in Flight, arXiv 2307.11179"},
    {"id": "rigby_2023", "url": "https://arxiv.org/pdf/2207.05632", "kind": "pdf",
     "citation": "Rigby, J. et al. (2023), The Science Performance of JWST as Characterized in Commissioning, PASP 135, 048001, arXiv 2207.05632"},
    {"id": "menzel_2023", "url": "https://ntrs.nasa.gov/api/citations/20230009106/downloads/Design%20of%20JWST%20Final%20in%20Publication.pdf", "kind": "pdf",
     "citation": "Menzel, M. et al. (2023), The Design, Verification, and Performance of the James Webb Space Telescope, PASP 135, 058002, NTRS 20230009106"},
    {"id": "stpsf_mast_wss", "url": f"https://raw.githubusercontent.com/spacetelescope/stpsf/{STPSF_COMMIT}/stpsf/mast_wss.py", "kind": "py",
     "citation": f"STScI stpsf, stpsf/mast_wss.py at commit {STPSF_COMMIT}"},
    {"id": "nasa_tn_be_1965", "url": "https://ntrs.nasa.gov/api/citations/19650024237/downloads/19650024237.pdf", "kind": "pdf",
     "citation": "Hypervelocity impact damage characteristics in beryllium and graphite plates and tubes, NASA Lewis Research Center (1965), NTRS 19650024237"},
]
QUOTES = {
    "rigby_2023": [("c3_wfe", r"The impact raised the wave front error of segment C3 from (\d+) to (\d+) nm rms\. Mirror commanding to adjust segment position and curvature reduced this error to (\d+) nm rms")],
    "mcelwain_2023": [
        ("all_dof", r"the global WFE worsened by (\d+) nm RMS, after compensation by applying segment corrections in all degrees of freedom"),
        ("roc_partial", r"micrometeoroids are being partially corrected as part of our routine maintenance corrections using, in particular, radius of curvature actuators"),
        ("sensitive_area", r"preliminary models suggest this was a higher than average energy impact on a sensitive area of C3"),
        ("opd_averaging", r"not all micrometeoroid impacts have resulted in measurable changes in WFE since some show up only on pupil images or when averaging large numbers of optical path difference \(OPD\) maps"),
    ],
    "acton_2023": [
        ("hexapod", r"Because of the radial symmetry of the primary mirror, the two translational modes are degenerate with clocking\. As such, we do not use tangential translation for wavefront control"),
        ("roc_actuator", r"Each primary mirror segment also has a 7 ?th actuator for controlling the radius of curvature of that segment"),
        ("power_astig_moves", r"All corrective moves are based on the power and astigmatism terms within the individual segments"),
        ("astig_power_correction", r"Small PM segment clocking and radial translations were also applied to correct astigmatism, and small ROC corrections to correct power"),
        ("pr_band", r"PR is performed using a 1% filter centered at ([\d.]+) microns"),
    ],
    "acton_2018": [
        ("roc_astig", r"Segment-level power is corrected by adjusting the Radius of Curvature \(ROC\) actuators on the segments\. Residual segment-level astigmatism is corrected again by a clocking adjustment, and finally by translating the segments radially"),
        ("coma_left", r"having corrected all but segment-level coma and spherical aberration"),
    ],
    "lajoie_2023": [("roc_mmd", r"the radius-of-curvature actuator on each segment can be used on occasion to mitigate the small cumulative effects of micrometeoroid impacts")],
    "menzel_2023": [("hexapod_roc", r"The hexapods enable a 6 degree of freedom rigid-body position of the segments\. The PMSAs also use a seventh actuator for the radius of curvature adjustment")],
    "stpsf_mast_wss": [
        ("native_grid", r"Rescale from the input size, probably (\d+)x(\d+), up to 1024x1024"),
        ("microns", r"WSS output files are in units of microns, though this is not given in the headers"),
    ],
}


def utc_from_mast(stamp: str) -> str:
    """ISO UTC time of a MAST '/Date(ms)/' stamp."""
    ms = int(re.search(r"\d+", stamp).group(0))
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def hexike_basis(sel: np.ndarray, count: int) -> np.ndarray:
    """Segment basis of unit-RMS orthonormal columns over the segment's pixels, Gram-Schmidt of the first Noll Zernikes."""
    yy, xx = np.nonzero(sel)
    x, y = xx - xx.mean(), yy - yy.mean()
    r, t = np.hypot(x, y) / np.hypot(x, y).max(), np.arctan2(y, x)
    q, _ = np.linalg.qr(np.array([zernike(n, m, r, t) for n, m in noll_nm(count)]).T)
    return q * np.sqrt(len(x))


def residual_rms(values: np.ndarray, basis: np.ndarray) -> float:
    """RMS over the segment pixels after a least-squares removal of the basis."""
    c, *_ = np.linalg.lstsq(basis, values, rcond=None)
    return float(np.sqrt(np.mean((values - basis @ c) ** 2)))


def opd_series(out: Path, cache: pd.DataFrame | None, lookup: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """Query MAST for the flight WSS OPDs in the window, fetch each, and return the C3 rows plus the arrays of the hit."""
    from astropy.io import fits
    from astropy.time import Time
    from astroquery.mast import Mast
    params = {"columns": "*", "filters": [{"paramName": "ap_type", "values": ["OPD"]}, {"paramName": "date_obs_mjd", "values": [{"min": Time(OPD_START).mjd, "max": Time(OPD_END).mjd}]}]}
    print(f"[c3 wfs] MAST query Mast.Jwst.Filtered.Wss ap_type=OPD {OPD_START}..{OPD_END} at {ds.utc_now()}", flush=True)
    q = Mast.service_request("Mast.Jwst.Filtered.Wss", params).to_pandas()
    q["date_obs_utc"] = q.date_obs.map(utc_from_mast)
    q = q.sort_values(["date_obs_mjd", "fileName"]).reset_index(drop=True)
    q.to_csv(out / "mast_wss_query.csv", index=False)
    print(f"[c3 wfs] MAST returned {len(q)} OPDs", flush=True)
    rows, maps = [], {}
    for _, row in q.iterrows():
        url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/{row.fileName}"
        rows.append({"id": row.fileName, "citation": "JWST WSS OPD product, MAST", **ds.fetch_or_reuse(url, out / "raw/opd" / row.fileName, cache)})
        with fits.open(out / "raw/opd" / row.fileName) as h:
            maps[row.fileName] = {"opd": h["RESULT_PHASE"].data.astype(float), "lo": h["LO_PHASE"].data.astype(float), "mask": h["PUPIL_MASK"].data.astype(int),
                                  "naxis": (h["RESULT_PHASE"].header["NAXIS1"], h["RESULT_PHASE"].header["NAXIS2"]), "xcontent": h["RESULT_PHASE"].header.get("XCONTENT", ""),
                                  "rms_wfe_um": h["RESULT_PHASE"].header.get("RMS_WFE"), "op_type": h[0].header.get("OP_TYPE")}
    q["activity"] = q.obs_id.str[-5:]
    # stpsf maps a rare 04xxx activity onto its 03xxx counterpart
    q["move"] = [lookup.get(a, lookup.get("03" + a[2:], "UNKNOWN") if a.startswith("04") else "UNKNOWN") for a in q.activity]
    return q, maps, rows


def build_hmap(run_dir: Path, s: pd.Series) -> dict:
    """Rebuild the CP1b surface height map of a run from its first and last full dumps, and the outer ring of the original surface layer."""
    first, last = dump_pair(sorted(run_dir.glob("impact.0*.full.*.npz")))
    print(f"[c3 wfs] rebuilding map from {first.name} and {last.name} ({ds.sha256_file(last)[:12]})", flush=True)
    d0, d1 = np.load(first), np.load(last)
    x0, x1, v1, mat = d0["x"], d1["x"], d1["v"], d1["material_type"]
    if not np.array_equal(d0["material_type"], mat):
        raise RuntimeError("particle order changed between dumps")
    extent, cell = min(6.0 * s.diameter, s.r_fine), s.dx
    mask0 = np.isin(d0["material_type"], [0])
    mask = sc.surface_mask(x1, v1, mat, [0], 0.0, EJECTA_FRAC * s.speed)
    hmap = sc.surface_map(x1[:, 0], x1[:, 1], x1[:, 2], mask, extent, cell) - sc.surface_map(x0[:, 0], x0[:, 1], x0[:, 2], mask0, extent, cell)
    # outside the uniform-spacing region the original top layer is followed as particles, binned in annuli
    spacing0 = d0["sml"] / s.sml_factor
    r0 = np.hypot(x0[:, 0], x0[:, 1])
    dr = OUTER_DR_FACTOR * s.dx
    edges = np.arange(s.r_fine, OUTER_FRAC * s.radius + dr, dr)
    dz = x1[:, 2] - x0[:, 2]
    prof = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        ring = mask0 & (r0 >= lo) & (r0 < hi)
        # the original surface layer of the annulus: within half its own particle spacing of its highest particle
        sel = ring & mask & (x0[:, 2] > x0[ring, 2].max() - 0.5 * np.median(spacing0[ring])) if ring.any() else ring
        prof.append({"r_lo_m": lo, "r_hi_m": hi, "n": int(sel.sum()), "spacing_m": float(np.median(spacing0[ring])) if ring.any() else float("nan"),
                     "dz_mean_m": float(dz[sel].mean()) if sel.any() else float("nan")})
    prof = pd.DataFrame(prof)
    prof["volume_m3"] = np.pi * (prof.r_hi_m**2 - prof.r_lo_m**2) * prof.dz_mean_m
    print(f"[c3 wfs] map {hmap.shape} cell {cell * 1e6:.2f} um extent {extent * 1e3:.3f} mm coverage {np.isfinite(hmap).mean():.3f}; outer ring {len(prof)} annuli to {edges[-1] * 1e3:.2f} mm, empty {int((prof.n == 0).sum())}", flush=True)
    return {"hmap": np.nan_to_num(hmap), "cell": cell, "extent": extent, "outer": prof}


def dump_pair(dumps: list[Path]) -> tuple[Path, Path]:
    """First dump holding positions and materials, and the last dump holding positions, velocities and materials with the most fields (conversions of one dump differ only in fields)."""
    index = {d: int(d.name.split(".")[1]) for d in dumps}
    fields = {d: set(np.load(d).files) for d in dumps if index[d] in (min(index.values()), max(index.values()))}
    first = [d for d, f in fields.items() if index[d] == min(index.values()) and {"x", "material_type", "sml"} <= f]
    last = sorted((d for d, f in fields.items() if index[d] == max(index.values()) and {"x", "v", "material_type"} <= f), key=lambda d: len(fields[d]))
    if not first or not last:
        raise RuntimeError(f"no usable first or last dump among {[d.name for d in fields]}")
    return first[0], last[-1]


def map_cells(hmap: np.ndarray, cell: float, outer: pd.DataFrame | None) -> tuple[np.ndarray, ...]:
    """Cell positions (x, y), volumes h*area and areas of a centred height map, plus the outer annuli as rings of equal-area cells."""
    nb = hmap.shape[0]
    c = (np.arange(nb) - nb // 2) * cell
    X, Y = np.meshgrid(c, c, indexing="ij")
    x, y, v, area = [X.ravel()], [Y.ravel()], [hmap.ravel() * cell**2], [np.full(nb * nb, cell**2)]
    if outer is not None:
        for row in outer.dropna().itertuples():
            rm = 0.5 * (row.r_lo_m + row.r_hi_m)
            k = max(8, int(2 * np.pi * rm / cell))
            th = np.arange(k) * 2 * np.pi / k
            x.append(rm * np.cos(th))
            y.append(rm * np.sin(th))
            v.append(np.full(k, row.volume_m3 / k))
            area.append(np.full(k, np.pi * (row.r_hi_m**2 - row.r_lo_m**2) / k))
    return tuple(np.concatenate(z) for z in (x, y, v, area))


def sampled_rms(x, y, vol, seg_sel, hit, pitch, basis, offsets) -> dict:
    """Segment RMS of the reflected wavefront after box-averaging the crater onto WSS pixels and removing the correctable modes, over sub-pixel crater positions."""
    iy, ix = np.nonzero(seg_sel)
    index = {(a, b): k for k, (a, b) in enumerate(zip(iy, ix, strict=True))}
    vals = []
    for oy in offsets:
        for ox in offsets:
            py = hit[0] + np.floor((y / pitch) + oy + 0.5).astype(int)
            px = hit[1] + np.floor((x / pitch) + ox + 0.5).astype(int)
            w = np.zeros(len(iy))
            for (a, b), vsum in pd.Series(vol).groupby([py, px]).sum().items():
                if (a, b) in index:
                    w[index[(a, b)]] += 2 * vsum / pitch**2
            vals.append({"raw": float(np.sqrt(np.mean(w**2))), "corrected": residual_rms(w, basis)})
    v = pd.DataFrame(vals)
    return {"sampled_raw_min_nm": v.raw.min() * 1e9, "sampled_raw_max_nm": v.raw.max() * 1e9, "sampled_corr_min_nm": v.corrected.min() * 1e9, "sampled_corr_max_nm": v.corrected.max() * 1e9}


def analytic_gate(depth, diameter, proj_d, speed, rho_p, rho_t, moduli: dict, coeffs: dict, normal: pd.DataFrame) -> pd.DataFrame:
    """Equation (1) depth band from the per-test Table V coefficients at normal incidence, and the Table V depth/diameter band, applied to one crater."""
    lo_dd, hi_dd = float(normal.depth_over_diameter.min()), float(normal.depth_over_diameter.max())
    rows = []
    for phi, gamma_col in coeffs.items():
        for label, e in moduli.items():
            unit = proj_d * csc.eq1_depth_over_d(1.0, phi, rho_p, rho_t, speed, 0.0, e)
            g = normal[gamma_col]
            p_lo, p_mean, p_hi = unit * g.min(), unit * g.mean(), unit * g.max()
            rows.append({"phi": phi, "modulus": label, "modulus_gpa": e / 1e9, "gamma_min": g.min(), "gamma_mean": g.mean(), "gamma_max": g.max(),
                         "depth_eq1_lo_m": p_lo, "depth_eq1_mean_m": p_mean, "depth_eq1_hi_m": p_hi, "depth_sph_m": depth, "depth_ratio_to_mean": depth / p_mean,
                         "depth_pass": bool(p_lo <= depth <= p_hi), "dd_lo": lo_dd, "dd_hi": hi_dd, "dd_sph": depth / diameter, "dd_pass": bool(lo_dd <= depth / diameter <= hi_dd)})
    out = pd.DataFrame(rows)
    out["pass"] = out.depth_pass & out.dd_pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cp1b-attempt", type=Path, required=True)
    ap.add_argument("--sources-attempt", type=Path, required=True)
    ap.add_argument("--materials-attempt", type=Path, required=True)
    ap.add_argument("--audit-out", type=Path, required=True, help="crater_shape_check output with eq1_c3_depth.csv and its manifest")
    ap.add_argument("--reuse-manifest", type=Path, nargs="*", default=[])
    ap.add_argument("--run", default=os.environ.get("DT_CRATER_CHECK_RUN", "c3_a20"))
    a = ap.parse_args()
    out = a.out
    (out / "raw/opd").mkdir(parents=True, exist_ok=True)
    print(f"[c3 wfs] out={out} cp1b={a.cp1b_attempt.name} run={a.run} modes={N_MODES} offsets={N_OFFSETS} window={OPD_START}..{OPD_END}", flush=True)

    # Fetch every document through the ingest helper, reusing matching earlier downloads.
    caches = [pd.read_csv(p) for p in [*a.reuse_manifest, a.sources_attempt / "outputs/tables/source_manifest.csv", a.audit_out / "manifest.csv", out / "manifest.csv"] if p.exists()]
    cache = pd.concat(caches, ignore_index=True) if caches else None
    manifest = []
    for ref in REFS:
        manifest.append({"id": ref["id"], "citation": ref["citation"], **ds.fetch_or_reuse(ref["url"], out / "raw" / f"{ref['id']}.{ref['kind']}", cache)})

    # Match every quoted fact in its own document.
    quotes, facts = [], {}
    for ref in REFS:
        if ref["id"] not in QUOTES:
            continue
        p = out / "raw" / f"{ref['id']}.{ref['kind']}"
        pages = ds.pdf_pages(p) if ref["kind"] == "pdf" else [p.read_text()]
        for fid, pattern in QUOTES[ref["id"]]:
            f = ds.find_fact(pages, pattern)
            facts[(ref["id"], fid)] = f["groups"]
            quotes.append({"source_id": ref["id"], "fact": fid, "values": f["groups"], "page": f["page"], "snippet": f["snippet"]})
            print(f"[c3 wfs] {ref['id']}.{fid} page {f['page']} values={f['groups']}", flush=True)
    src = (out / "raw/stpsf_mast_wss.py").read_text()
    lookup = ast.literal_eval(re.search(r"lookup = (\{.*?\})", src, re.S).group(1))
    pre_nm, impact_nm, post_nm = (float(v) for v in facts[("rigby_2023", "c3_wfe")])
    local_nm = float(np.sqrt(post_nm**2 - pre_nm**2))
    print(f"[c3 wfs] Rigby C3 {pre_nm:.0f} -> {impact_nm:.0f} -> {post_nm:.0f} nm; local part sqrt(post^2 - pre^2) = {local_nm:.2f} nm; stpsf move lookup {len(lookup)} codes", flush=True)

    # Flight OPD series: C3 identity, the hit, the correction, and what removing the correctable modes leaves.
    q, maps, opd_rows = opd_series(out, cache, lookup)
    manifest += opd_rows
    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)
    grids = {m["naxis"] for m in maps.values()}
    mask = next(iter(maps.values()))["mask"]
    if len(grids) != 1 or any(not np.array_equal(m["mask"], mask) for m in maps.values()):
        raise RuntimeError(f"WSS OPDs differ in grid {grids} or pupil mask")
    labels = [int(v) for v in np.unique(mask) if v > 0]
    counts = pd.Series({lab: int((mask == lab).sum()) for lab in labels})
    names = list(maps)
    # actuator moves change only the correctable modes, so a hit is the largest step in what is left after removing them
    bases = {lab: hexike_basis(mask == lab, N_MODES) for lab in labels}
    high = {f: {lab: residual_rms(maps[f]["opd"][mask == lab], bases[lab]) for lab in labels} for f in names}
    steps = pd.DataFrame([{"before": names[i], "after": names[i + 1], **{lab: high[names[i + 1]][lab] - high[names[i]][lab] for lab in labels}} for i in range(len(names) - 1)])
    label = int(SEG_LABEL) if SEG_LABEL else int(steps[labels].max().idxmax())
    jump = steps.loc[steps[label].idxmax()]
    f_pre, f_hit = jump.before, jump.after
    pitch = float(PITCH_M) if PITCH_M else None
    lab_c3 = mask == label
    basis = hexike_basis(lab_c3, N_MODES)
    series = []
    for f in names:
        v = maps[f]["opd"][lab_c3] * 1e-6
        # some products carry LO_PHASE on a coarser grid; the span check runs only where it shares the RESULT_PHASE grid
        lo_resid = residual_rms(maps[f]["lo"][lab_c3] * 1e-6, basis) if maps[f]["lo"].shape == lab_c3.shape else float("nan")
        series.append({"file": f, "date_obs_utc": q.set_index("fileName").date_obs_utc[f], "activity": q.set_index("fileName").activity[f], "move": q.set_index("fileName").move[f],
                       "c3_rms_nm": float(np.sqrt(np.mean(v**2))) * 1e9, "c3_piston_removed_nm": float(np.std(v)) * 1e9, "c3_modes_removed_nm": residual_rms(v, basis) * 1e9,
                       "c3_lo_phase_resid_after_modes_nm": lo_resid * 1e9, "global_rms_nm": maps[f]["rms_wfe_um"] * 1e3})
    series = pd.DataFrame(series)
    series.to_csv(out / "flight_c3_series.csv", index=False)
    print(series.to_string(index=False), flush=True)

    # The hit as a difference map: footprint against the other segments' sensing noise.
    diff = (maps[f_hit]["opd"] - maps[f_pre]["opd"]) * 1e-6
    noise = float(np.median([residual_rms(diff[mask == lab], bases[lab]) for lab in labels if lab != label]))
    d_c3 = diff[lab_c3]
    c_fit, *_ = np.linalg.lstsq(basis, d_c3, rcond=None)
    d_hi = d_c3 - basis @ c_fit
    iy, ix = np.nonzero(lab_c3)
    peak = int(np.argmax(np.abs(d_hi)))
    hit = (int(iy[peak]), int(ix[peak]))
    over = np.abs(d_hi) > NOISE_K * noise
    seg_area = float(sc.read_crater_inputs(a.sources_attempt, a.materials_attempt)[1]["segment_area_m2"])
    full_count = float(counts.median())
    pitch = pitch or float(np.sqrt(seg_area / full_count))
    rr = np.hypot(iy[over] - hit[0], ix[over] - hit[1]) * pitch
    impact = {"pre_file": f_pre, "hit_file": f_hit, "c3_label": label, "c3_pixels": int(lab_c3.sum()), "median_segment_pixels": full_count, "segment_area_m2": seg_area, "pitch_m": pitch,
              "grid": list(next(iter(grids))), "xcontent": maps[f_hit]["xcontent"], "noise_other_segments_nm": noise * 1e9, "footprint_sigma": NOISE_K,
              "diff_piston_removed_nm": float(np.std(d_c3)) * 1e9, "diff_modes_removed_nm": float(np.sqrt(np.mean(d_hi**2))) * 1e9,
              "footprint_pixels": int(over.sum()), "footprint_area_m2": float(over.sum()) * pitch**2, "footprint_equiv_diameter_m": float(2 * np.sqrt(over.sum() * pitch**2 / np.pi)),
              "footprint_r90_m": float(np.percentile(rr, 90)) if len(rr) else float("nan"), "peak_pixel": list(hit), "peak_diff_nm": float(d_hi[peak]) * 1e9}
    post = series[(series.date_obs_utc > series.set_index("file").date_obs_utc[f_hit]) & series.move.str.startswith("post")]
    if len(post):
        best = post.loc[post.c3_piston_removed_nm.idxmin()]
        impact.update({"post_correction_file": best.file, "post_correction_c3_piston_removed_nm": best.c3_piston_removed_nm, "post_correction_c3_modes_removed_nm": best.c3_modes_removed_nm})
    impact["hit_c3_modes_removed_nm"] = float(series.set_index("file").c3_modes_removed_nm[f_hit])
    # how much of the hit sits in segment-scale (low-order but uncorrectable) shapes rather than fine structure
    for n in DIAG_MODES:
        impact[f"diff_after_{n}_modes_nm"] = residual_rms(d_c3, hexike_basis(lab_c3, n)) * 1e9
    print(json.dumps(impact, indent=1), flush=True)

    # Rebuild the CP1b crater height map and reproduce the run's segment wavefront.
    t = a.cp1b_attempt / "outputs/tables"
    m = pd.read_csv(t / "c3_crater_metrics.csv").set_index("name").loc[a.run]
    s = pd.read_csv(t / "scenarios.csv").set_index("name").loc[a.run]
    cache_npz = out / f"{a.run}_hmap.npz"
    built = build_hmap(a.cp1b_attempt / "outputs/runs" / a.run, s)
    np.savez_compressed(cache_npz, hmap=built["hmap"], cell=built["cell"], extent=built["extent"])
    built["outer"].to_csv(out / f"{a.run}_outer_ring.csv", index=False)
    wfe = sc.segment_wfe_rms(built["hmap"], built["cell"], seg_area) * 1e9
    print(f"[c3 wfs] rebuilt {a.run} segment WFE {wfe:.2f} nm vs CP1b {m.wfe_rms_nm:.2f} nm", flush=True)
    if abs(wfe / m.wfe_rms_nm - 1) > REPRO_TOL:
        raise RuntimeError(f"rebuilt map gives {wfe:.2f} nm, CP1b recorded {m.wfe_rms_nm:.2f} nm (tolerance {REPRO_TOL})")

    # Crater cases: the full map, its bowl, and the bowl scaled to the equation (1) depth and Table V diameter range.
    eq = pd.read_csv(a.audit_out / "eq1_c3_depth.csv")
    h, cell = built["hmap"], built["cell"]
    nb = h.shape[0]
    cc = (np.arange(nb) - nb // 2) * cell
    rgrid = np.hypot(*np.meshgrid(cc, cc, indexing="ij"))
    bowl = np.where(rgrid < m.diameter_at_level / 2, np.minimum(h, 0.0), 0.0)
    cases = [("c3_a20_map", h, cell, None), ("c3_a20_map_plus_outer_ring", h, cell, built["outer"]), ("c3_a20_bowl", bowl, cell, None),
             ("eq1_bowl_lo", bowl * float(eq.depth_m.min() / m.depth), cell * float(eq.diameter_lo_m.min() / m.diameter_at_level), None),
             ("eq1_bowl_hi", bowl * float(eq.depth_m.max() / m.depth), cell * float(eq.diameter_hi_m.max() / m.diameter_at_level), None)]
    offsets = np.linspace(-0.5, 0.5, N_OFFSETS, endpoint=False) + 0.5 / N_OFFSETS
    # unit-RMS mode values at the hit pixel give each mode's coefficient for a crater far smaller than a pixel
    b_hit = basis[peak]
    res = []
    for name, hh, cl, outer in cases:
        x, y, vol, area = map_cells(hh, cl, outer)
        raw = float(2 * np.sqrt(np.sum(vol**2 / area) / seg_area))
        net = float(vol.sum())
        proj = 2 * net / seg_area * b_hit
        full_corr = float(np.sqrt(max(raw**2 - np.sum(proj**2), 0.0)))
        row = {"case": name, "cell_m": cl, "depth_m": float(-hh.min()), "net_volume_m3": net, "bowl_volume_m3": float(vol[vol < 0].sum()), "rim_volume_m3": float(vol[vol > 0].sum()),
               "full_res_raw_nm": raw * 1e9, "full_res_modes_removed_nm": full_corr * 1e9, **sampled_rms(x, y, vol, lab_c3, hit, pitch, basis, offsets)}
        for ref_name, ref in (("local_169", local_nm), ("post_178", post_nm)):
            row[f"sampled_corr_max_over_{ref_name}"] = row["sampled_corr_max_nm"] / ref
            row[f"full_res_raw_over_{ref_name}"] = row["full_res_raw_nm"] / ref
        row["sampled_corr_max_rss_with_pre_nm"] = float(np.hypot(row["sampled_corr_max_nm"], pre_nm))
        res.append(row)
        print(f"[c3 wfs] {name}: net vol {net:.3e} m3 raw {row['full_res_raw_nm']:.1f} nm, full-res modes removed {row['full_res_modes_removed_nm']:.1f} nm, sampled+corrected {row['sampled_corr_min_nm']:.4f}..{row['sampled_corr_max_nm']:.4f} nm vs {local_nm:.0f} and {post_nm:.0f}", flush=True)
    res = pd.DataFrame(res)
    res.to_csv(out / "model_rms.csv", index=False)

    # Analytic gate on the run's crater.
    be = csc.table_v_rows(out / "raw/nasa_tn_be_1965.pdf", ds.caption_page(ds.pdf_pages(out / "raw/nasa_tn_be_1965.pdf"), csc.TABLE_V_CAPTION))
    tq = {fid: ds.find_fact(ds.pdf_pages(out / "raw/nasa_tn_be_1965.pdf"), pat)["groups"] for fid, pat in csc.QUOTES["nasa_tn_be_1965"]}
    sg_p, sg_t = float(tq["pyrex_sg"][0].replace(" ", "")), float(tq["target_sg"][0].replace(" ", ""))
    be.loc[be.speed_fts.isna(), "speed_fts"] = float(tq["fig4_target1_speed"][0].replace(" ", ""))
    for phi, col in ((0.5, "gamma_half"), (2 / 3, "gamma_two_thirds")):
        be[col] = be.depth_in / (3 / 32) / csc.eq1_depth_over_d(1.0, phi, sg_p * 1000, sg_t * 1000, be.speed_fts * csc.FT_M, be.angle_deg, be.modulus_mpsi * 1e6 * csc.PSI_PA)
    be["depth_over_diameter"] = be.depth_in / be.crater_diameter_in
    normal = be[(be.angle_deg == 0) & be.depth_over_diameter.notna()]
    mats = json.loads((a.materials_attempt / "outputs/materials.json").read_text())
    bem, prj = mats["beryllium"], mats[s.projectile]
    moduli = {"model_E": 9 * bem["bulk_pa"] * bem["shear_pa"] / (3 * bem["bulk_pa"] + bem["shear_pa"]), "table_room_E": float(be.modulus_mpsi.max()) * 1e6 * csc.PSI_PA}
    gate = analytic_gate(float(m.depth), float(m.diameter_at_level), float(s.diameter), float(s.speed), prj["rho0_kgm3"], bem["rho0_kgm3"], moduli, {0.5: "gamma_half", 2 / 3: "gamma_two_thirds"}, normal)
    gate.to_csv(out / "analytic_gate.csv", index=False)
    print(gate.to_string(index=False), flush=True)
    print(f"[c3 wfs] analytic gate on {a.run}: {'PASS' if gate['pass'].all() else 'FAIL'} (depth {gate.depth_pass.sum()}/{len(gate)}, depth/diameter {gate.dd_pass.sum()}/{len(gate)})", flush=True)

    pd.DataFrame(quotes).to_csv(out / "quotes.csv", index=False)
    summary = {"run": a.run, "rigby_nm": {"pre": pre_nm, "impact": impact_nm, "post": post_nm, "local": local_nm}, "impact": impact, "gate_pass": bool(gate["pass"].all()),
               "knobs": {"modes": N_MODES, "offsets": N_OFFSETS, "footprint_sigma": NOISE_K, "outer_frac": OUTER_FRAC, "outer_dr_factor": OUTER_DR_FACTOR, "window": [OPD_START, OPD_END], "stpsf_commit": STPSF_COMMIT},
               "sha256": {p.name: ds.sha256_file(p) for p in sorted(out.glob("*.csv"))}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"[c3 wfs done] {out}", flush=True)


if __name__ == "__main__":
    main()
