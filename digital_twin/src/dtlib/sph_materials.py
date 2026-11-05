"""SPH material inputs from public shock and strength data: Hugoniot tables, fits, Mie-Grueneisen tables and configs."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

OCR_DPI = int(os.environ.get("DT_LASL_OCR_DPI", "400"))
TESSERACT = os.environ.get("DT_TESSERACT", f"/data/scratch/{os.environ['USER']}/envs/ocr/bin/tesseract")
RHO0_TOL = float(os.environ.get("DT_LASL_RHO0_TOL", "0.03"))
P_TOL = float(os.environ.get("DT_LASL_P_TOL", "0.02"))
VV0_TOL = float(os.environ.get("DT_LASL_VV0_TOL", "0.006"))
RECON_TOL = float(os.environ.get("DT_LASL_RECON_TOL", "0.015"))

NUMBER = re.compile(r"(?<![\w.])-?(?:\d+\.\d+|\.\d+|\d+)(?![\w])")


def lasl_page_texts(pdf, first, last):
    """Return the embedded text layer of each page in a range."""
    out = subprocess.run(["pdftotext", "-layout", "-f", str(first), "-l", str(last), str(pdf), "-"],
                         capture_output=True, text=True, check=True).stdout
    return out.split("\f")[: last - first + 1]


def lasl_section_pages(pdf, name_pattern):
    """Find the first and last PDF page of a LASL material section from its header and the next section header."""
    pages = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout.split("\f")
    header = re.compile(name_pattern + r"[^\n]{0,60}\n(?:[^\n]*\n){0,3}?\s*Average", re.I)
    start = next((i for i, p in enumerate(pages) if header.search(p)), None)
    if start is None:
        raise LookupError(f"no LASL section header matches {name_pattern!r}")
    stop = start
    while stop + 1 < len(pages) and not re.search(r"^\s*Average\s", pages[stop + 1], re.M):
        stop += 1
    return start + 1, stop + 1


def ocr_page(pdf, page, workdir):
    """OCR one page at DT_LASL_OCR_DPI with Tesseract in table mode and return the text."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    stem = workdir / f"page_{page:04d}"
    png = stem.with_suffix(".png")
    if not png.exists():
        subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(OCR_DPI), "-gray", "-png", "-singlefile",
                        str(pdf), str(stem)], check=True)
    txt = stem.with_suffix(".txt")
    if not txt.exists():
        res = subprocess.run([TESSERACT, str(png), "-", "--psm", "6", "-c", "preserve_interword_spaces=1"],
                             capture_output=True, text=True, check=True)
        txt.write_text(res.stdout)
    return txt.read_text()


def section_header(text):
    """Average initial density and longitudinal and shear sound speeds from a section's first page."""
    rho = re.search(r"Average\s+\S+\s*=\s*([\d.]+)\s*g/cm", text)
    cl = re.search(r"longitudinal\s+([\d.]+)\s*km/s", text)
    cs = re.search(r"(?:shear|sier|she\S)\s+([\d.]+)\s*km", text)
    return (float(rho.group(1)) if rho else None, float(cl.group(1)) if cl else None, float(cs.group(1)) if cs else None)


def _numbers(line):
    line = re.sub(r"(?<![\d])([.,])\s+(\d)", r".\2", line)
    line = re.sub(r"(?<![\d.])[,](\d)", r".\1", line)
    return [float(t) for t in NUMBER.findall(line)]


def parse_rows(text, rho0, source, page):
    """Validated Hugoniot rows from one page of text; each row is checked against its own redundant columns."""
    rows = []
    for raw in text.splitlines():
        nums = _numbers(raw)
        if len(nums) < 3 or abs(nums[0] - rho0) > RHO0_TOL * rho0:
            continue
        r0, rest = nums[0], nums[1:]
        vv0 = next((x for x in reversed(rest) if 0.2 < x <= 1.0001), None)
        rec = {"source": source, "page": page, "line": raw.strip(), "rho0": r0, "us": np.nan, "up": np.nan, "p": np.nan,
               "vv0_reported": vv0, "status": "unparsed"}
        if len(rest) >= 3 and rest[1] == 0 and rest[2] == 0:
            rec.update(us=rest[0], up=0.0, p=0.0, status="sound_speed")
            rows.append(rec)
            continue
        us, up, p = (rest + [np.nan] * 3)[:3]
        p_ok = np.isfinite(p) and p > 0 and abs(p - r0 * us * up) <= P_TOL * p
        v_ok = vv0 is not None and us > 0 and abs(vv0 - (1 - up / us)) <= VV0_TOL
        if p_ok or v_ok:
            rec.update(us=us, up=up, p=r0 * us * up if not p_ok else p, status="valid" if (p_ok and v_ok) else ("valid_p" if p_ok else "valid_vv0"))
        elif np.isfinite(p) and p > 0 and up > 0 and vv0 is not None and vv0 < 1:
            us_p, us_v = p / (r0 * up), up / (1 - vv0)
            if abs(us_p - us_v) <= RECON_TOL * us_p:
                rec.update(us=us_p, up=up, p=p, status="reconstructed")
            else:
                rec["status"] = "rejected"
        else:
            rec["status"] = "rejected"
        rows.append(rec)
    return rows


def lasl_points(pdf, name_pattern, workdir):
    """Hugoniot points of one LASL material from both the text layer and a fresh OCR, deduplicated per table row."""
    first, last = lasl_section_pages(pdf, name_pattern)
    layer = lasl_page_texts(pdf, first, last)
    rho0, cl, cs = section_header(layer[0])
    ocr = [ocr_page(pdf, p, workdir) for p in range(first, last + 1)]
    if None in (rho0, cl, cs):
        # a value the text layer lost is read from the OCR of the same page, keeping the values the layer gave
        rho0, cl, cs = (a if a is not None else b for a, b in zip((rho0, cl, cs), section_header(ocr[0]), strict=True))
    rows = []
    for i, page in enumerate(range(first, last + 1)):
        rows += parse_rows(ocr[i], rho0, "ocr", page)
        rows += parse_rows(layer[i], rho0, "text_layer", page)
    df = pd.DataFrame(rows)
    good = df[df.status.isin(["valid", "valid_p", "valid_vv0", "reconstructed", "sound_speed"])].copy()
    rank = {"valid": 0, "valid_p": 1, "valid_vv0": 2, "reconstructed": 3, "sound_speed": 0}
    good["rank"] = good.status.map(rank) + (good.source == "text_layer") * 0.5
    good["key"] = good.page.astype(str) + "_" + good.up.round(3).astype(str) + "_" + good.us.round(1).astype(str)
    best = good.sort_values("rank").drop_duplicates("key").drop(columns=["rank", "key"]).sort_values(["up", "us"])
    fits = re.findall(r"[Uu][a-z,.]?\s*=\s*(\d\.\d+)\s*\+\s*(\d\.\d+)\s*[Uu]", "\n".join(layer + ocr))
    meta = {"first_page": first, "last_page": last, "rho0": rho0, "c_long_kms": cl, "c_shear_kms": cs,
            "rows_seen": int(len(df)), "rows_rejected": int((df.status == "rejected").sum()),
            "printed_fits": sorted({(float(a), float(b)) for a, b in fits})}
    return best.reset_index(drop=True), df, meta


def printed_fit_crops(pdf, first, last, workdir, scale=2):
    """Crop, upscale and re-read the printed Us-Up fit lines of a LASL section, returning text and crop paths."""
    from PIL import Image
    workdir = Path(workdir)
    found = []
    for page in range(first, last + 1):
        ocr_page(pdf, page, workdir)
        png = workdir / f"page_{page:04d}.png"
        tsv = subprocess.run([TESSERACT, str(png), "-", "--psm", "6", "tsv"], capture_output=True, text=True, check=True).stdout
        lines = {}
        for row in tsv.splitlines()[1:]:
            f = row.split("\t")
            if len(f) < 12 or not f[11].strip():
                continue
            key = (f[2], f[3], f[4])
            x, y, w, h = (int(v) for v in f[6:10])
            box = lines.setdefault(key, [x, y, x + w, y + h, []])
            box[0], box[1], box[2], box[3] = min(box[0], x), min(box[1], y), max(box[2], x + w), max(box[3], y + h)
            box[4].append(f[11])
        for (x0, y0, x1, y1, words) in lines.values():
            text = " ".join(words)
            if re.search(r"=\s*\d", text) and "+" in text and re.search(r"[Uu]", text):
                pad = int(0.6 * (y1 - y0))
                crop = Image.open(png).crop((max(x0 - pad, 0), max(y0 - pad, 0), x1 + pad, y1 + pad))
                crop = crop.resize((crop.width * scale, crop.height * scale))
                out = workdir / f"printed_fit_p{page:04d}_{y0}.png"
                crop.save(out)
                reread = subprocess.run([TESSERACT, str(out), "-", "--psm", "7"], capture_output=True, text=True, check=True).stdout.strip()
                m = re.search(r"=\s*(\d)\s*\.?\s*(\d+)\s*\+\s*(\d)\s*\.?\s*(\d+)", reread)
                found.append({"page": page, "png": str(out), "first_read": text, "reread": reread,
                              "c0": float(f"{m.group(1)}.{m.group(2)}") if m else None, "s": float(f"{m.group(3)}.{m.group(4)}") if m else None})
    return found


def fit_hugoniot(up, us, xp=np, n_breaks=0, anchor=None, first_break=None, grid_points=120, margin=0.2, min_points=3):
    """Continuous piecewise-linear least squares Us(Up) with up to two breaks chosen by GPU grid search, optionally anchored at Up = 0 and with a fixed first break."""
    up = xp.asarray(up, dtype=xp.float64)
    us = xp.asarray(us, dtype=xp.float64)
    target = us - (anchor or 0.0)
    lo = 0.05 if anchor is not None else float(up.min()) + margin
    grid = xp.linspace(lo, float(up.max()) - margin, grid_points)
    if n_breaks == 0:
        combos = xp.zeros((1, 0))
    elif n_breaks == 1:
        combos = grid[:, None] if first_break is None else xp.asarray([[first_break]])
    elif first_break is not None:
        later = grid[grid > first_break]
        combos = xp.stack([xp.full(later.shape, first_break), later], axis=1)
    else:
        i, j = xp.triu_indices(grid_points, 1)
        combos = xp.stack([grid[i], grid[j]], axis=1)
    cols = [] if anchor is not None else [xp.ones((combos.shape[0], up.size))]
    cols.append(xp.broadcast_to(up, (combos.shape[0], up.size)))
    for k in range(n_breaks):
        cols.append(xp.clip(up[None, :] - combos[:, k : k + 1], 0, None))
    design = xp.stack(cols, axis=2)
    gram = xp.einsum("gni,gnj->gij", design, design) + 1e-12 * xp.eye(design.shape[2])[None]
    sol = xp.linalg.solve(gram, xp.einsum("gni,n->gi", design, target)[..., None])[..., 0]
    sse = xp.sum((target[None, :] - xp.einsum("gni,gi->gn", design, sol)) ** 2, axis=1)
    edges = xp.concatenate([combos, xp.full((combos.shape[0], 1), xp.inf)], axis=1)
    for k in range(n_breaks):
        inside = xp.sum((up[None, :] >= edges[:, k : k + 1]) & (up[None, :] < edges[:, k + 1 : k + 2]), axis=1)
        sse = xp.where(inside >= min_points, sse, xp.inf)
    best = int(xp.argmin(sse))
    coef = [float(v) for v in sol[best]]
    c0 = anchor if anchor is not None else coef.pop(0)
    slopes = [coef[0]]
    for d in coef[1:]:
        slopes.append(slopes[-1] + d)
    out = {"model": f"piecewise{n_breaks}", "c0": float(c0), "slopes": slopes, "breaks": [float(b) for b in combos[best]], "anchored": anchor is not None,
           "rmse": float(xp.sqrt(sse[best] / up.size)), "n": int(up.size), "sigma_c0": None, "sigma_s1": None}
    if n_breaks == 0 and anchor is None:
        res = target - design[0] @ sol[0]
        cov = float((res @ res) / max(int(up.size) - 2, 1)) * xp.linalg.inv(design[0].T @ design[0])
        out["sigma_c0"], out["sigma_s1"] = float(xp.sqrt(cov[0, 0])), float(xp.sqrt(cov[1, 1]))
    return out


def us_of_up(up, fit, xp=np):
    """Shock speed (km/s) from particle speed (km/s) under a fitted piecewise Hugoniot."""
    up = xp.asarray(up, dtype=xp.float64)
    us = fit["c0"] + fit["slopes"][0] * up
    for k, b in enumerate(fit["breaks"]):
        us = us + (fit["slopes"][k + 1] - fit["slopes"][k]) * xp.clip(up - b, 0, None)
    return us


def singular_eta(fit):
    """Compression at which the last Hugoniot segment drives the particle speed to infinity."""
    return 1.0 / fit["slopes"][-1]


def hugoniot_of_eta(eta, rho0, fit, xp=np):
    """Pressure (Pa) and specific energy (J/kg) on the Hugoniot at compression eta = 1 - rho0/rho, from a km/s fit."""
    eta = xp.asarray(eta, dtype=xp.float64)
    edges = [0.0] + [b * 1e3 for b in fit["breaks"]] + [np.inf]
    up = xp.full(eta.shape, xp.nan)
    a = fit["c0"] * 1e3
    for k, s in enumerate(fit["slopes"]):
        if k:
            a = a + (fit["slopes"][k - 1] - s) * edges[k]
        cand = a * eta / (1 - s * eta)
        ok = (1 - s * eta > 0) & (cand >= edges[k]) & (cand < edges[k + 1]) & xp.isnan(up)
        up = xp.where(ok, cand, up)
    us = up / xp.where(eta > 0, eta, 1.0)
    p = rho0 * us * up
    return xp.where(eta > 0, p, 0.0), xp.where(eta > 0, 0.5 * up**2, 0.0)


def eta_at_pressure(p_pa, rho0, fit, iters=200):
    """Compression at which the fitted Hugoniot reaches a pressure (Pa), by bisection below the singular compression."""
    lo, hi = 0.0, singular_eta(fit) * (1 - 1e-12)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        p, _ = hugoniot_of_eta(np.asarray([mid]), rho0, fit)
        lo, hi = (mid, hi) if float(p[0]) < p_pa else (lo, mid)
    return 0.5 * (lo + hi)


def density_grid(rho0, rho_min_frac, eta_max, eta_sing, n, spacing="linear"):
    """Table densities: uniform in density, or uniform below rho0 and logarithmic in the distance to the singular compression above it."""
    if spacing == "linear":
        return np.linspace(rho_min_frac * rho0, rho0 / (1 - eta_max), n)
    if spacing != "singular_log":
        raise ValueError(f"unknown density spacing {spacing!r}")
    n_low = max(2, int(round(n * (1 - rho_min_frac) / (1 / (1 - eta_max) - rho_min_frac))))
    low = np.linspace(rho_min_frac * rho0, rho0, n_low, endpoint=False)
    gap = np.geomspace(1.0, 1 - eta_max / eta_sing, n - n_low)
    return np.concatenate([low, rho0 / (1 - eta_sing * (1 - gap))])


def impedance_match(v_ms, rho_p, fit_p, rho_t, fit_t, iters=200):
    """Interface particle speed and pressure (SI) of a projectile Hugoniot striking a target Hugoniot at speed v, both from km/s fits."""
    lo, hi = 0.0, v_ms
    for _ in range(iters):
        u = 0.5 * (lo + hi)
        p_t = rho_t * float(us_of_up(u / 1e3, fit_t)) * 1e3 * u
        p_p = rho_p * float(us_of_up((v_ms - u) / 1e3, fit_p)) * 1e3 * (v_ms - u)
        lo, hi = (u, hi) if p_t < p_p else (lo, u)
    u = 0.5 * (lo + hi)
    return u, rho_t * float(us_of_up(u / 1e3, fit_t)) * 1e3 * u


def plus_minus_table(lines, columns):
    """Rows of a layout table whose cells are value or value±sigma, keyed by the given column names after a leading integer shot id."""
    rows = []
    cell = r"(-|[\d.]+(?:±[\d.]+)?)"
    for line in lines:
        match = re.match(r"^\s*(\d{4,6})\s+" + r"\s+".join([cell] * len(columns)) + r"\s*$", line)
        if not match:
            continue
        row = {"shot": int(match.group(1))}
        for name, text in zip(columns, match.groups()[1:], strict=True):
            value, _, sigma = text.partition("±")
            row[name] = None if value == "-" else float(value)
            row[f"{name}_sigma"] = float(sigma) if sigma else None
        rows.append(row)
    return pd.DataFrame(rows)


def mie_gruneisen_table(rho0, fit, gamma0, rho, e, xp=np):
    """Pressure and sound speed (SI) on a (rho, e) grid from a Hugoniot reference and Gamma*rho = Gamma0*rho0."""
    rho = xp.asarray(rho, dtype=xp.float64)[:, None]
    e = xp.asarray(e, dtype=xp.float64)[None, :]
    eta = 1 - rho0 / rho
    p_h, e_h = hugoniot_of_eta(xp.clip(eta, 0, None), rho0, fit, xp)
    c0 = fit["c0"] * 1e3
    p_ref = xp.where(eta > 0, p_h, rho0 * c0**2 * eta)
    e_ref = xp.where(eta > 0, e_h, 0.0)
    p = p_ref + gamma0 * rho0 * (e - e_ref)
    dp_drho = xp.gradient(p, rho[:, 0], axis=0)
    dp_de = gamma0 * rho0 * xp.ones_like(p)
    cs2 = dp_drho + p / rho**2 * dp_de
    return p, xp.sqrt(xp.clip(cs2, 0, None)), cs2


def write_eos_table(path, rho, e, p, cs, header):
    """Write a table in the miluphcuda tabulated-EOS layout: 3 comment lines then rho e p T cs entropy phase."""
    rr, ee = np.meshgrid(np.asarray(rho), np.asarray(e), indexing="ij")
    data = np.column_stack([rr.ravel(), ee.ravel(), np.asarray(p).ravel(), np.zeros(rr.size), np.asarray(cs).ravel(),
                            np.zeros(rr.size), np.ones(rr.size, dtype=int)])
    tmp = Path(str(path) + ".part")
    with tmp.open("w") as f:
        for line in (header + ["", "", ""])[:3]:
            f.write(f"# {line}\n")
        np.savetxt(f, data, fmt=["%.10e"] * 6 + ["%d"])
    tmp.replace(path)


def elastic_from_sound(rho0_gcc, c_long_kms, c_shear_kms):
    """Shear and bulk modulus (Pa) and Poisson ratio from longitudinal and shear sound speeds."""
    rho = rho0_gcc * 1e3
    cl, cs = c_long_kms * 1e3, c_shear_kms * 1e3
    g = rho * cs**2
    k = rho * (cl**2 - 4.0 / 3.0 * cs**2)
    nu = (cl**2 - 2 * cs**2) / (2 * (cl**2 - cs**2))
    return g, k, nu


def yield_from_hel(hel_pa, nu):
    """Von Mises yield strength from a Hugoniot elastic limit under uniaxial strain."""
    return hel_pa * (1 - 2 * nu) / (1 - nu)


def material_block(mid, name, table, n_rho, n_e, rho0, bulk_cs, shear, bulk, yield_stress, sml, extra=None):
    """One libconfig material entry for a tabulated EOS with von Mises strength."""
    lines = ["    {", f"        ID = {mid}", f'        name = "{name}"', f"        sml = {sml:.6e}",
             "        artificial_viscosity = { alpha = 1.0; beta = 2.0; };", "        eos = {", "            type = 7",
             f'            table_path = "{table}"', f"            n_rho = {n_rho}", f"            n_e = {n_e}",
             f"            aneos_rho_0 = {rho0:.6e}", f"            aneos_bulk_cs = {bulk_cs:.6e}", "            aneos_e_norm = 1.0",
             f"            shear_modulus = {shear:.6e}", f"            bulk_modulus = {bulk:.6e}", f"            yield_stress = {yield_stress:.6e}"]
    for key, value in (extra or {}).items():
        lines.append(f"            {key} = {value}")
    lines += ["        };", "    }"]
    return "\n".join(lines)
