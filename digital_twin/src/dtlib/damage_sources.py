"""Download, digest and read the public damage-physics sources named in config/damage/sources_v1.yaml."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

USER_AGENT = os.environ.get("DT_SOURCES_USER_AGENT", "Mozilla/5.0 (X11; Linux x86_64) jwst-inspect-research")
STALL_S = float(os.environ.get("DT_SOURCES_STALL_S", "120"))
CHUNK = int(os.environ.get("DT_SOURCES_CHUNK_BYTES", str(1 << 20)))
RETRIES = int(os.environ.get("DT_SOURCES_RETRIES", "3"))  # retries of a transport failure; an HTTP refusal is never retried
BACKOFF_S = float(os.environ.get("DT_SOURCES_BACKOFF_S", "10"))  # first retry wait, doubled on each further retry
HORIZONS_API = os.environ.get("DT_HORIZONS_API", "https://ssd.jpl.nasa.gov/api/horizons.api")


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, dest: Path) -> dict[str, Any]:
    """Download one URL atomically with a per-read stall window, retrying transport failures with backoff, and return its manifest row."""
    import urllib.error
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    retrieved = utc_now()
    print(f"[sources fetch] url={url} retrieved_at_utc={retrieved} dest={dest}", flush=True)
    started = time.perf_counter()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    partial = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, RETRIES + 2):
        try:
            with urllib.request.urlopen(request, timeout=STALL_S) as response, partial.open("wb") as handle:
                status, content_type = response.status, response.headers.get("Content-Type", "")
                for block in iter(lambda: response.read(CHUNK), b""):
                    handle.write(block)
            break
        except urllib.error.HTTPError as err:
            # a refusal (4xx) is deterministic and never retried; a server error (5xx) is transient
            if err.code < 500 or attempt > RETRIES:
                raise
            wait = BACKOFF_S * 2 ** (attempt - 1)
            print(f"[sources fetch] server error {err.code} on attempt {attempt} of {RETRIES + 1}; retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as err:
            if attempt > RETRIES:
                raise
            wait = BACKOFF_S * 2 ** (attempt - 1)
            print(f"[sources fetch] transport failure {err!r} on attempt {attempt} of {RETRIES + 1}; retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)
    with partial.open("rb") as handle:
        magic = handle.read(5)
    if dest.suffix == ".pdf" and magic != b"%PDF-":
        # a bot check or landing page served in place of the document is kept as .part evidence, never as the source
        raise RuntimeError(f"{url} returned {content_type!r} (status {status}, first bytes {magic!r}), not a PDF; evidence kept at {partial}")
    partial.replace(dest)
    row = {"url": url, "path": str(dest), "bytes": dest.stat().st_size, "sha256": sha256_file(dest), "retrieved_at_utc": retrieved,
           "http_status": status, "content_type": content_type, "elapsed_s": round(time.perf_counter() - started, 2)}
    print(f"[sources fetch] done bytes={row['bytes']} sha256={row['sha256'][:12]} status={status} type={content_type} elapsed_s={row['elapsed_s']}", flush=True)
    return row


def fetch_or_reuse(url: str, dest: Path, cache: pd.DataFrame | None) -> dict[str, Any]:
    """Reuse a prior attempt's download of the same URL when its file still carries the recorded sha256, otherwise download; the manifest row says which."""
    import shutil
    if cache is not None:
        hit = cache[cache.url == url]
        if len(hit):
            row = hit.iloc[-1].to_dict()
            src = Path(row["path"])
            if src.exists() and sha256_file(src) == row["sha256"]:
                dest = Path(dest)
                dest.parent.mkdir(parents=True, exist_ok=True)
                partial = dest.with_suffix(dest.suffix + ".part")
                shutil.copy2(src, partial)
                partial.replace(dest)
                age_s = (datetime.now(UTC) - datetime.strptime(row["retrieved_at_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)).total_seconds()
                print(f"[sources cache] hit url={url} from={src} retrieved_at_utc={row['retrieved_at_utc']} age_s={age_s:.0f} sha256={row['sha256'][:12]}", flush=True)
                return {**{k: row[k] for k in ("url", "bytes", "sha256", "retrieved_at_utc", "http_status", "content_type", "elapsed_s")}, "path": str(dest), "cache": "hit", "cached_from": str(src)}
            print(f"[sources cache] stale url={url}: {src} is missing or no longer matches its recorded sha256", flush=True)
    return {**fetch(url, dest), "cache": "miss", "cached_from": None}


def normalise(text: str, fixes: list[list[str]] | None = None) -> str:
    """Join hyphenated line breaks, apply the catalog's literal OCR substitutions and collapse whitespace."""
    text = re.sub(r"-\n(?=[a-z])", "", text)
    # some PDF fonts map the no-break space to the private-use code point U+F0A0
    text = re.sub(r"[\s\uf0a0]+", " ", text)
    for old, new in fixes or []:
        text = text.replace(old, new)
    return text


def pdf_pages(path: Path, layout: bool = False) -> list[str]:
    """Text of every page of a PDF as pdftotext reads it, in reading order unless layout is asked for."""
    args = ["pdftotext", *(["-layout"] if layout else []), str(path), "-"]
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    return result.stdout.split("\f")


def html_text(path: Path) -> str:
    from bs4 import BeautifulSoup

    return BeautifulSoup(Path(path).read_text(encoding="utf-8", errors="replace"), "lxml").get_text(" ", strip=True)


def document_pages(path: Path, kind: str) -> list[str]:
    return pdf_pages(path) if kind == "pdf" else [html_text(path)]


def find_fact(pages: list[str], pattern: str, fixes: list[list[str]] | None = None, context: int = 90) -> dict[str, Any]:
    """First match of a catalog pattern: its groups, the 1-based page and the surrounding snippet; a missing fact raises."""
    regex = re.compile(pattern, re.S)
    for number, page in enumerate(pages, start=1):
        text = normalise(page, fixes)
        match = regex.search(text)
        if match:
            start, end = max(0, match.start() - context), min(len(text), match.end() + context)
            return {"groups": list(match.groups()) if match.groups() else [match.group(0)], "page": number, "snippet": text[start:end]}
    raise LookupError(f"pattern not found in any of {len(pages)} pages: {pattern}")


def caption_page(pages: list[str], caption: str) -> int:
    for number, page in enumerate(pages, start=1):
        if caption.lower() in normalise(page).lower():
            return number
    raise LookupError(f"caption not found: {caption}")


def render_page(pdf: Path, page: int, out_png: Path, dpi: int) -> Path:
    """Render one PDF page to PNG with pdftoppm and return the file."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    stem = out_png.with_suffix("")
    subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-f", str(page), "-l", str(page), "-singlefile", str(pdf), str(stem)], check=True)
    return out_png


def number(text: str) -> float:
    return float(text.replace(",", "").replace(" ", ""))


def section(layout_text: str, start: str, stop: str) -> list[str]:
    """Lines of the layout text from the first line containing start to the first later line containing stop."""
    lines = layout_text.splitlines()
    begin = next(i for i, line in enumerate(lines) if start in line)
    end = next(i for i in range(begin + 1, len(lines)) if stop in lines[i])
    return lines[begin:end]


HENNINGER_FIXES = (("rail", "mil"), ("].0", "1.0"), ("!.0", "1.0"), ("O.ll", "0.11"), ("O.12", "0.12"), ("c_.09", "0.09"), ("! ", ""))


def henninger_rows(lines: list[str]) -> pd.DataFrame:
    """Rows ending in two decimal values (alpha_s, epsilon_n) under a Henninger table heading, with the OCR fixes applied."""
    rows = []
    for raw in lines:
        line = raw
        for old, new in HENNINGER_FIXES:
            line = line.replace(old, new)
        match = re.match(r"^\s*(.*?\S)\s+([01]\.\d\d)\s+([01]\.\d\d)\s*$", line)
        if match:
            rows.append({"item": re.sub(r"\s+", " ", match.group(1)), "alpha_s": float(match.group(2)), "epsilon_n": float(match.group(3)), "raw_line": raw.strip()})
    return pd.DataFrame(rows)


def bay5_table1(lines: list[str]) -> pd.DataFrame:
    """Feature counts by diameter range and layer from Table 1 of the HST Bay 5 MLI paper."""
    header = next(line for line in lines if "Diameter Range" in line)
    layers = [int(v) for v in re.findall(r"Layer (\d+)", header)]
    rows = []
    for line in lines:
        match = re.match(r"^\s*(<100|\d+-\d+|>901|Total Features|Through-Holes|Craters)\s+((?:\d+\s+)+\d+)\s*$", line)
        if match:
            counts = [int(v) for v in match.group(2).split()]
            if len(counts) != len(layers):
                raise ValueError(f"Table 1 row {line.strip()} has {len(counts)} counts for {len(layers)} layers")
            for layer, count in zip(layers, counts, strict=True):
                rows.append({"row": match.group(1), "layer": layer, "count": count})
    return pd.DataFrame(rows)


def kent_shots(lines: list[str]) -> pd.DataFrame:
    """Shot number, speed, projectile diameter, type and density from Table 1 of the Kent light-flash paper."""
    rows = []
    for line in lines:
        match = re.match(r"^\s*([ABC])\s+(\d+)\s+([\d.]+|–)\s+([\d.]+)\s*mm\s+(.*?)\s+(\d{4})\s+(.*)$", line)
        if match:
            rows.append({"programme": match.group(1), "shot": int(match.group(2)), "speed_kms": None if match.group(3) == "–" else float(match.group(3)),
                         "projectile_mm": float(match.group(4)), "projectile_type": match.group(5).strip() or "unstated", "density_kgm3": int(match.group(6)), "comment": match.group(7).strip()})
    return pd.DataFrame(rows)


PARSERS = {"henninger_rows": henninger_rows, "bay5_table1": bay5_table1, "kent_shots": kent_shots}


def html_images(path: Path, base_url: str) -> list[str]:
    """Absolute URLs of the content images of a Confluence page, in document order."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(Path(path).read_text(encoding="utf-8", errors="replace"), "lxml")
    return [urllib.parse.urljoin(base_url, img["src"]) for img in soup.find_all("img", class_="confluence-content-image-border")]


def horizons_vectors(command: str, start: str, stop: str, step: str, center: str, ref_plane: str, ref_system: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cartesian state vectors from the JPL Horizons API (km, km/s) with the request and the object header it returned."""
    params = {"format": "json", "COMMAND": f"'{command}'", "OBJ_DATA": "'YES'", "MAKE_EPHEM": "'YES'", "EPHEM_TYPE": "'VECTORS'", "CENTER": f"'{center}'",
              "REF_PLANE": f"'{ref_plane}'", "REF_SYSTEM": f"'{ref_system}'", "START_TIME": f"'{start}'", "STOP_TIME": f"'{stop}'", "STEP_SIZE": f"'{step}'",
              "VEC_TABLE": "'2'", "OUT_UNITS": "'KM-S'", "CSV_FORMAT": "'YES'"}
    url = HORIZONS_API + "?" + urllib.parse.urlencode(params)
    retrieved = utc_now()
    print(f"[sources horizons] url={url} retrieved_at_utc={retrieved}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=STALL_S) as response:
        payload = json.load(response)
    result = payload["result"]
    coverage = re.search(r"No ephemeris for target .* after A\.D\. (\d{4}-[A-Z]{3}-\d{2}) [\d:.]+ TDB", result)
    if "$$SOE" not in result and coverage:
        # the published trajectory ends inside the span: query to its end and record the clip rather than invent states
        end = datetime.strptime(coverage.group(1).title(), "%Y-%b-%d").replace(tzinfo=UTC).strftime("%Y-%m-%d")
        print(f"[sources horizons] {command} trajectory ends {coverage.group(1)}; clipping the span {start}..{stop} to {start}..{end}", flush=True)
        states, request = horizons_vectors(command, start, end, step, center, ref_plane, ref_system)
        request["clipped"] = {"requested_stop": stop, "coverage_end": coverage.group(1), "used_stop": end}
        return states, request
    if "$$SOE" not in result:
        raise RuntimeError(f"Horizons returned no ephemeris for {command}: {result[-800:]}")
    body = result.split("$$SOE")[1].split("$$EOE")[0]
    rows = []
    for line in body.strip().splitlines():
        cells = [c.strip() for c in line.split(",") if c.strip()]
        rows.append({"jd_tdb": float(cells[0]), "calendar": cells[1], "x_km": float(cells[2]), "y_km": float(cells[3]), "z_km": float(cells[4]),
                     "vx_kms": float(cells[5]), "vy_kms": float(cells[6]), "vz_kms": float(cells[7])})
    header = result.split("$$SOE")[0]
    return pd.DataFrame(rows), {"url": url, "retrieved_at_utc": retrieved, "signature": payload.get("signature"), "header": header}


def write_mem_trajectory(states: pd.DataFrame, path: Path, header: list[str]) -> Path:
    """A MEM 3 trajectory file: the header lines MEM skips, then Julian date and the Cartesian state per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = list(header)
    lines += [f"{r.jd_tdb:.6f} {r.x_km:.6f} {r.y_km:.6f} {r.z_km:.6f} {r.vx_kms:.9f} {r.vy_kms:.9f} {r.vz_kms:.9f}" for r in states.itertuples()]
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)
    return path


def pcoe_capacity(zip_path: Path) -> pd.DataFrame:
    """Discharge capacity per cycle for every cell in the NASA PCoE Battery Data Set archive, read from its MATLAB files."""
    import io
    import zipfile

    import scipy.io

    rows = []
    with zipfile.ZipFile(zip_path) as outer:
        for inner_name in sorted(n for n in outer.namelist() if n.endswith(".zip")):
            with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
                for mat_name in sorted(n for n in inner.namelist() if n.endswith(".mat")):
                    cell = Path(mat_name).stem
                    record = scipy.io.loadmat(io.BytesIO(inner.read(mat_name)), squeeze_me=True, struct_as_record=False)[cell]
                    discharge = [c for c in record.cycle if c.type == "discharge"]
                    for index, cycle in enumerate(discharge):
                        capacity = getattr(cycle.data, "Capacity", None)
                        rows.append({"archive": Path(inner_name).name, "cell": cell, "discharge_index": index, "ambient_c": float(cycle.ambient_temperature),
                                     "capacity_ah": float(capacity) if capacity is not None and pd.api.types.is_number(capacity) else float("nan")})
                    print(f"[sources pcoe] {Path(inner_name).name}/{mat_name} discharges={len(discharge)}", flush=True)
    return pd.DataFrame(rows)


def gruen_flux(mass_g, coefficients: dict[str, float], xp=None):
    """Cumulative interplanetary flux at 1 au (particles of mass m or greater per m2 per year) from TM 4527 equation 7-4."""
    xp = xp or __import__("numpy")
    m = xp.asarray(mass_g, dtype=float)
    c = coefficients
    return c["c0"] * ((c["c1"] * m ** c["p1"] + c["c2"]) ** c["q1"] + c["c3"] * (m + c["c4"] * m ** c["p4"] + c["c5"] * m ** c["p5"]) ** c["q3"]
                      + c["c6"] * (m + c["c7"] * m ** c["p7"]) ** c["q6"])


def neish_kibe_projectile_over_t(hole_over_t, constant: float, a: float, b: float, xp=None):
    """Projectile diameter over film thickness for a hole diameter over thickness, Neish and Kibe (2001) equation 3."""
    xp = xp or __import__("numpy")
    h = xp.asarray(hole_over_t, dtype=float)
    return constant + h * (1 - a ** (h + b))


def copy_atomic(src: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(dest)
    return dest
