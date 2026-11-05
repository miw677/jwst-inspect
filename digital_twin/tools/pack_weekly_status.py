#!/usr/bin/env python3
"""Pack one report week into a single zip for sharing: every same-day report revision (markdown and PDF), the week's asset folders, the open-items, notebook and issue documents, and each video the week's items file lists with its sidecar and proof set, beside a manifest and checksums."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
REPORTS = PACKAGE / "docs/reports/weekly_status"
PACKAGE_DOCS = ("docs/reports/open_items.md", "docs/reports/notebook_index.md", "docs/reports/open_risk_and_issues.md", "docs/reports/weekly_status/README.md")
# already-compressed media gain nothing from deflate, so they are stored
STORED = {".mp4", ".mov", ".png", ".jpg", ".jpeg", ".pdf", ".zip"}
# text members name private folders by the tokens the sealer and portable_proof.py use; compressed PDFs are carried unchanged
TEXT = {".md", ".json", ".yaml", ".yml", ".csv", ".txt", ".sha256"}
PRIVATE_FOLDERS = (
    (re.compile(r"/data/scratch/[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])"), "${DT_PRIVATE_SCRATCH}"),
    (re.compile(r"/data/scratch2/[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])"), "${DT_PRIVATE_SCRATCH2}"),
    (re.compile(r"/home/[A-Za-z0-9_.-]+(?![A-Za-z0-9_.-])"), "${HOME}"),
)


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


def digest(path: Path) -> str:
    """SHA-256 of one file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            hasher.update(block)
    return hasher.hexdigest()


def shared_roots() -> list[Path]:
    """Roots a packed video may come from: published versions and sealed records, never a private run."""
    return [Path(r) for r in knob("DT_REPORT_VIDEO_ROOTS", "/data/shared/assets:/data/groups/digital_twin/records").split(":") if r]


def source_label(path: Path, reports: Path, package: Path) -> str:
    """Package-relative path for package files, the absolute path for a published or sealed video."""
    resolved = path.resolve()
    if resolved.is_relative_to(package.resolve()):
        return resolved.relative_to(package.resolve()).as_posix()
    if resolved.is_relative_to(reports.resolve()):
        return f"docs/reports/weekly_status/{resolved.relative_to(reports.resolve()).as_posix()}"
    return str(path)


def portable(text: str) -> tuple[str, int]:
    """Text with private folder names replaced by account-neutral tokens, and the number of replacements."""
    total = 0
    for pattern, token in PRIVATE_FOLDERS:
        text, count = pattern.subn(token, text)
        total += count
    return text, total


def stamp_of(argument: str) -> str:
    """Week stamp from a stamp or a report markdown path, for example 2026-09-26_r3."""
    name = Path(argument).name
    return name.removesuffix(".md").removesuffix("_group1_weekly_status") if name.endswith(".md") else argument


def week_files(stamp: str, reports: Path = REPORTS, package: Path = PACKAGE) -> list[tuple[Path, str, str]]:
    """Every file of one report week as (source, archive path, role); a listed video or report PDF that is missing stops the pack."""
    day = stamp[:10]
    items_path = reports / "assets" / stamp / "items.yaml"
    if not items_path.is_file():
        raise FileNotFoundError(f"no items file for week {stamp}: {items_path}")
    items = yaml.safe_load(items_path.read_text(encoding="utf-8"))
    current = reports / f"{items['report_stem']}.md"
    files: list[tuple[Path, str, str]] = []
    for md in sorted(reports.glob(f"{day}*_group1_weekly_status.md")):
        pdf = md.with_suffix(".pdf")
        if not pdf.is_file():
            raise FileNotFoundError(f"render the PDF first: {pdf}")
        role = "report" if md == current else "earlier_revision"
        files += [(md, md.name, role), (pdf, pdf.name, role)]
    for folder in sorted(p for p in (reports / "assets").glob(f"{day}*") if p.is_dir()):
        files += [(p, f"assets/{p.relative_to(reports / 'assets').as_posix()}", "asset") for p in sorted(folder.rglob("*")) if p.is_file() and ".tmp" not in p.name]
    files += [(package / doc, f"docs/{Path(doc).name}", "document") for doc in PACKAGE_DOCS if (package / doc).is_file()]
    for video in items.get("videos", []):
        source = Path(video["path"])
        if not source.is_file():
            raise FileNotFoundError(f"video {video['id']} listed in {items_path} is missing: {source}")
        if not any(source.resolve().is_relative_to(root.resolve()) for root in shared_roots()):
            raise ValueError(f"video {video['id']} is not published or sealed: {source}; seal its attempt or publish it first (DT_REPORT_VIDEO_ROOTS)")
        files.append((source, f"videos/{video['id']}/{source.name}", "video"))
        for extra in video.get("companions", []):
            path = source.parent / extra
            if not path.is_file():
                raise FileNotFoundError(f"video {video['id']} companion is missing: {path}")
            files.append((path, f"videos/{video['id']}/{path.name}", "video_companion"))
        if video.get("proof_set"):
            proof = package / video["proof_set"]
            files += [(p, f"videos/{video['id']}/{proof.name}/{p.name}", "proof_set") for p in sorted(proof.glob("*")) if p.suffix in (".pdf", ".json")]
    if current not in {source for source, _, _ in files}:
        raise FileNotFoundError(f"the report of week {stamp} is missing: {current}")
    return files


def commit() -> str:
    """Commit of the package the report files come from, or unknown outside a clone."""
    result = subprocess.run(["git", "-C", str(PACKAGE), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return result.stdout.strip() or "unknown"


def pack(stamp: str, out_dir: Path, reports: Path = REPORTS, package: Path = PACKAGE) -> Path:
    """Write the week's zip and its checksum file under out_dir/weekly_status_<stamp>/ and return the zip path."""
    files = week_files(stamp, reports, package)
    items = yaml.safe_load((reports / "assets" / stamp / "items.yaml").read_text(encoding="utf-8"))
    stem = items["report_stem"]
    folder = out_dir / f"weekly_status_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{stem}.zip"
    temporary = out.with_name(out.name + ".tmp")
    total = sum(p.stat().st_size for p, _, _ in files)
    print(f"[PACK] week={stamp} files={len(files)} bytes_in={total} videos={sum(1 for _, _, r in files if r == 'video')} out={out}", flush=True)
    rows = []
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=int(knob("DT_REPORT_ZIP_LEVEL", "6"))) as archive:
        for index, (path, arcname, role) in enumerate(files, 1):
            method = zipfile.ZIP_STORED if path.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
            row = {"path": arcname, "role": role, "source": source_label(path, reports, package)}
            text, count = portable(path.read_text(encoding="utf-8")) if path.suffix.lower() in TEXT else ("", 0)
            if count:
                data = text.encode("utf-8")
                archive.writestr(f"{stem}/{arcname}", data, compress_type=method)
                row.update({"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "source_sha256": digest(path), "private_folders_tokenized": count})
            else:
                archive.write(path, f"{stem}/{arcname}", compress_type=method)
                row.update({"bytes": path.stat().st_size, "sha256": digest(path)})
            rows.append(row)
            print(f"[PACK] {index}/{len(files)} {role} {arcname} bytes={row['bytes']} tokenized={count}", flush=True)
        manifest = {"schema": "dt-weekly-package-v1", "week": stamp, "report_stem": stem, "report_date": str(items["report_date"]), "package_commit": commit(), "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "built_by": getpass.getuser(), "files": rows}
        archive.writestr(f"{stem}/MANIFEST.json", json.dumps(manifest, indent=1) + "\n")
        archive.writestr(f"{stem}/CHECKSUMS.sha256", "".join(f"{r['sha256']}  {r['path']}\n" for r in rows))
    temporary.replace(out)
    checksum = digest(out)
    (folder / f"{out.name}.sha256").write_text(f"{checksum}  {out.name}\n", encoding="utf-8")
    write_reproduce(folder, stamp, rows)
    print(f"[PACK] done {out} bytes={out.stat().st_size} sha256={checksum} compression={out.stat().st_size / total:.3f}", flush=True)
    return out


def write_reproduce(folder: Path, stamp: str, rows: list[dict]) -> Path:
    """Reproduction record beside the zip: the package commit, the command, the environment, published inputs and sealed-record inputs with their digests."""
    head = commit()
    published = tuple(knob("DT_REPORT_PUBLISHED_INPUT_ROOTS", "/data/shared/assets:/data/shared/raw:/data/shared/datasets:/data/shared/checkpoints").split(":"))
    external = [r for r in rows if r["source"].startswith("/")]
    doc = {
        "schema": "jwst-asset-reproduce-v1",
        "repository": knob("DT_REPORT_CANONICAL_PATH", "jwst-inspect/jwst_inspect"),
        "commit": head,
        "entry_point": f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {head} && srun -p cpu python tools/pack_weekly_status.py {stamp}",
        "environment": "kernel jwst-dt from the shared Miniforge with the pins in environment/jwst-dt.requirements.lock at the commit; cpu partition, file copy and hashing only",
        "run_record": f"slurm:{os.environ['SLURM_JOB_ID']}" if os.environ.get("SLURM_JOB_ID") else f"git:{head}",
        "inputs": [{"path": r["source"], "sha256": r.get("source_sha256", r["sha256"])} for r in external if r["source"].startswith(published)],
        "record_inputs": [{"path": r["source"], "sha256": r.get("source_sha256", r["sha256"])} for r in external if not r["source"].startswith(published)],
    }
    out = folder / "REPRODUCE.json"
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"[PACK] reproduce {out} commit={head[:12]} run_record={doc['run_record']} inputs={len(doc['inputs'])} record_inputs={len(doc['record_inputs'])}", flush=True)
    return out


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("week", help="week stamp (the assets folder name, for example 2026-09-26_r3) or the report markdown")
    parser.add_argument("--out-dir", type=Path, default=Path(knob("DT_REPORT_ZIP_DIR", f"{os.environ.get('JWST_SCRATCH_ROOT') or '/data/scratch2'}/{getpass.getuser()}/digital_twin/reports")))
    args = parser.parse_args()
    out = pack(stamp_of(args.week), args.out_dir)
    print(f"[PACK] share it after merge: jwst-asset-publish request --group digital_twin --deliverable weekly_status --version {stamp_of(args.week)} --source {out.parent} --note \"Group 1 weekly status package\"", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
