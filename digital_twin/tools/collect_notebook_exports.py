"""Collect executed-notebook proof sets (ipynb, HTML, PDF) from attempt roots into docs/notebooks with a manifest.

The executed .ipynb is the run of record per the executed-notebook proof rule; an HTML or PDF without its
executed notebook is refused, and a notebook whose code cells were not all executed is refused. A set is a
snapshot in time of a successful run: an existing set is never edited, a superseding run gets a new set.

A set enters a published tree, so it names no private folder: the executed notebook and its HTML carry the
publication's account-neutral tokens in place of home and scratch folder names, the PDF is exported again from
that tokenized notebook, and a set whose files still name a private folder is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from portable_proof import portable  # noqa: E402

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
EXTENSIONS = ("ipynb", "html", "pdf")
PRIVATE_FOLDER = re.compile(r"/(?:data/scratch2?|home)/[a-z][a-z0-9_.-]*(?![A-Za-z0-9_.-])")
JUPYTER = os.environ.get("DT_EXPORT_JUPYTER", str(Path(sys.executable).parent / "jupyter"))
PDF_TIMEOUT_S = float(os.environ.get("DT_EXPORT_PDF_TIMEOUT_S", "1800"))
PDFTOTEXT = os.environ.get("DT_EXPORT_PDFTOTEXT", "pdftotext")


def pdf_text(path: Path) -> str:
    """The text a PDF prints."""
    done = subprocess.run([PDFTOTEXT, "-q", str(path), "-"], capture_output=True, text=True, errors="replace")
    if done.returncode != 0:
        raise SystemExit(f"refused: {PDFTOTEXT} could not read {path}: {done.stderr.strip()}")
    return done.stdout


def portable_copy(members: dict[str, Path], staging: Path) -> dict:
    """Write the stage's notebook and HTML tokenized and its PDF exported again from the tokenized notebook; return the replacement counts."""
    counts = {}
    for ext in ("ipynb", "html"):
        text, counts[ext] = portable(members[ext].read_text(encoding="utf-8"))
        if ext == "ipynb":
            json.loads(text)
        (staging / members[ext].name).write_text(text, encoding="utf-8")
    env = dict(os.environ)
    # an inherited browser folder counts only when it holds a Chromium build; an editor session can export an empty one
    inherited = Path(env.get("PLAYWRIGHT_BROWSERS_PATH", ""))
    if not (env.get("PLAYWRIGHT_BROWSERS_PATH") and any(inherited.glob("chromium*"))):
        env["PLAYWRIGHT_BROWSERS_PATH"] = os.environ.get("DT_PLAYWRIGHT_BROWSERS_PATH", "/data/shared/env/playwright-browsers")
    with tempfile.TemporaryDirectory(prefix="portable_pdf_") as work:
        shutil.copy2(staging / members["ipynb"].name, Path(work) / members["ipynb"].name)
        done = subprocess.run([JUPYTER, "nbconvert", "--to", "webpdf", members["ipynb"].name], cwd=work, env=env, capture_output=True, text=True, timeout=PDF_TIMEOUT_S)
        exported = Path(work) / members["pdf"].name
        if done.returncode != 0 or not exported.is_file():
            raise SystemExit(f"refused: the PDF could not be exported again from the tokenized notebook {members['ipynb'].name}: {done.stderr.strip()[-800:]}")
        shutil.copy2(exported, staging / members["pdf"].name)
    counts["pdf"] = "exported from the tokenized notebook"
    return counts


def private_names(staging: Path) -> dict[str, list[str]]:
    """Private folder names each staged file still carries, PDF text included."""
    left = {}
    for path in sorted(staging.iterdir()):
        text = pdf_text(path) if path.suffix == ".pdf" else path.read_text(encoding="utf-8", errors="replace")
        hits = sorted(set(PRIVATE_FOLDER.findall(text)))
        if hits:
            left[path.name] = hits[:5]
    return left


def sha256_of(path: Path) -> str:
    """Streamed sha256 of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_ipynb(path: Path) -> tuple[int, int]:
    """Return (code_cells, executed_cells) and fail loudly when the notebook was not fully executed."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]
    executed = [cell for cell in code if cell.get("execution_count") is not None]
    with_output = [cell for cell in code if cell.get("outputs")]
    if not code:
        raise SystemExit(f"refused: {path} has no code cells")
    if len(executed) != len(code):
        raise SystemExit(f"refused: {path} has {len(code) - len(executed)} unexecuted code cell(s); the proof is the executed notebook")
    if not with_output:
        raise SystemExit(f"refused: {path} carries no cell outputs; an outputless notebook is not proof of a run")
    return len(code), len(executed)


def find_stage_sets(attempt: Path) -> dict[str, Path]:
    """Map stage name to the directory holding its export set inside one attempt root."""
    sets: dict[str, Path] = {}
    exports = attempt / "exports"
    if exports.is_dir():
        for stage_dir in sorted(exports.iterdir()):
            if stage_dir.is_dir() and any(stage_dir.glob("*.ipynb")):
                sets[stage_dir.name] = stage_dir
    notebook_dir = attempt / "outputs/notebook"
    if notebook_dir.is_dir():
        for ipynb in sorted(notebook_dir.glob("*.ipynb")):
            sets[ipynb.stem] = notebook_dir
    return sets


def newest_run_summary(attempt: Path, stage: str) -> dict:
    """The newest run summary for the stage, for job id and run dir provenance."""
    newest: tuple[float, dict] = (0.0, {})
    summaries = set()
    # a notebook titled with hyphens runs under its underscore experiment id, which is what run directories carry
    for name in {stage, stage.replace("-", "_")}:
        summaries.update((attempt / "outputs/runs").glob(f"*_{name}_*/reports/run_summary.json"))
        summaries.update((attempt / "outputs/runs").glob(f"{name}_*/reports/run_summary.json"))
    for summary in sorted(summaries):
        mtime = summary.stat().st_mtime
        if mtime > newest[0]:
            try:
                newest = (mtime, json.loads(summary.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
    return newest[1]


def collect(attempt: Path, set_name: str, docs_root: Path, description: str, stages: list[str] | None = None) -> Path:
    """Copy every complete triplet from one attempt into docs/notebooks/<set_name>/ beside a manifest."""
    stage_sets = find_stage_sets(attempt)
    if stages:
        unknown = sorted(set(stages) - set(stage_sets))
        if unknown:
            raise SystemExit(f"refused: {attempt.name} has no export set {unknown}; present: {sorted(stage_sets)}")
        stage_sets = {stage: stage_sets[stage] for stage in stages}
    if not stage_sets:
        raise SystemExit(f"refused: no export sets under {attempt}/exports or {attempt}/outputs/notebook")
    destination = docs_root / set_name
    if destination.exists():
        raise SystemExit(f"refused: {destination} exists; a superseding run gets a new set name, never an edit in place")
    staging = destination.with_name(destination.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    files, replacements = [], {}
    for stage, source_dir in sorted(stage_sets.items()):
        members = {ext: source_dir / f"{stage}.{ext}" for ext in EXTENSIONS}
        missing = [ext for ext, path in members.items() if not path.is_file()]
        if missing:
            raise SystemExit(f"refused: {attempt.name}/{stage} is missing {missing}; the set ships ipynb, html and pdf together or not at all")
        code, executed = validate_ipynb(members["ipynb"])
        summary = newest_run_summary(attempt, stage)
        print(f"collect {stage}: {executed}/{code} code cells executed, run {summary.get('run_id', 'unknown')} job {summary.get('slurm_job_id', 'unknown')}", flush=True)
        replacements[stage] = portable_copy(members, staging)
        print(f"collect {stage}: private folder names tokenized ipynb={replacements[stage]['ipynb']} html={replacements[stage]['html']}; pdf exported from the tokenized notebook", flush=True)
        for ext, path in members.items():
            target = staging / path.name
            files.append({
                "path": f"{set_name}/{path.name}",
                "stage": stage,
                "kind": ext,
                "sha256": sha256_of(target),
                "bytes": target.stat().st_size,
                "source_sha256": sha256_of(path),
                "run_id": summary.get("run_id"),
                "slurm_job_id": summary.get("slurm_job_id"),
                "run_mode": summary.get("run_mode"),
            })
    left = private_names(staging)
    if left:
        shutil.rmtree(staging)
        raise SystemExit(f"refused: the set would still name private folders {left}; it enters a published tree, so no file may name a home or scratch folder")

    manifest = {
        "schema": "dt-notebook-proof-set-v1",
        "set": set_name,
        "description": description,
        "attempt_root": portable(str(attempt))[0],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "collected_by": os.environ.get("USER", ""),
        "portable": {"replacements": replacements, "rule": "home and scratch folder names in the executed notebook and its HTML became ${HOME}, ${DT_PRIVATE_SCRATCH} and ${DT_PRIVATE_SCRATCH2}; the PDF was exported again from that notebook; source_sha256 keeps each file's digest as the run wrote it"},
        "files": files,
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    staging.rename(destination)
    print(f"collected {len(files)} files into {destination} with manifest.json", flush=True)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attempt", required=True, help="attempt root holding the executed export sets")
    parser.add_argument("--set", required=True, dest="set_name", help="destination set name under docs/notebooks, e.g. jwst_full_<suffix>")
    parser.add_argument("--description", default="", help="one line naming the run this set snapshots")
    parser.add_argument("--docs-root", default=str(PACKAGE_ROOT / "docs/notebooks"))
    parser.add_argument("--stage", action="append", dest="stages", help="collect only this export set (repeatable); an attempt that also keeps a failed run's export names the passing one")
    parser.add_argument("--portable", action="store_true", help="accepted for older commands; every set is collected portable")
    args = parser.parse_args()
    collect(Path(args.attempt).resolve(), args.set_name, Path(args.docs_root).resolve(), args.description, args.stages)
    return 0


if __name__ == "__main__":
    sys.exit(main())
