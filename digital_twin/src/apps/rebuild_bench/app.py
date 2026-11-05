"""Rebuild bench: upload a telescope's raw model, run the target build pipeline on it, and compare the result.

Internal administrator tooling on the private network, not a project deliverable (decision D-158). The app wraps
the same operator path the run guide documents: allocate an attempt with tools/allocate_attempt.py, submit
sbatch/run_pipeline.sbatch under Slurm, watch the ledger, then read the finished chain's own artifacts. Nothing
renders or computes inside the app process; every number shown is read from a stored run artifact.
"""

from __future__ import annotations

import csv
import getpass
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import gradio as gr


def knob(name: str, default: str) -> str:
    """Read one environment knob with a documented default."""
    return os.environ.get(name, default)


PACKAGE_ROOT = Path(knob("DT_PACKAGE_ROOT", str(Path(__file__).resolve().parents[3])))
PIPELINE_PYTHON = Path(knob("DT_PIPELINE_PYTHON", "/data/shared/env/miniforge3/envs/jwst-dt/bin/python"))
RAW_ROOT = Path(knob("DT_RAW_ROOT", "/data/shared/raw"))
PHOTOS_ROOT = Path(knob("DT_PHOTOS_ROOT", "/data/shared/raw/telescope_photos"))
INTAKE_ROOT = Path(knob("DT_BENCH_INTAKE", f"/data/scratch/{getpass.getuser()}/rebuild_bench/intake"))
SERVER_PORT = int(knob("DT_BENCH_PORT", "7861"))
POLL_S = float(knob("DT_BENCH_POLL_S", "10"))
ADMIN_ACCOUNT = knob("DT_BENCH_ADMIN", "apmc5")
GRES_TYPE = knob("DT_BENCH_GRES_TYPE", "user")


def sh(command: list[str], *, cwd: Path | None = None, timeout_s: float = 600.0) -> subprocess.CompletedProcess:
    """Run one command, captured, never raising, so the UI can show the real output."""
    return subprocess.run([str(part) for part in command], cwd=cwd, capture_output=True, text=True, timeout=timeout_s, check=False)


def sha256_file(path: Path) -> str:
    """sha256 of one file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def known_targets() -> list[str]:
    """Targets with a config layer in the checkout."""
    return sorted(entry.name for entry in (PACKAGE_ROOT / "config" / "targets").iterdir() if (entry / "target.yaml").is_file())


def target_photo(target: str) -> Path | None:
    """The curated real photograph for a target, from the provenance CSV beside the images."""
    provenance = PHOTOS_ROOT / "photo_provenance.csv"
    if not provenance.is_file():
        return None
    for row in csv.DictReader(provenance.read_text(encoding="utf-8").splitlines()):
        if row.get("target") == target:
            candidate = RAW_ROOT / row["relpath"]
            if candidate.is_file():
                return candidate
    return None


def stage_intake(target_id: str, files: list[str]) -> str:
    """Copy uploaded raw files into the intake area with their digests, ready for the administrator install."""
    target_id = target_id.strip().lower()
    if not target_id.isidentifier():
        return "target id must be a lowercase identifier, for example roman or hubble"
    if not files:
        return "no files uploaded"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    intake = INTAKE_ROOT / f"{target_id}_{stamp}"
    intake.mkdir(parents=True, exist_ok=False)
    rows = []
    for item in files:
        source = Path(item)
        destination = intake / source.name
        shutil.copy2(source, destination)
        rows.append({"file": source.name, "bytes": destination.stat().st_size, "sha256": sha256_file(destination)})
    (intake / "intake.json").write_text(json.dumps({"target": target_id, "staged_utc": stamp, "files": rows}, indent=2) + "\n", encoding="utf-8")
    lines = [f"staged {len(rows)} file(s) at {intake}"] + [f"  {row['file']}  {row['bytes']:,} B  sha256={row['sha256'][:16]}" for row in rows]
    lines.append("")
    lines.append("administrator install (raw tree is frozen between curated changes):")
    lines.append(f"  sudo jwst-raw-lock unlock --reason 'add {target_id}_geometry dataset'")
    lines.append(f"  install the staged files under {RAW_ROOT}/{target_id}_geometry/ with manifest rows, mirroring data/11_roman_geometry.sh")
    lines.append("  sudo jwst-raw-lock lock --baseline")
    lines.append(f"then author config/targets/{target_id}/ (see config/targets/roman/ as the worked example) and run the build below")
    return "\n".join(lines)


def allocate_attempt(target: str) -> tuple[str, str]:
    """Allocate one attempt root for a target build and return (root, log)."""
    done = sh([PIPELINE_PYTHON, PACKAGE_ROOT / "tools" / "allocate_attempt.py", "--study", "reuse_reproduction", "--experiment", "target_build_v1", "--input", str(RAW_ROOT / f"{target}_geometry" if target != "jwst" else RAW_ROOT / "jwst_geometry")], cwd=PACKAGE_ROOT)
    if done.returncode != 0:
        return "", f"allocation failed:\n{done.stdout}\n{done.stderr}"
    root = done.stdout.strip().splitlines()[-1]
    return root, done.stdout


def submit_chain(target: str, attempt_root: str, run_mode: str, shards: int) -> tuple[str, str]:
    """Submit the pipeline chain under Slurm and return (job id, log)."""
    environment = {**os.environ, "DT_ATTEMPT_ROOT": attempt_root, "DT_TARGET": target, "DT_RUN_MODE": run_mode}
    done = subprocess.run(
        ["sbatch", "--parsable", "-p", "batch", f"--gres=shard:{GRES_TYPE}:{shards}", str(PACKAGE_ROOT / "sbatch" / "run_pipeline.sbatch")],
        cwd=PACKAGE_ROOT, env=environment, capture_output=True, text=True, timeout=120, check=False,
    )
    if done.returncode != 0:
        return "", f"submit failed:\n{done.stdout}\n{done.stderr}"
    return done.stdout.strip(), done.stdout


def chain_status(attempt_root: str, job_id: str) -> tuple[str, str]:
    """One status snapshot: scheduler state, ledger rows, and the live stage log tail."""
    if not attempt_root:
        return "no attempt allocated yet", ""
    root = Path(attempt_root)
    squeue = sh(["squeue", "-j", job_id, "-o", "%T %M %R"]) if job_id else None
    scheduler = (squeue.stdout.splitlines()[1] if squeue and len(squeue.stdout.splitlines()) > 1 else "not in queue (finished or failed)") if job_id else "not submitted"
    ledger_path = root / "outputs" / "runs" / "ledger.csv"
    ledger = ledger_path.read_text(encoding="utf-8") if ledger_path.is_file() else "no ledger yet"
    logs = sorted((root / "logs").glob("dt_*.log"), key=lambda p: p.stat().st_mtime)
    tail = ""
    if logs:
        live = logs[-1]
        lines = live.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = f"--- {live.name} (last 25 lines) ---\n" + "\n".join(lines[-25:])
    return f"scheduler: {scheduler}\n\nledger:\n{ledger}", tail


def latest_green_run(runs_root: Path, stage: str) -> Path | None:
    """The newest green run directory of one stage under a runs root."""
    candidates = []
    if not runs_root.is_dir():
        return None
    for entry in runs_root.iterdir():
        if f"_{stage}_" not in entry.name or not entry.is_dir():
            continue
        summary = entry / "reports" / "run_summary.json"
        if summary.is_file():
            payload = json.loads(summary.read_text(encoding="utf-8"))
            if payload.get("acceptance_green"):
                candidates.append(entry)
    return max(candidates, key=lambda p: p.name) if candidates else None


def latest_scorable_run(runs_root: Path, stage: str) -> Path | None:
    """The newest run with zero failed criteria: green, or the blocked-only terminal state test mode is designed to end in."""
    candidates = []
    if not runs_root.is_dir():
        return None
    for entry in runs_root.iterdir():
        if f"_{stage}_" not in entry.name or not entry.is_dir():
            continue
        acceptance = entry / "reports" / "acceptance.json"
        if acceptance.is_file():
            payload = json.loads(acceptance.read_text(encoding="utf-8"))
            if not any(record["verdict"] == "FAIL" for record in payload.get("criteria", [])):
                candidates.append(entry)
    return max(candidates, key=lambda p: p.name) if candidates else None


def comparison(attempt_root: str, target: str) -> tuple[list, str]:
    """The three-panel gallery and the metrics text, read entirely from stored run artifacts."""
    if not attempt_root:
        return [], "no attempt selected"
    runs_root = Path(attempt_root) / "outputs" / "runs"
    panels: list[tuple[str, str]] = []

    geometry = latest_green_run(runs_root, "geometry_rebuild_v1")
    if geometry:
        # the beauty pass only; the pools also carry depth, normals, and segmentation buffers
        reference_renders = sorted(geometry.glob("renders/reference/*__rgb.png")) or sorted(geometry.glob("renders/**/reference*/**/*__rgb.png"))
        if reference_renders:
            panels.append((str(reference_renders[0]), "published reference model, path traced"))
    renders_stage = latest_green_run(runs_root, "validation_renders_v1")
    if renders_stage:
        built = sorted(renders_stage.glob("renders/validation/**/*__rgb.png"))
        if built:
            panels.append((str(built[0]), "our rebuild from raw data, path traced"))
    photo = target_photo(target)
    if photo:
        panels.append((str(photo), "the real observatory, NASA photograph"))

    metrics = []
    if geometry:
        for report_name in ("geometry_metrics.json", "reports/geometry_metrics.json"):
            report = geometry / "reports" / Path(report_name).name
            if report.is_file():
                metrics.append(f"geometry metrics ({report}):\n{report.read_text(encoding='utf-8')[:2000]}")
                break
    gate = latest_scorable_run(runs_root, "release_gate_v1")
    if gate:
        acceptance = gate / "reports" / "acceptance_report.json"
        if acceptance.is_file():
            payload = json.loads(acceptance.read_text(encoding="utf-8"))
            verdicts = json.loads((gate / "reports" / "acceptance.json").read_text(encoding="utf-8")).get("criteria", [])
            blocked = sum(1 for record in verdicts if record["verdict"] == "BLOCKED")
            metrics.append(f"release gate green={payload.get('green')} dimensions={payload.get('dimensions_passing', '?')}/{payload.get('dimensions_total', '?')} criteria_pass={sum(1 for r in verdicts if r['verdict'] == 'PASS')}/{len(verdicts)} blocked={blocked} (test mode blocks publishing by design)")
    if not panels:
        return [], "no run artifacts yet: the comparison reads the finished chain's renders, so run the build first"
    return panels, "\n\n".join(metrics) if metrics else "chain artifacts found; metrics reports pending"


def build_ui() -> gr.Blocks:
    """Assemble the private Blocks UI."""
    with gr.Blocks(title="JWST-Inspect Rebuild Bench") as ui:
        gr.Markdown("# Rebuild Bench\nUpload a telescope's raw NASA model, rebuild it with the Digital Twin pipeline, and compare the result against the published reference and the real spacecraft. Internal tooling on the private network; every number shown is read from a stored run artifact.")

        with gr.Tab("1. Raw Intake"):
            gr.Markdown("Stage raw files for a new target. The shared raw tree is frozen between curated changes, so the install itself is the administrator's move; the worked example is `roman_geometry`.")
            intake_target = gr.Textbox(label="target id", placeholder="for example: hubble")
            intake_files = gr.File(label="raw model files (GLB, STL, references)", file_count="multiple", type="filepath")
            intake_button = gr.Button("Stage for install")
            intake_out = gr.Textbox(label="intake result", lines=10)
            intake_button.click(stage_intake, [intake_target, intake_files], intake_out)

        with gr.Tab("2. Run The Build"):
            target_pick = gr.Dropdown(choices=known_targets(), value="roman" if "roman" in known_targets() else None, label="target (a config layer under config/targets/)")
            run_mode = gr.Radio(choices=["full", "test"], value="full", label="run mode")
            shards = gr.Slider(minimum=1, maximum=8, step=1, value=4, label="GPU slices (the chain refuses fewer than its knobs require)")
            attempt_state = gr.State("")
            job_state = gr.State("")
            allocate_button = gr.Button("Allocate attempt")
            allocate_out = gr.Textbox(label="allocation", lines=4)
            submit_button = gr.Button("Submit chain under Slurm")
            submit_out = gr.Textbox(label="submission", lines=2)
            status_button = gr.Button("Refresh status")
            status_out = gr.Textbox(label="scheduler and ledger", lines=12)
            log_out = gr.Textbox(label="live stage log tail", lines=14)

            def do_allocate(target: str):
                root, log = allocate_attempt(target)
                return root, log

            def do_submit(target: str, root: str, mode: str, slice_count: int):
                if not root:
                    return "", "allocate an attempt first"
                job, log = submit_chain(target, root, mode, int(slice_count))
                return job, log

            allocate_button.click(do_allocate, [target_pick], [attempt_state, allocate_out])
            submit_button.click(do_submit, [target_pick, attempt_state, run_mode, shards], [job_state, submit_out])
            status_button.click(chain_status, [attempt_state, job_state], [status_out, log_out])

        with gr.Tab("3. Compare"):
            gr.Markdown("Reference model render, our rebuild's render, and the real observatory photograph, with the chain's measured geometry metrics beside them.")
            compare_attempt = gr.Textbox(label="attempt root (defaults to the one allocated above)")
            compare_target = gr.Dropdown(choices=known_targets(), value="roman" if "roman" in known_targets() else None, label="target")
            compare_button = gr.Button("Load comparison")
            gallery = gr.Gallery(label="reference | rebuild | reality", columns=3, height=420)
            metrics_out = gr.Textbox(label="measured comparison metrics", lines=10)

            def do_compare(explicit_root: str, fallback_root: str, target: str):
                return comparison(explicit_root or fallback_root, target)

            compare_button.click(do_compare, [compare_attempt, attempt_state, compare_target], [gallery, metrics_out])

    return ui


def main() -> None:
    """Serve on the private interface only; nothing is port-forwarded off this box."""
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[BENCH start] user={getpass.getuser()} package={PACKAGE_ROOT} port={SERVER_PORT} poll_s={POLL_S} started_utc={started}", flush=True)
    if getpass.getuser() != ADMIN_ACCOUNT:
        print(f"[BENCH note] running as {getpass.getuser()}; raw installs stay administrator-only", flush=True)
    build_ui().launch(server_name=knob("DT_BENCH_BIND", "0.0.0.0"), server_port=SERVER_PORT, quiet=False)


if __name__ == "__main__":
    main()
