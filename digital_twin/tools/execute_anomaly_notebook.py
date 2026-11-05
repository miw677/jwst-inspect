"""Build and execute one semantics-zones-anomalies notebook inside its allocation, retaining cell outputs even on failure, and export HTML and PDF from the executed notebook."""
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
from allocate_attempt import git_identity  # noqa: E402

# 1 lets ipykernel capture C-level output through its own pipe, which deadlocked a kernel flooding USD warnings (D-apmc5-900); 0 sends it to the job log
KERNEL_ARGS = [f"--IPKernelApp.capture_fd_output={os.environ.get('DT_NOTEBOOK_CAPTURE_FD', '0') == '1'}"]

JUPYTER = os.environ.get("DT_JUPYTER", "/data/shared/env/miniforge3/envs/jwst-dt/bin/jupyter")


def bind_attempt_commit(package: Path, attempt: Path) -> dict:
    """Refuse execution unless the checkout is the clean commit the attempt was allocated at, and return that identity."""
    recorded = json.loads((attempt / "attempt.json").read_text())["source"]
    executing = git_identity(package)
    print(f"[attempt binding] attempt={attempt.name} recorded={recorded.get('commit')} dirty={recorded.get('dirty')} executing={executing['commit']} dirty={executing['dirty']}", flush=True)
    if executing["commit"] != recorded.get("commit") or executing["dirty"] or recorded.get("dirty"):
        raise SystemExit(f"refused: attempt {attempt.name} was allocated at {recorded.get('commit')} (dirty={recorded.get('dirty')}) but the checkout is {executing['commit']} (dirty={executing['dirty']}); allocate a fresh attempt at the commit you run")
    return executing


def main():
    package = Path(__file__).resolve().parents[1]
    attempt = Path(os.environ["DT_ATTEMPT_ROOT"])
    executing = bind_attempt_commit(package, attempt)
    stage = os.environ.get("DT_NOTEBOOK_STAGE", "g1_12s_anomaly_variants_v1")
    study = os.environ.get("DT_NOTEBOOK_STUDY", "semantics_zones_anomalies")
    source = package / f"notebooks/experiments/{study}/{stage}.py"
    if not source.is_file():
        raise SystemExit(f"notebook source {source} does not exist")
    out = attempt / "exports" / stage
    out.mkdir(parents=True, exist_ok=True)
    notebook = out / f"{stage}.ipynb"
    subprocess.run(["jwst-nb", "check", str(source)], check=True)
    subprocess.run(["jwst-nb", "build", str(source), str(notebook)], check=True)
    document = nbformat.read(notebook, as_version=4)
    done = threading.Event()
    started = time.perf_counter()
    cadence = float(os.environ.get("DT_NOTEBOOK_TELEMETRY_S", os.environ.get("G1_12S_TELEMETRY_S", "10")))

    def monitor():
        with (attempt / "telemetry.jsonl").open("a") as handle:
            while not done.is_set():
                result = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True)
                row = {"stage": stage, "elapsed_s": time.perf_counter() - started, "shared_device": True, "gpu": result.stdout.strip(), "returncode": result.returncode}
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                print(f"[{stage} heartbeat] elapsed_s={row['elapsed_s']:.1f} gpu={row['gpu']} attempt={attempt}", flush=True)
                done.wait(cadence)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    passed = False
    try:
        NotebookClient(document, timeout=None, kernel_name="jwst-dt", resources={"metadata": {"path": str(package)}}, extra_arguments=KERNEL_ARGS).execute()
        passed = True
    finally:
        nbformat.write(document, notebook)
        done.set()
        thread.join()
        reports = attempt / f"outputs/runs/{stage}_full/reports"
        reports.mkdir(parents=True, exist_ok=True)
        report = {"run_id": attempt.name, "stage": stage, "slurm_job_id": os.environ["SLURM_JOB_ID"], "run_mode": os.environ.get("DT_RUN_MODE", "full"), "execution_passed": passed,
                  "commit": executing["commit"], "dirty": executing["dirty"], "elapsed_s": time.perf_counter() - started, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        (reports / "run_summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"[{stage} execution] passed={passed} notebook={notebook} elapsed_s={report['elapsed_s']:.1f}", flush=True)
    subprocess.run([JUPYTER, "nbconvert", "--to", "html", str(notebook)], check=True)
    # the PDF export is bounded by the scheduler-facing knob the pipeline launchers use, because a hung headless browser emits nothing to watch
    # the shared browser install is named explicitly, as the pipeline launchers do, so an inherited session path cannot point the export elsewhere
    browsers = os.environ.get("DT_PLAYWRIGHT_BROWSERS_PATH", "/data/shared/env/playwright-browsers")
    subprocess.run(["timeout", os.environ.get("DT_EXPORT_PDF_TIMEOUT_S", "1800"), JUPYTER, "nbconvert", "--to", "webpdf", str(notebook)], check=True, env={**os.environ, "PLAYWRIGHT_BROWSERS_PATH": browsers})
    print(f"[{stage} exports] ipynb, html and pdf retained in {out}", flush=True)


if __name__ == "__main__":
    main()
