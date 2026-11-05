"""Execute each built notebook's own cells in a fresh interpreter, proving restart-and-run-all order works.

A Jupyter kernel needs loopback sockets that are not always available to a test runner, so the notebook's code
cells are extracted in order and run as one program in a new process. That is the same code in the same order
with no state carried in, which is what restart-and-run-all tests. It does not test output rendering, which the
build step validates separately.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TEAM_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted(TEAM_ROOT.glob("archive/m2_weeks_01_06/notebooks/week_*.ipynb")) + sorted(TEAM_ROOT.glob("notebooks/experiments/*/*.ipynb"))

EXECUTION_TIMEOUT_S = float(os.environ.get("DT_TEST_NOTEBOOK_TIMEOUT_S", "900"))
# Test mode over reduced counts, exercising the same branches; the spectrum sample keeps the 2.5 million row
# read from dominating a validation run.
TEST_ENVIRONMENT = {"DT_RUN_MODE": "test", "DT_SPECTRUM_SAMPLE_ROWS": "20000", "MPLBACKEND": "Agg"}
# The historical live interface now sits inside the sealed milestone record; the digest guard follows it there.
HISTORICAL_INTERFACE = Path(os.environ.get("DT_HISTORICAL_INTERFACE", "/data/groups/digital_twin/records/milestones/m2_weeks_01_06/execution/interface"))
PROTECTED_INTERFACE = (
    HISTORICAL_INTERFACE / "downstream_smoke_records.json",
    HISTORICAL_INTERFACE / "glare_review_record.json",
)


def digest_or_absent(path: Path) -> str:
    """Hash a protected interface file without creating it; a denied path reads as a stable sentinel."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "absent"
    except OSError:
        return "unreadable"


def code_of(notebook: Path) -> str:
    """Concatenate a notebook's code cells in order, guarding each with its index for a readable traceback."""
    document = json.loads(notebook.read_text(encoding="utf-8"))
    blocks = []
    for index, cell in enumerate(document["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell["source"])
        blocks.append(f"# --- notebook cell {index} ---\n{source}")
    return "\n\n".join(blocks) + "\n"


@pytest.mark.skipif(not NOTEBOOKS, reason="no notebooks built yet")
@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_the_notebook_runs_top_to_bottom_in_a_fresh_interpreter(notebook: Path, tmp_path: Path) -> None:
    script = tmp_path / f"{notebook.stem}_cells.py"
    script.write_text(code_of(notebook), encoding="utf-8")

    protected_before = {str(path): digest_or_absent(path) for path in PROTECTED_INTERFACE}
    # experiment notebooks bind to an allocated attempt; a synthetic ephemeral one proves the binding without touching scratch
    (tmp_path / "attempt.json").write_text(json.dumps({
        "schema": "digital-twin-attempt-v1",
        "attempt_id": f"target_build_v1__test__{notebook.stem}",
        "study": "test_execution",
        "experiment": "target_build_v1",
        "protocol": "target_build_v1",
        "protocol_sha256": "0" * 64,
    }), encoding="utf-8")
    environment = {
        **os.environ,
        **TEST_ENVIRONMENT,
        # the clone's src leads the path exactly as the chain's sbatch arranges it, so the code under test is the clone
        "PYTHONPATH": os.pathsep.join(p for p in (str(TEAM_ROOT / "src"), os.environ.get("PYTHONPATH", "")) if p),
        "DT_ATTEMPT_ROOT": str(tmp_path),
        "DT_DOWNSTREAM_RECORDS_TEST": str(tmp_path / "interface" / "downstream_smoke_records.json"),
        "DT_GLARE_REVIEW_RECORD_TEST": str(tmp_path / "interface" / "glare_review_record.json"),
    }
    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=notebook.parent,
        env=environment,
        capture_output=True,
        text=True,
        timeout=EXECUTION_TIMEOUT_S,
        check=False,
    )
    if completed.returncode != 0:
        tail = "\n".join(completed.stdout.splitlines()[-25:])
        pytest.fail(f"{notebook.name} exited {completed.returncode}\nstderr:\n{completed.stderr[-3000:]}\nstdout tail:\n{tail}")

    protected_after = {str(path): digest_or_absent(path) for path in PROTECTED_INTERFACE}
    assert protected_after == protected_before, "test-mode notebook execution changed the published interface"

    # The closing line is the week's own verdict, so its presence proves the run reached the end.
    assert f"[{notebook.stem} done]" in completed.stdout, "the notebook did not reach its close-out cell"


@pytest.mark.skipif(not NOTEBOOKS, reason="no notebooks built yet")
@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_the_built_notebook_matches_its_script(notebook: Path) -> None:
    """The notebook is a build artifact, so its code cells must be the script's code cells."""
    from nbshape import split_cells

    script_cells = [cell.source.strip() for cell in split_cells(notebook.with_suffix(".py")) if cell.kind == "code"]
    document = json.loads(notebook.read_text(encoding="utf-8"))
    notebook_cells = ["".join(cell["source"]).strip() for cell in document["cells"] if cell.get("cell_type") == "code"]
    assert notebook_cells == script_cells, "the notebook is out of date with its script; rebuild it with jwst-nb build"
