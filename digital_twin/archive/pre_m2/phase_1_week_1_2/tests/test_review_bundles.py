"""The reviewer's artifacts are built by committed code, at the page and compression settings that were chosen.

Four things a reviewer receives used to be produced by hand: the notebook PDF, the two review tarballs, and the
exclude lists that decided what went into them. This file holds them to being pipeline steps. The bundle script
is exercised against a synthetic run tree rather than a real one, because what is under test is which patterns
it drops and what it says about them, and a tree of eleven files makes that provable in a second.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

P1_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_TOOL = P1_ROOT / "assets" / "bundle_review.py"
PDF_TOOL = P1_ROOT / "assets" / "notebook_to_pdf.py"

TREE = {
    "outputs/reports/results.json": '{"run_id": "20260101T000000Z_test"}',
    "outputs/reports/execution_report.md": "# report",
    "outputs/reports/nsys/cold_persistent.nsys-rep": "trace",
    "outputs/reports/nsys/cold_persistent.sqlite": "database",
    "outputs/reports/nsys/nsys_summary.json": "{}",
    "outputs/figures/hero_frame.png": "png bytes",
    "outputs/capture/annotated_view/rgb_f000.npy": "array",
    "outputs/capture/annotated_view/linear_f000.exr": "radiance",
    "outputs/capture/sweep_blocks/device0/sweep_block0.json": "{}",
    "outputs/exports/phase1_weeks1_2.html": "<html></html>",
    "outputs/exports/phase1_weeks1_2_executed.ipynb": "{}",
    "outputs/exports/phase1_review_report.pdf": "%PDF-1.7 review",
    "outputs/exports/phase1_weeks1_2_notebook.pdf": "%PDF-1.7 notebook",
    "src/package_run.py": "print()",
    "__pycache__/stale.pyc": "bytecode",
}
RUN_ID = "20260101T000000Z_test"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("p1")
    run_root = root / "runs" / RUN_ID
    for rel, text in TREE.items():
        path = run_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    done = subprocess.run([sys.executable, str(BUNDLE_TOOL), "--run-id", RUN_ID, "--p1-root", str(root), "--full"],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    sidecar = json.loads((root / "bundles" / f"phase1_{RUN_ID}_review_bundles.json").read_text())
    return root, sidecar


def _members(root: Path, name: str) -> set[str]:
    with tarfile.open(root / "bundles" / name, "r:gz") as tar:
        return {m.name.split("/", 1)[1] for m in tar.getmembers() if m.isfile()}


def test_the_slim_bundle_drops_the_raw_buffers_and_keeps_what_was_computed_from_them(built):
    root, sidecar = built
    slim = _members(root, sidecar["slim"]["bundle"])
    assert "outputs/capture/annotated_view/rgb_f000.npy" not in slim
    assert "outputs/capture/annotated_view/linear_f000.exr" not in slim
    assert "outputs/figures/hero_frame.png" in slim
    assert "outputs/reports/results.json" in slim


def test_the_slim_bundle_drops_the_trace_and_keeps_its_parsed_summary(built):
    root, sidecar = built
    slim = _members(root, sidecar["slim"]["bundle"])
    assert "outputs/reports/nsys/cold_persistent.nsys-rep" not in slim
    assert "outputs/reports/nsys/cold_persistent.sqlite" not in slim
    assert "outputs/reports/nsys/nsys_summary.json" in slim


def test_the_slim_bundle_drops_the_two_exports_that_ship_as_pdfs(built):
    root, sidecar = built
    slim = _members(root, sidecar["slim"]["bundle"])
    assert "outputs/exports/phase1_weeks1_2.html" not in slim
    assert "outputs/exports/phase1_weeks1_2_executed.ipynb" not in slim
    assert "outputs/exports/phase1_review_report.pdf" in slim, "the PDF is what replaces them and has to be in the bundle"


def test_the_full_bundle_keeps_everything_the_slim_one_drops(built):
    root, sidecar = built
    full = _members(root, sidecar["full"]["bundle"])
    slim = _members(root, sidecar["slim"]["bundle"])
    assert slim < full
    for dropped in ("outputs/capture/annotated_view/rgb_f000.npy", "outputs/reports/nsys/cold_persistent.nsys-rep",
                    "outputs/capture/sweep_blocks/device0/sweep_block0.json", "outputs/exports/phase1_weeks1_2.html"):
        assert dropped in full


def test_no_bundle_carries_a_bytecode_cache(built):
    root, sidecar = built
    for key in ("slim", "full"):
        assert "__pycache__/stale.pyc" not in _members(root, sidecar[key]["bundle"])


def test_the_sidecar_names_every_exclusion_and_where_the_bytes_still_are(built):
    _, sidecar = built
    excluded = sidecar["slim"]["excluded"]
    assert set(excluded) == {"**/*.npy", "**/*.exr", "**/*.nsys-rep", "**/*.sqlite",
                             "outputs/capture/sweep_blocks/**", "outputs/exports/*.ipynb", "outputs/exports/*.html"}
    for pattern, entry in excluded.items():
        assert entry["reason"].strip(), f"{pattern} is dropped without saying what a reader loses"
        assert entry["files"] >= 1 and entry["examples"]
    assert sidecar["release_bundle"] == f"phase1_{RUN_ID}.tar.gz"


def test_each_bundle_is_hashed_beside_itself(built):
    root, sidecar = built
    for key in ("slim", "full"):
        name = sidecar[key]["bundle"]
        digest_file = root / "bundles" / f"{name}.sha256"
        assert digest_file.is_file()
        assert digest_file.read_text().split()[0] == sidecar[key]["sha256"]


def test_the_reviewer_s_two_pdfs_are_copied_beside_the_bundles(built):
    root, sidecar = built
    names = {entry["pdf"] for entry in sidecar["pdfs"]}
    assert names == {f"phase1_{RUN_ID}_review_report.pdf", f"phase1_{RUN_ID}_notebook.pdf"}
    for name in names:
        assert (root / "bundles" / name).is_file()


def test_the_bundles_are_written_at_the_compression_level_that_was_measured(built):
    _, sidecar = built
    assert sidecar["compresslevel"] == 6


def test_the_notebook_pdf_tool_lays_out_a4_at_eight_millimetres():
    source = PDF_TOOL.read_text()
    assert 'PAGE_FORMAT = "A4"' in source and 'PAGE_MARGIN = "8mm"' in source
    assert "size: A4;" in source and "margin: 8mm;" in source
    assert "format=PAGE_FORMAT" in source and 'margin={side: PAGE_MARGIN' in source


def test_the_notebook_pdf_tool_keeps_its_intermediate_out_of_the_run_tree():
    source = PDF_TOOL.read_text()
    assert "TemporaryDirectory" in source, (
        "the stylesheet-injected copy written beside its source lands in the run tree, where packaging fails the "
        "registry coverage gate on a file with no provenance record")


def test_the_review_pdf_margins_came_in(nb):
    _, cell = nb.cell_containing("PACKAGE_SCRIPT = ")
    assert "@page { size: A4; margin: 10mm 10mm 12mm 10mm;" in cell
    assert "18mm 15mm 20mm 15mm" not in cell


def test_the_page_counter_still_has_room_under_the_text(nb):
    _, cell = nb.cell_containing("PACKAGE_SCRIPT = ")
    bottom = float(cell.split("@page { size: A4; margin: ")[1].split(";")[0].split()[2].removesuffix("mm"))
    assert bottom >= 10.0, "the bottom margin hosts the page counter and cannot be thinner than the counter"


def test_packaging_builds_the_notebook_pdf_and_registers_it(nb):
    _, cell = nb.cell_containing("PACKAGE_SCRIPT = ")
    assert 'step("notebook_pdf"' in cell
    assert 'register(notebook_pdf, "whole executed notebook as a PDF, A4 at 8mm")' in cell
    assert '"notebook_pdf_sha256"' in cell


def test_a_missing_chrome_is_recorded_rather_than_failing_a_five_hour_run(nb):
    _, cell = nb.cell_containing("PACKAGE_SCRIPT = ")
    assert "notebook_pdf_skipped" in cell and '"notebook_pdf_absent_reason": notebook_pdf_skipped' in cell


def test_packaging_invokes_the_committed_bundle_script(nb):
    _, cell = nb.cell_containing("PACKAGE_SCRIPT = ")
    assert 'assets/bundle_review.py' in cell
    assert 'step("review_bundles"' in cell
    assert '"review_slim_bundle_sha256"' in cell


def test_the_release_bundle_compresses_at_the_measured_level(nb):
    _, cell = nb.cell_containing("PACKAGE_SCRIPT = ")
    assert 'tarfile.open(bundle_path, "w:gz", compresslevel=6)' in cell
